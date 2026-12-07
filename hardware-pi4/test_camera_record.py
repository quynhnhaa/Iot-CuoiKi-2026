"""Test Camera Pi + quay video qua trình duyệt (Raspberry Pi 4).

- Xem camera trực tiếp (MJPEG) trên trang web.
- Nút RECORD: bắt đầu quay, bấm STOP: dừng và lưu file .mp4 vào thư mục videos/.
- Nút CHỤP ẢNH: lưu ảnh .jpg vào videos/.
- Danh sách file đã lưu: xem / tải về / xoá ngay trên trang.

Chạy:   python3 test_camera_record.py
Mở:     http://<ip-cua-pi>:5000
Dừng:   Ctrl+C (nếu đang quay sẽ tự lưu file).
"""

import os
import queue
import signal
import sys
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import (Flask, Response, abort, jsonify, render_template_string,
                   send_from_directory)

# ======================= CẤU HÌNH =======================
PORT = 5000
CAM_SIZE = (1280, 720)      # độ phân giải quay video
FPS = 30
BITRATE = 5_000_000         # 5 Mbps
JPEG_QUALITY = 70           # chất lượng ảnh stream lên web
VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")
os.makedirs(VIDEO_DIR, exist_ok=True)


# ======================= CAMERA =======================
class Camera:
    def __init__(self):
        self.frame = None
        self.cond = threading.Condition()
        self.lock = threading.Lock()
        self.picam = None
        self.encoder = None
        self.rec_file = None
        self.rec_start = 0.0
        self._running = True
        # Lệnh quay/dừng phải chạy trên luồng camera (sống suốt chương trình):
        # FfmpegOutput gắn ffmpeg với luồng đã tạo nó, luồng request của Flask
        # kết thúc là ffmpeg bị kill -> không có file video.
        self.cmds = queue.Queue()
        try:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            self.picam.configure(self.picam.create_video_configuration(
                main={"size": CAM_SIZE, "format": "RGB888"},
                controls={"FrameRate": FPS}))
            self.picam.start()
            print(f"[Camera] Picamera2 đã chạy {CAM_SIZE[0]}x{CAM_SIZE[1]} @ {FPS}fps")
        except Exception as e:
            print(f"[Camera] Không mở được camera ({e})")
            self.picam = None
        threading.Thread(target=self._loop, daemon=True).start()

    # ---------- stream ----------
    def _loop(self):
        while self._running:
            self._run_cmds()
            if self.picam is None:
                img = np.full((CAM_SIZE[1], CAM_SIZE[0], 3), 40, np.uint8)
                cv2.putText(img, "NO CAMERA", (CAM_SIZE[0] // 2 - 150, CAM_SIZE[1] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
                time.sleep(0.5)
            else:
                # RGB888 của picamera2 = thứ tự BGR, dùng thẳng với OpenCV
                img = self.picam.capture_array()
            if self.is_recording():
                # Chỉ vẽ lên ảnh preview, KHÔNG ảnh hưởng file video
                img = img.copy()
                secs = int(time.time() - self.rec_start)
                cv2.circle(img, (30, 30), 12, (0, 0, 255), -1)
                cv2.putText(img, f"REC {secs // 60:02d}:{secs % 60:02d}", (52, 42),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                with self.cond:
                    self.frame = jpg.tobytes()
                    self.cond.notify_all()

    def frames(self):
        while True:
            with self.cond:
                self.cond.wait(timeout=2)
                frame = self.frame
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    # ---------- quay video ----------
    def is_recording(self):
        return self.encoder is not None

    def _run_cmds(self):
        while not self.cmds.empty():
            fn, box, done = self.cmds.get_nowait()
            try:
                box.append(fn())
            except Exception as e:
                box.append((False, str(e)))
            done.set()

    def _call_on_cam_thread(self, fn):
        box, done = [], threading.Event()
        self.cmds.put((fn, box, done))
        if not done.wait(timeout=5):
            return False, "Camera không phản hồi"
        return box[0]

    def start_record(self):
        return self._call_on_cam_thread(self._start_record)

    def stop_record(self):
        return self._call_on_cam_thread(self._stop_record)

    def _start_record(self):
        with self.lock:
            if self.picam is None:
                return False, "Không có camera"
            if self.encoder is not None:
                return False, "Đang quay rồi"
            from picamera2.encoders import H264Encoder
            from picamera2.outputs import FfmpegOutput
            name = datetime.now().strftime("video_%Y%m%d_%H%M%S.mp4")
            path = os.path.join(VIDEO_DIR, name)
            encoder = H264Encoder(bitrate=BITRATE)
            self.picam.start_encoder(encoder, FfmpegOutput(path))
            self.encoder = encoder
            self.rec_file = name
            self.rec_start = time.time()
            print(f"[Camera] ● Bắt đầu quay -> {path}")
            return True, name

    def _stop_record(self):
        with self.lock:
            if self.encoder is None:
                return False, "Chưa quay"
            self.picam.stop_encoder(self.encoder)
            name, dur = self.rec_file, time.time() - self.rec_start
            self.encoder = None
            self.rec_file = None
            print(f"[Camera] ■ Đã lưu {name} ({dur:.1f}s)")
            return True, name

    def snapshot(self):
        if self.picam is None:
            return False, "Không có camera"
        img = self.picam.capture_array()
        name = datetime.now().strftime("photo_%Y%m%d_%H%M%S.jpg")
        cv2.imwrite(os.path.join(VIDEO_DIR, name), img)
        print(f"[Camera] Đã chụp {name}")
        return True, name

    def close(self):
        if self.is_recording():
            self.stop_record()
        self._running = False
        time.sleep(0.2)
        if self.picam:
            self.picam.stop()
            self.picam.close()


camera = Camera()
app = Flask(__name__)

PAGE = """<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Test Camera Pi</title>
<style>
 body{font-family:sans-serif;background:#111;color:#eee;margin:0;padding:16px;text-align:center}
 .cam img{max-width:100%;border:2px solid #333;border-radius:8px}
 button{font-size:20px;padding:12px 28px;margin:10px 6px;border:0;border-radius:8px;cursor:pointer}
 #rec{background:#d32f2f;color:#fff} #rec.on{background:#555}
 #snap{background:#1976d2;color:#fff}
 #status{font-size:18px;min-height:24px} .red{color:#ff5252;font-weight:bold}
 table{margin:16px auto;border-collapse:collapse;max-width:100%}
 td{padding:6px 10px;border-bottom:1px solid #333;text-align:left}
 a{color:#64b5f6} .del{color:#ff8a80;cursor:pointer}
</style></head><body>
<h2>Test Camera Pi</h2>
<div class="cam"><img src="/video" alt="camera"></div>
<div>
  <button id="rec" onclick="toggleRec()">● RECORD</button>
  <button id="snap" onclick="snap()">📷 CHỤP ẢNH</button>
</div>
<div id="status"></div>
<h3>File đã lưu</h3>
<table id="files"></table>
<script>
let recording=false, t0=0;
async function api(url,method='POST'){const r=await fetch(url,{method});return r.json();}
function render(){
  const b=document.getElementById('rec');
  b.textContent=recording?'■ STOP':'● RECORD'; b.classList.toggle('on',recording);
}
async function toggleRec(){
  const r=await api(recording?'/record/stop':'/record/start');
  document.getElementById('status').textContent=r.ok?(recording?'Đã lưu: ':'Đang quay: ')+r.file:r.error;
  await refresh();
}
async function snap(){
  const r=await api('/snapshot');
  document.getElementById('status').textContent=r.ok?'Đã chụp: '+r.file:r.error;
  loadFiles();
}
async function delFile(n){ if(confirm('Xoá '+n+'?')){await api('/files/'+encodeURIComponent(n),'DELETE');loadFiles();} }
async function loadFiles(){
  const r=await api('/files','GET');
  document.getElementById('files').innerHTML=r.files.map(f=>
    `<tr><td><a href="/files/${f.name}" target="_blank">${f.name}</a></td><td>${f.size}</td>
     <td><a href="/files/${f.name}" download>Tải</a></td>
     <td><span class="del" onclick="delFile('${f.name}')">Xoá</span></td></tr>`).join('')
    || '<tr><td>(chưa có file)</td></tr>';
}
async function refresh(){
  const s=await api('/status','GET'); const was=recording;
  recording=s.recording; render();
  if(recording) document.getElementById('status').innerHTML=
     `<span class="red">● ĐANG QUAY ${s.elapsed}s</span> — ${s.file}`;
  if(was!==recording) loadFiles();
}
setInterval(refresh,1000); refresh(); loadFiles();
</script></body></html>"""


def _safe(name):
    if "/" in name or "\\" in name or name.startswith("."):
        abort(400)
    return name


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/video")
def video():
    return Response(camera.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/record/start", methods=["POST"])
def record_start():
    ok, msg = camera.start_record()
    return jsonify(ok=ok, file=msg) if ok else jsonify(ok=False, error=msg)


@app.route("/record/stop", methods=["POST"])
def record_stop():
    ok, msg = camera.stop_record()
    return jsonify(ok=ok, file=msg) if ok else jsonify(ok=False, error=msg)


@app.route("/snapshot", methods=["POST"])
def snapshot():
    ok, msg = camera.snapshot()
    return jsonify(ok=ok, file=msg) if ok else jsonify(ok=False, error=msg)


@app.route("/status")
def status():
    rec = camera.is_recording()
    return jsonify(recording=rec, file=camera.rec_file,
                   elapsed=int(time.time() - camera.rec_start) if rec else 0)


@app.route("/files")
def files():
    out = []
    for n in sorted(os.listdir(VIDEO_DIR), reverse=True):
        if n.endswith((".mp4", ".jpg")) and n != camera.rec_file:
            size = os.path.getsize(os.path.join(VIDEO_DIR, n))
            out.append({"name": n, "size": f"{size / 1024 / 1024:.1f} MB"})
    return jsonify(files=out)


@app.route("/files/<name>", methods=["GET"])
def get_file(name):
    return send_from_directory(VIDEO_DIR, _safe(name))


@app.route("/files/<name>", methods=["DELETE"])
def delete_file(name):
    path = os.path.join(VIDEO_DIR, _safe(name))
    if name == camera.rec_file or not os.path.isfile(path):
        return jsonify(ok=False)
    os.remove(path)
    return jsonify(ok=True)


def shutdown(*_):
    print("\nĐang dừng camera...")
    camera.close()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    print(f"Mở trình duyệt: http://<ip-cua-pi>:{PORT}   (video lưu ở {VIDEO_DIR})")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
