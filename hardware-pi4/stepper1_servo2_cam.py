"""Điều khiển 1 động cơ bước + 2 servo + Camera Pi (xem + quay video) qua trình duyệt (Raspberry Pi 4).

Bản sao của stepper2_servo1_cam.py, nhưng động cơ bước 2 được thay bằng SERVO 2 (khay 2).

Sơ đồ nối dây (số BCM, trong ngoặc là chân vật lý) - xem HUONG_DAN_LAP_MACH_SERVO2.md:
    Động cơ bước 1 (ULN2003): IN1 -> GPIO5 (pin 29)  IN2 -> GPIO6 (pin 31)
                              IN3 -> GPIO13 (pin 33) IN4 -> GPIO16 (pin 36)   <- IN4 đổi từ GPIO19
    Servo 1: tín hiệu -> GPIO18 (pin 12, PWM phần cứng kênh 0)
    Servo 2: tín hiệu -> GPIO19 (pin 35, PWM phần cứng kênh 1)
    Cả 2 servo: đỏ -> 5V nguồn ngoài, nâu -> GND chung.
    /boot/firmware/config.txt (rồi reboot):
        dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2
    GND của Pi, ULN2003, 2 servo PHẢI NỐI CHUNG. Không lấy nguồn động cơ từ chân 5V của Pi.

Chạy:  python3 stepper1_servo2_cam.py      rồi mở  http://<ip-pi>:5000   (đừng chạy cùng lúc với bản cũ)
"""
import copy
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from datetime import datetime

# ncnn chỉ cài trong CuoiKi/.venv. Chạy bằng python3 hệ thống thì tự chạy lại bằng python của venv
# (phải làm trước khi mở GPIO / camera).
try:
    import ncnn  # noqa: F401
except ImportError:
    _venv_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "bin", "python")
    if os.path.exists(_venv_py) and os.path.realpath(sys.prefix) != os.path.realpath(
            os.path.join(os.path.dirname(_venv_py), "..")):
        print(f"[Pill] Thiếu ncnn -> chạy lại bằng {_venv_py}")
        os.execv(_venv_py, [_venv_py, os.path.abspath(__file__)] + sys.argv[1:])

import cv2
import numpy as np

import color_track
import detect_clahe
import tray_change
from flask import (Flask, Response, abort, jsonify, render_template, request,
                   send_from_directory)

# ======================= CẤU HÌNH =======================
# Giá trị nằm trong 3 file config/hardware.json, config/camera.json, config/process.json
# (ý nghĩa từng khoá: config/README.md). Ở đây chỉ đọc ra thành hằng số để code dùng.
import config as config_files
import model_update

HW = config_files.load("hardware")
CAM = config_files.load("camera")
PROC = config_files.load("process")

# --- Khoá bí mật (file .env, KHÔNG commit; mẫu ở .env.example) ---
config_files.load_env()
WEB_API_KEY = os.environ.get("WEB_API_KEY", "").strip()   # API key web cấp cho tài khoản máy (header X-API-Key)
WEB_SERVER_URL = os.environ.get("WEB_SERVER_URL", "").strip().rstrip("/")   # vd http://10.45.254.19:8000

# --- Phần cứng (config/hardware.json) ---
# GPIO18 (pin 12) = PWM PHẦN CỨNG -> servo không rung (cần dtoverlay=pwm,pin=18,func=2, xem docstring
# HardwarePWMServo). Chân khác (vd 17) dùng PWM phần mềm: xung bị lệch khi CPU bận -> servo rung.
# Bản này chỉ có động cơ bước 1 (IN4 chuyển GPIO19 -> GPIO16 để nhường GPIO19 cho PWM phần cứng của servo 2).
STEPPER_PINS = {"1": tuple(HW["servo2_stepper1_pins"])}
SERVO2_PIN = HW["servo2_pin"]               # PWM phần cứng kênh 1 (cần dtoverlay=pwm-2chan,...)
SERVO2_MIN_ANGLE = HW["servo2_min_angle"]   # KHÔNG cho servo 2 chạm 0°: sát chốt chặn servo gồng, rung và lệch góc
SERVO2_MAX_ANGLE = HW["servo2_max_angle"]
SERVO2_START_ANGLE = SERVO2_MIN_ANGLE       # góc servo 2 lúc khởi động = góc khay 1
SERVO2_TRAY2_ANGLE = max(SERVO2_MIN_ANGLE, min(SERVO2_MAX_ANGLE, HW["servo2_tray2_angle"]))   # góc khay 2
SERVO_PIN = HW["servo_pin"]
STEPS_PER_REV = HW["steps_per_rev"]
MIN_STEP_DELAY = HW["min_step_delay"]
DEFAULT_RPM = HW["default_rpm"]
MAX_RPM = HW["max_rpm"]
DEFAULT_SWING = HW["default_swing"]
STEPPER_HOLD = HW["stepper_hold"]
SERVO_MIN_PULSE = HW["servo_min_pulse"]
SERVO_MAX_PULSE = HW["servo_max_pulse"]
SERVO_START_ANGLE = HW["servo_start_angle"]
SERVO_DEFAULT_SPEED = HW["servo_speed"]
SERVO_RELEASE_AFTER = HW["servo_release_after"]
# Servo 2 dùng chung xung và thời gian nhả với servo 1 - lấy từ config/hardware.json
SERVO2_MIN_PULSE = SERVO_MIN_PULSE
SERVO2_MAX_PULSE = SERVO_MAX_PULSE
SERVO2_SPEED = HW["servo2_speed"]   # tốc độ quay servo 2 (độ/giây)
SERVO2_RELEASE_AFTER = SERVO_RELEASE_AFTER
WATCHDOG_TIMEOUT = HW["watchdog_timeout"]
LOOP_DT = HW["loop_dt"]
PORT = HW["port"]

# --- Camera (config/camera.json) ---
# Bảng chế độ gắn với cảm biến ov5647 nên để trong code:
#   "16:9": cảm biến cắt giữa -> góc nhìn HẸP (như zoom sẵn)
#   "4:3" : dùng toàn bộ cảm biến -> góc nhìn RỘNG nhất
#   "1:1" : khung VUÔNG, cắt giữa toàn bộ cảm biến (giữ hết chiều cao)
#   "hq"  : NÉT - đọc cảm biến đầy đủ 2592x1944, video 1080p. 4:3 và 1:1 còn 15 fps.
#   "fast": MƯỢT - 4:3 / 1:1 đọc cảm biến gộp 2x2 (1296x972) nên mờ hơn, nhưng 30 fps.
# Mỗi mục: (kích thước video, chế độ cảm biến (None = để picamera2 tự chọn), fps)
CAM_MODES = {
    "16:9": {"hq": ((1920, 1080), None, 30), "fast": ((1280, 720), None, 30)},
    "4:3": {"hq": ((1440, 1080), (2592, 1944), 15), "fast": ((1280, 960), (1296, 972), 30)},
    "1:1": {"hq": ((1080, 1080), (2592, 1944), 15), "fast": ((960, 960), (1296, 972), 30)},
}
# Giới hạn thanh trượt chỉnh ảnh: (min, max, mặc định)
_CD = config_files.DEFAULTS["camera"]
IMAGE_TUNING = {
    "sharpness": (0.0, 4.0, _CD["sharpness"]),
    "ev": (-2.0, 2.0, _CD["ev"]),
    "contrast": (0.5, 2.0, _CD["contrast"]),
    "saturation": (0.0, 2.0, _CD["saturation"]),
}
# Các khoá camera chỉnh trên web (lưu lại vào config/camera.json)
# Cân bằng trắng: gain kênh đỏ / xanh dương (khoá màu khi awb_auto = False)
WB_GAIN_RANGE = (0.3, 8.0)
# Tự bù màu (wb_track): lúc khoá bằng giấy trắng chụp 1 ảnh mốc (config/wb_ref.png). Sau đó mỗi
# WB_TRACK_EVERY giây so ảnh với mốc: ánh sáng ngả màu -> chỉnh gain cho ảnh về đúng màu lúc khoá.
WB_REF_FILE = os.path.join(config_files.CONFIG_DIR, "wb_ref.png")
WB_TRACK_EVERY = 0.5          # giây giữa 2 lần đo
WB_ADJ = 0.02                 # lệch > 2% thì chỉnh gain (lặng lẽ, không chặn predict)
WB_BUSY_ON = 0.08             # lệch > 8%: "đang bù màu" -> tạm chưa predict, bù xong thì predict lại
WB_BUSY_OFF = 0.04            # ... và chỉ hết "đang bù" khi lệch < 4% (ngưỡng trễ: nhiễu đo không bật/tắt liên tục)
CAM_DEFAULTS = {k: _CD[k] for k in ("mode", "quality", "hflip", "vflip", "zoom", "pan_x", "pan_y",
                                    *IMAGE_TUNING, "awb_auto", "red_gain", "blue_gain", "wb_track")}
BITRATE = CAM["record_bitrate"]
VIEW_WIDTH = CAM["view_width"]
MAX_ZOOM = CAM["max_zoom"]
JPEG_QUALITY = CAM["jpeg_quality"]
FOCUS_EVERY = max(1, int(CAM["focus_every"]))
PILL_REC_BITRATE = str(CAM["predict_record_bitrate"])
VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")

# --- Luồng xử lý: chu trình tự động + model (config/process.json) ---
PILL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf-pill", "pill-ai-pi4-ncnn")
PILL_USE_GATE = PROC["pill_use_gate"]
# Predict tay: khay yên và không đổi thì cứ mỗi PILL_REFRESH_S giây predict lại một lần (mặc định MotionGate là 30 s).
PILL_REFRESH_S = 10.0
PILL_THREADS = PROC["pill_threads"]
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
# Ô nhập trên web: (khoá, nhãn, đơn vị, mặc định, min, max, bước, nhóm). Mặc định lấy từ config.py,
# giá trị đang dùng nằm trong config/process.json (web ghi lại khi bấm "Lưu thông số").
_PD = config_files.DEFAULTS["process"]
AUTO_FIELDS = [
    ("tmin", "Lắc tối thiểu", "s", _PD["tmin"], 0, 3600, 1, "Thời gian"),
    ("t", "Khay 1 yên", "s", _PD["t"], 1, 600, 1, "Thời gian"),
    ("t2", "Khay 2 yên", "s", _PD["t2"], 1, 600, 1, "Thời gian"),
    ("settle", "Yên sau khi dừng ĐC1", "s", _PD["settle"], 0, 60, 0.5, "Thời gian"),
    ("pause", "Nghỉ trước khi đổ", "s", _PD["pause"], 0, 60, 0.5, "Thời gian"),
    ("max_repredict", "Predict lại tối đa", "lần", _PD["max_repredict"], 0, 10, 1, "Thời gian"),
    ("swing", "ĐC1 lắc biên độ", "°", _PD["swing"], 5, 3600, 1, "Góc"),
    ("servo_home", "Servo bình thường", "°", _PD["servo_home"], 0, 180, 1, "Góc"),
    ("servo_dump", "Servo đổ", "°", _PD["servo_dump"], 0, 180, 1, "Góc"),
]

HALF_STEP = (
    (1, 0, 0, 0),
    (1, 1, 0, 0),
    (0, 1, 0, 0),
    (0, 1, 1, 0),
    (0, 0, 1, 0),
    (0, 0, 1, 1),
    (0, 0, 0, 1),
    (1, 0, 0, 1),
)
MODES = ("stop", "cw", "ccw", "swing", "goto")
MODE_TEXT = {"stop": "đang dừng", "cw": "quay thuận", "ccw": "quay ngược",
             "swing": "đang lắc", "goto": "đang quay"}


def clamp(v, lo, hi):
    """Giới hạn v trong [lo, hi]. NaN / vô cực / chữ -> ValueError (trước đây NaN thành giá trị LỚN NHẤT)."""
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"giá trị không hợp lệ: {v}")
    return max(lo, min(hi, v))


MOVE_LIMIT = 3600              # "Quay thêm" tối đa ±3600° (10 vòng) mỗi lệnh
GOTO_LIMIT = 36000             # "Tới góc" trong khoảng ±36000°


def deg2steps(deg):
    return round(deg * STEPS_PER_REV / 360)


# ======================= ĐỘNG CƠ BƯỚC =======================
class Stepper:
    """1 động cơ bước. Không có thread riêng: StepperDriver gọi tick() cho cả 2 động cơ.

    position: vị trí hiện tại (bước) so với điểm 0.
    mode:     stop | cw (thuận liên tục) | ccw (ngược liên tục) | swing (0 ⇄ biên độ) | goto (tới target)
    """

    def __init__(self, name, pins):
        self.name = name
        self.position = 0
        self.target = 0
        self.mode = "stop"
        self.rpm = DEFAULT_RPM
        self.swing = deg2steps(DEFAULT_SWING)
        self.next_t = 0.0
        self.phase = 0
        self.energized = False
        self.lock = threading.Lock()
        self.dev = None
        try:
            from gpiozero import DigitalOutputDevice
            self.dev = [DigitalOutputDevice(p, initial_value=False) for p in pins]
        except Exception as e:
            print(f"[Stepper {name}] Mô phỏng ({e})")

    @property
    def delay(self):
        return max(MIN_STEP_DELAY, 60.0 / (self.rpm * STEPS_PER_REV))

    def command(self, mode=None, rpm=None, swing=None, angle=None, zero=False, move=None):
        # Kiểm tra HẾT giá trị trước rồi mới đổi gì (sai 1 giá trị -> ValueError, không đổi nửa vời)
        rpm = None if rpm is None else clamp(rpm, 1, MAX_RPM)
        swing = None if swing is None else deg2steps(clamp(swing, 5, 3600))
        move = None if move is None else deg2steps(clamp(move, -MOVE_LIMIT, MOVE_LIMIT))
        if move is None and mode == "goto":
            angle = deg2steps(clamp(angle or 0, -GOTO_LIMIT, GOTO_LIMIT))
        with self.lock:
            if rpm is not None:
                self.rpm = rpm
            if swing is not None:
                self.swing = swing
            if zero:
                self.position = 0
            if move is not None:
                # Quay tương đối: thêm `move` độ (âm = quay ngược). Bấm liên tiếp khi đang quay thì cộng dồn.
                base = self.target if self.mode == "goto" else self.position
                self.target = base + move
                mode = "goto"
            elif mode == "goto":
                self.target = angle
            elif mode == "swing":
                # đi về phía đầu xa hơn trước, sau đó lắc 0 ⇄ swing
                self.target = self.swing if self.position < self.swing else 0
            if mode in MODES:
                if mode != "stop" and self.mode == "stop":
                    self.next_t = 0.0
                self.mode = mode

    def state(self):
        with self.lock:
            return {
                "mode": self.mode,
                "text": MODE_TEXT[self.mode],
                "angle": round(self.position * 360 / STEPS_PER_REV, 1),
                "rpm": self.rpm,
                "swing": round(self.swing * 360 / STEPS_PER_REV),
            }

    def tick(self, now):
        """Đi 1 bước nếu tới giờ. Trả về thời điểm cần gọi lại, hoặc None nếu đang dừng."""
        with self.lock:
            if self.mode == "stop":
                direction = 0
            else:
                if now < self.next_t:
                    return self.next_t
                if self.mode == "cw":
                    direction = 1
                elif self.mode == "ccw":
                    direction = -1
                else:
                    if self.position == self.target:
                        if self.mode == "goto":
                            self.mode = "stop"
                            direction = 0
                        else:  # swing: tới đầu hành trình -> đổi chiều
                            self.target = 0 if self.target == self.swing else self.swing
                    if self.mode != "stop":
                        direction = 1 if self.target > self.position else -1
                self.position += direction
                # Bị trễ (camera/web chiếm CPU) thì chỉ chậm lại, KHÔNG bước dồn cho kịp
                # (bước dồn -> động cơ rung, đứng).
                self.next_t = now + self.delay
        if not direction:
            if self.energized and not STEPPER_HOLD:
                self.release()
            return None
        self.phase = (self.phase + direction) % len(HALF_STEP)
        self._write(HALF_STEP[self.phase])
        return self.next_t

    def _write(self, values):
        self.energized = any(values)
        if self.dev:
            # Chỉ ghi chân thay đổi: half-step mỗi bước đổi 1 chân -> 1 lần ghi thay vì 4,
            # luồng động cơ giữ GIL ít hơn -> bước đều hơn
            last = getattr(self, "_last_out", None)
            for i, (pin, v) in enumerate(zip(self.dev, values)):
                if last is None or last[i] != v:
                    pin.value = v
            self._last_out = tuple(values)

    def release(self):
        """Ngắt điện cuộn dây để động cơ và ULN2003 không nóng khi đứng yên."""
        self._write((0, 0, 0, 0))

    def close(self):
        self.release()
        if self.dev:
            for pin in self.dev:
                pin.close()


class StepperDriver:
    """1 thread duy nhất điều khiển tất cả động cơ bước (mỗi động cơ có tốc độ riêng)."""

    def __init__(self, steppers):
        self.steppers = steppers
        self.wake = threading.Event()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while self._running:
            now = time.monotonic()
            nexts = [t for t in (s.tick(now) for s in self.steppers) if t is not None]
            if nexts:
                wait = min(nexts) - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            else:
                self.wake.clear()
                self.wake.wait(0.2)

    def close(self):
        self._running = False
        self.wake.set()
        self._thread.join(timeout=1)
        for s in self.steppers:
            s.close()


# ======================= SERVO =======================
class HardwarePWMServo:
    """Servo dùng PWM PHẦN CỨNG của Pi (qua /sys/class/pwm) -> xung chính xác, servo không rung.

    Cần: servo nối GPIO18 (pin 12) và dòng  dtoverlay=pwm,pin=18,func=2  trong
    /boot/firmware/config.txt (rồi khởi động lại). Cùng giao diện .angle / detach() / close()
    như gpiozero.AngularServo để ServoMotor dùng chung.
    """
    PERIOD_NS = 20_000_000          # 50 Hz

    def __init__(self, initial_angle, channel=0, min_pulse=None, max_pulse=None):
        self.min_pulse = SERVO_MIN_PULSE if min_pulse is None else min_pulse
        self.max_pulse = SERVO_MAX_PULSE if max_pulse is None else max_pulse
        import glob
        chips = sorted(glob.glob("/sys/class/pwm/pwmchip*"))
        if not chips:
            raise RuntimeError("chưa bật PWM phần cứng (thiếu dtoverlay=pwm)")
        self.chip = chips[0]
        self.path = f"{self.chip}/pwm{channel}"
        self.channel = channel
        if not os.path.isdir(self.path):
            self._write(f"{self.chip}/export", str(channel))
        # udev cần một chút thời gian để cấp quyền nhóm gpio cho các file mới
        for _ in range(50):
            try:
                self._write(f"{self.path}/period", str(self.PERIOD_NS))
                break
            except PermissionError:
                time.sleep(0.05)
        else:
            raise RuntimeError(f"không có quyền ghi {self.path}")
        self._angle = None
        self.angle = initial_angle

    @staticmethod
    def _write(path, value):
        with open(path, "w") as f:
            f.write(value)

    @property
    def angle(self):
        return self._angle

    @angle.setter
    def angle(self, a):
        self._angle = clamp(float(a), 0, 180)
        pulse = self.min_pulse + (self.max_pulse - self.min_pulse) * self._angle / 180
        self._write(f"{self.path}/duty_cycle", str(round(pulse * 1e9)))
        self._write(f"{self.path}/enable", "1")

    def detach(self):
        self._write(f"{self.path}/enable", "0")

    def close(self):
        try:
            self.detach()
            self._write(f"{self.chip}/unexport", str(self.channel))
        except OSError:
            pass


class ServoMotor:
    """Servo quay từ góc hiện tại tới góc đích với tốc độ speed (độ/giây)."""

    def __init__(self, pin, channel=0, start=None, name="Servo", release_after=SERVO_RELEASE_AFTER,
                 min_pulse=None, max_pulse=None, speed=None):
        min_pulse = SERVO_MIN_PULSE if min_pulse is None else min_pulse
        max_pulse = SERVO_MAX_PULSE if max_pulse is None else max_pulse
        self.release_after = release_after
        start = SERVO_START_ANGLE if start is None else start
        self.angle = float(start)
        self.target = float(start)
        self.speed = float(SERVO_DEFAULT_SPEED if speed is None else speed)
        self.idle_since = time.monotonic()
        self.attached = True
        self.dev = None
        self.hw = False
        if pin in (18, 19):
            try:
                self.dev = HardwarePWMServo(self.angle, channel, min_pulse, max_pulse)
                self.hw = True
                print(f"[{name}] GPIO{pin} - PWM PHẦN CỨNG (không rung)")
                return
            except Exception as e:
                print(f"[{name}] Không dùng được PWM phần cứng ({e}) -> dùng PWM phần mềm")
        try:
            from gpiozero import AngularServo
            self.dev = AngularServo(pin, min_angle=0, max_angle=180,
                                    min_pulse_width=min_pulse,
                                    max_pulse_width=max_pulse,
                                    initial_angle=self.angle)
            print(f"[{name}] GPIO{pin} - PWM PHẦN MỀM (servo có thể rung khi CPU bận)")
        except Exception as e:
            print(f"[{name}] Mô phỏng ({e})")

    def update(self, dt):
        diff = self.target - self.angle
        if abs(diff) > 0.01:
            step = self.speed * dt
            self.angle += clamp(diff, -step, step)
            self.attached = True
            if self.dev:
                self.dev.angle = clamp(self.angle, 0, 180)
            self.idle_since = time.monotonic()
        elif (self.release_after is not None and self.attached
              and time.monotonic() - self.idle_since > self.release_after):
            if self.dev:
                self.dev.detach()
            self.attached = False

    def close(self):
        if self.dev:
            self.dev.detach()
            self.dev.close()


# ======================= CAMERA =======================
class Camera:
    """Stream ảnh thu nhỏ lên web, quay video H.264 từ ảnh gốc bằng bộ mã hoá phần cứng."""

    def __init__(self):
        os.makedirs(VIDEO_DIR, exist_ok=True)
        self.frame = None
        self.cond = threading.Condition()
        self.viewers = 0              # số trình duyệt đang xem /video. 0 -> không nén JPEG cho web
        self._n = 0                   # đếm khung, để đo độ nét mỗi FOCUS_EVERY khung
        self.picam = None
        self.encoder = None
        self.rec_file = None
        self.rec_start = 0.0
        self._running = True
        # Lệnh quay/dừng phải chạy trên luồng camera (sống suốt chương trình): FfmpegOutput
        # gắn ffmpeg với luồng đã tạo nó, luồng request của Flask kết thúc là ffmpeg bị kill.
        self.cmds = queue.Queue()
        self.cfg = {k: CAM.get(k, d) for k, d in CAM_DEFAULTS.items()}   # từ config/camera.json
        if self.cfg["mode"] not in CAM_MODES:
            self.cfg["mode"] = CAM_DEFAULTS["mode"]
        if self.cfg["quality"] not in ("hq", "fast"):
            self.cfg["quality"] = CAM_DEFAULTS["quality"]
        self.base_crop = None
        self.focus, self.focus_peak = None, 0.0
        self.center_rgb = None        # màu trung bình (R, G, B) vùng giữa khung, để so với ảnh huấn luyện
        # tự bù màu theo ảnh mốc
        self.wb_ref = None
        if os.path.isfile(WB_REF_FILE):
            img = cv2.imread(WB_REF_FILE)
            if img is not None and img.shape[:2][::-1] == color_track.REF_SIZE:
                self.wb_ref = img.astype(np.float32)
        self.wb_mask = color_track.center_mask()
        self.wb_cast = None           # (đỏ, xanh dương, độ tin cậy) so với lúc khoá
        self.wb_busy = False          # đang bù (lệch > WB_BUSY_ON, tới khi < WB_BUSY_OFF) -> predict đợi
        self.wb_seq = 0               # tăng mỗi khi bù xong 1 lần lệch lớn -> predict lại
        self.wb_note = ""
        self._wb_t = 0.0
        self._wb_set_t = 0.0
        self._wb_big = False
        self._wb_over = 0             # số lần đo liên tiếp lệch > WB_BUSY_ON
        self.wb_n = 0                 # đếm số lần đo (chu trình tự động đợi đo thêm sau khi predict chốt)
        self.wb_big_t = 0.0           # lần cuối đo thấy lệch > WB_BUSY_ON (kể cả thoáng qua)
        self.last_raw = None          # ảnh gốc mới nhất (BGR) cho PillAnalyzer
        self._set_view_size()
        try:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            self._configure()
        except Exception as e:
            print(f"[Camera] Không mở được camera ({e})")
            self.picam = None
        self.loop_error = None
        self.cmd_running = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # ---------- khung hình: chế độ, lật, zoom ----------
    def _mode(self):
        """(kích thước, chế độ cảm biến, fps) theo khung + chất lượng hiện tại."""
        return CAM_MODES[self.cfg["mode"]][self.cfg["quality"]]

    def _set_view_size(self):
        w, h = self._mode()[0]
        vw = min(VIEW_WIDTH, w)
        self.view_size = (vw, round(vw * h / w))

    def _configure(self):
        """(Cấu hình lại) camera theo self.cfg. Chỉ gọi trên luồng camera, khi KHÔNG quay."""
        from libcamera import Transform
        size, sensor, fps = self._mode()
        controls = {"FrameRate": fps}
        try:
            from libcamera import controls as lc
            controls["NoiseReductionMode"] = lc.draft.NoiseReductionModeEnum.HighQuality
        except Exception:
            pass
        kw = {"main": {"size": size, "format": "RGB888"},
              "transform": Transform(hflip=int(self.cfg["hflip"]), vflip=int(self.cfg["vflip"])),
              "controls": controls}
        if sensor:
            kw["sensor"] = {"output_size": sensor}
        self.picam.stop()
        self.picam.configure(self.picam.create_video_configuration(**kw))
        self.picam.start()
        self.base_crop = None
        self.picam.set_controls({"ScalerCrop": self._crop_rect(reset=True)})
        self.picam.capture_metadata()   # chờ 1 khung để vùng cắt có hiệu lực
        self._set_view_size()
        self._apply_zoom()
        self._apply_tuning()
        sensor_mode = self.picam.camera_configuration()["sensor"]["output_size"]
        print(f"[Camera] Khung {self.cfg['mode']} {size[0]}x{size[1]} @{fps}fps "
              f"(chất lượng {self.cfg['quality']}, cảm biến {sensor_mode[0]}x{sensor_mode[1]}), "
              f"lật ngang={self.cfg['hflip']} lật dọc={self.cfg['vflip']}, zoom {self.cfg['zoom']}x")

    def _apply_tuning(self):
        c = self.cfg
        ctl = {"Sharpness": float(c["sharpness"]), "ExposureValue": float(c["ev"]),
               "Contrast": float(c["contrast"]), "Saturation": float(c["saturation"])}
        if c["awb_auto"]:
            ctl["AwbEnable"] = True
        else:                          # khoá cân bằng trắng: màu không đổi theo vật trong khay
            ctl["AwbEnable"] = False
            ctl["ColourGains"] = (float(c["red_gain"]), float(c["blue_gain"]))
        self.picam.set_controls(ctl)

    def _center_mean(self, img):
        """Màu trung bình (R, G, B) của 1/3 giữa khung. img là BGR."""
        h, w = img.shape[:2]
        b, g, r = cv2.mean(img[h // 3:2 * h // 3, w // 3:2 * w // 3])[:3]
        return r, g, b

    def calibrate_wb(self):
        return self._call(self._calibrate_wb, timeout=45)

    def _wait_gains(self, gains, timeout=4.0):
        """Đợi camera áp dụng xong ColourGains (cảnh tối -> phơi sáng dài -> mất 1-2 s), rồi bỏ thêm 2 khung."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            got = self.picam.capture_metadata().get("ColourGains")
            if got and abs(got[0] - gains[0]) < 0.02 and abs(got[1] - gains[1]) < 0.02:
                break
        for _ in range(2):
            self.picam.capture_metadata()

    def _calibrate_wb(self):
        """Đặt tờ giấy trắng giữa khay -> chỉnh gain đỏ / xanh dương cho tới khi vùng giữa có R = G = B, rồi khoá."""
        if self.picam is None:
            return False, "Không có camera"
        p = self.picam
        lo, hi = WB_GAIN_RANGE
        p.set_controls({"AwbEnable": True})       # để AWB tự chạy trước, lấy làm điểm xuất phát
        time.sleep(2.0)
        r_gain, b_gain = p.capture_metadata().get("ColourGains", (self.cfg["red_gain"], self.cfg["blue_gain"]))
        r_gain, b_gain = clamp(r_gain, lo, hi), clamp(b_gain, lo, hi)
        before = None
        error = None
        for _ in range(8):
            p.set_controls({"AwbEnable": False, "ColourGains": (r_gain, b_gain)})
            self._wait_gains((r_gain, b_gain))
            r, g, b = self._center_mean(p.capture_array("main"))
            before = before or (r, g, b)
            if g < 40:
                error = "Vùng giữa quá tối (G=%d) - bật đèn / tăng độ sáng (EV) rồi thử lại" % g
                break
            if max(r, g, b) > 250:
                error = "Vùng giữa bị cháy sáng - giảm độ sáng (EV) rồi thử lại"
                break
            if abs(r - g) < 2.5 and abs(b - g) < 2.5:
                break
            # Chỉnh 1 nửa mỗi lần (căn bậc 2): ma trận màu + độ bão hoà khuếch đại thay đổi,
            # chỉnh thẳng tỉ lệ g/r thì vượt đích và dao động mãi.
            r_gain = clamp(r_gain * (g / max(r, 1)) ** 0.5, lo, hi)
            b_gain = clamp(b_gain * (g / max(b, 1)) ** 0.5, lo, hi)
        else:
            error = "Không cân được màu sau 8 lần - vùng giữa có phải giấy trắng không?"
        if error:
            self._apply_tuning()                 # trả lại cân bằng trắng như trước khi bấm
            return False, error
        self.cfg.update(awb_auto=False, red_gain=round(r_gain, 3), blue_gain=round(b_gain, 3), wb_track=True)
        self._apply_tuning()
        self._wait_gains((self.cfg["red_gain"], self.cfg["blue_gain"]))
        # Ảnh mốc cho tự bù màu: trung bình 3 khung, bỏ vùng giữa (giấy trắng sẽ được lấy ra)
        self.wb_ref = np.mean([color_track.small(p.capture_array("main")) for _ in range(3)], axis=0)
        os.makedirs(os.path.dirname(WB_REF_FILE), exist_ok=True)
        cv2.imwrite(WB_REF_FILE, np.clip(self.wb_ref, 0, 255).astype(np.uint8))
        self._wb_reset()
        self._save_cfg()
        rgb = lambda t: "(%d, %d, %d)" % tuple(round(x) for x in t)
        return True, f"Đã khoá cân bằng trắng: gain đỏ {r_gain:.2f}, xanh dương {b_gain:.2f}. " \
                     f"Vùng giữa {rgb(before)} -> {rgb((r, g, b))}"

    # ---------- tự bù màu khi ánh sáng đổi ----------
    def _wb_reset(self):
        self.wb_cast, self.wb_busy, self._wb_big, self.wb_note = None, False, False, ""
        self._wb_over = 0

    def _wb_drop_ref(self, why):
        """Khung hình / chỉnh ảnh đổi -> ảnh mốc không còn khớp từng điểm -> bỏ, cần khoá lại."""
        if self.wb_ref is not None:
            self.wb_ref = None
            try:
                os.remove(WB_REF_FILE)
            except OSError:
                pass
            print(f"[Camera] Bỏ ảnh mốc màu ({why}) - bấm Khoá bằng giấy trắng lại để tự bù màu")
        self._wb_reset()

    def _track_wb(self, img, md):
        """Gọi mỗi khung trên luồng camera. Mỗi WB_TRACK_EVERY s: đo lệch màu so với mốc, chỉnh gain bù một nửa."""
        c = self.cfg
        if c["awb_auto"] or not c["wb_track"] or self.wb_ref is None:
            self.wb_busy = False
            return
        now = time.monotonic()
        if now - self._wb_t < WB_TRACK_EVERY:
            return
        got = md.get("ColourGains")
        want = (c["red_gain"], c["blue_gain"])
        if (got and (abs(got[0] - want[0]) > 0.02 or abs(got[1] - want[1]) > 0.02)
                and now - self._wb_set_t < 5):
            return                                   # gain vừa đặt chưa có hiệu lực -> đo sau
        self._wb_t = now
        est = color_track.estimate_cast(color_track.small(img), self.wb_ref, self.wb_mask)
        if est is None:
            # khay bị che gần hết / quá tối: giữ gain, không chặn predict
            self.wb_cast, self.wb_busy = None, False
            self.wb_note = "không đo được (khung khác ảnh mốc quá nhiều / quá tối) - giữ gain"
            return
        r, b, agree = est
        self.wb_cast = (r, b, agree)
        self.wb_note = ""
        self.wb_n += 1
        err = max(abs(r - 1), abs(b - 1))
        was_busy = self.wb_busy
        if err > WB_BUSY_ON:
            self.wb_big_t = now
            self._wb_over += 1
            if self._wb_over >= 2:               # 2 lần liên tiếp: đèn đổi thật (1 lần = camera đang chỉnh phơi sáng)
                self.wb_busy = self._wb_big = True
        else:
            self._wb_over = 0
            if err < WB_BUSY_OFF:
                self.wb_busy = False
        if err > WB_ADJ:
            rg, bg = color_track.corrected_gains(c["red_gain"], c["blue_gain"], (r, b), *WB_GAIN_RANGE)
            c["red_gain"], c["blue_gain"] = round(rg, 3), round(bg, 3)
            self.picam.set_controls({"AwbEnable": False, "ColourGains": (c["red_gain"], c["blue_gain"])})
            self._wb_set_t = now
        if was_busy and not self.wb_busy:            # vừa bù xong
            if self._wb_big:
                self.wb_seq += 1
                self._wb_big = False
                print(f"[Camera] Ánh sáng đổi màu -> đã bù xong: gain đỏ {c['red_gain']}, "
                      f"xanh dương {c['blue_gain']}")
            self._save_cfg()

    @property
    def wb_unsettled(self):
        """Đang bù màu, hoặc lần đo vừa rồi đã thấy lệch lớn (có thể đèn vừa đổi) -> chưa nên predict."""
        return self.wb_busy or self._wb_over > 0

    def wb_state(self):
        c = self.cfg
        return {"track": bool(c["wb_track"]), "ref": self.wb_ref is not None,
                "active": bool(c["wb_track"] and not c["awb_auto"] and self.wb_ref is not None),
                "cast": [round(x, 3) for x in self.wb_cast] if self.wb_cast else None,
                "busy": self.wb_busy, "seq": self.wb_seq, "note": self.wb_note}

    def _crop_rect(self, reset=False):
        """Vùng cắt trên cảm biến (x, y, w, h) theo zoom + dịch khung, giữ đúng tỉ lệ khung."""
        if reset or self.base_crop is None:
            # vùng cắt mặc định = cả vùng cảm biến của chế độ hiện tại, đúng tỉ lệ khung
            full = self.picam.camera_controls["ScalerCrop"][1]
            fx, fy, fw, fh = full
            w, h = self._mode()[0]
            bw, bh = fw, round(fw * h / w)
            if bh > fh:
                bw, bh = round(fh * w / h), fh
            self.base_crop = (fx + (fw - bw) // 2, fy + (fh - bh) // 2, bw, bh)
            if reset:
                return self.base_crop
        bx, by, bw, bh = self.base_crop
        z = clamp(float(self.cfg["zoom"]), 1.0, MAX_ZOOM)
        w, h = round(bw / z), round(bh / z)
        x = bx + round((bw - w) / 2 * (1 + clamp(float(self.cfg["pan_x"]), -1, 1)))
        y = by + round((bh - h) / 2 * (1 + clamp(float(self.cfg["pan_y"]), -1, 1)))
        return (x, y, w, h)

    def _apply_zoom(self):
        self.picam.set_controls({"ScalerCrop": self._crop_rect()})

    def _save_cfg(self):
        """Ghi các giá trị chỉnh trên web vào config/camera.json (giữ nguyên các khoá sửa tay)."""
        try:
            config_files.update("camera", CAM, self.cfg)
        except OSError as e:
            print(f"[Camera] Không lưu được cài đặt ({e})")

    def set_frame(self, d):
        return self._call(lambda: self._set_frame(d))

    def _set_frame(self, d):
        if self.picam is None:
            return False, "Không có camera"
        new = dict(self.cfg)
        for k in ("zoom", "pan_x", "pan_y"):
            if d.get(k) is not None:
                new[k] = float(d[k])
        for k in ("hflip", "vflip"):
            if d.get(k) is not None:
                new[k] = bool(d[k])
        if d.get("mode") in CAM_MODES:
            new["mode"] = d["mode"]
        if d.get("quality") in ("hq", "fast"):
            new["quality"] = d["quality"]
        for k, (lo, hi, default) in IMAGE_TUNING.items():
            if d.get(k) is not None:
                new[k] = clamp(float(d[k]), lo, hi)
            if d.get("reset_tuning"):
                new[k] = default
        if d.get("awb_auto") is not None:
            new["awb_auto"] = bool(d["awb_auto"])
        for k in ("red_gain", "blue_gain"):
            if d.get(k) is not None:
                new[k] = round(clamp(float(d[k]), *WB_GAIN_RANGE), 3)
                new["awb_auto"] = False           # kéo thanh gain = chỉnh tay -> tắt AWB tự động
                new["wb_track"] = False           # và tắt tự bù màu (không thì nó kéo gain về lại)
        if d.get("wb_track") is not None:
            new["wb_track"] = bool(d["wb_track"])
        if d.get("reset"):
            new.update(zoom=1.0, pan_x=0.0, pan_y=0.0)
        new["zoom"] = clamp(new["zoom"], 1.0, MAX_ZOOM)
        new["pan_x"] = clamp(new["pan_x"], -1.0, 1.0)
        new["pan_y"] = clamp(new["pan_y"], -1.0, 1.0)
        need_reconfig = any(new[k] != self.cfg[k] for k in ("mode", "quality", "hflip", "vflip"))
        if need_reconfig and self.encoder is not None:
            return False, "Đang quay video - dừng quay rồi mới đổi khung / chất lượng / lật ảnh"
        # Ảnh mốc so từng điểm ảnh: đổi khung / lật / zoom / dịch / tương phản / độ đậm màu thì không còn khớp
        changed = [k for k in ("mode", "quality", "hflip", "vflip", "zoom", "pan_x", "pan_y",
                               "contrast", "saturation") if new[k] != self.cfg[k]]
        if changed:
            self._wb_drop_ref("đổi " + ", ".join(changed))
        if new["wb_track"] != self.cfg["wb_track"] or new["awb_auto"] != self.cfg["awb_auto"]:
            self._wb_reset()
        self.cfg = new
        if need_reconfig:
            self._configure()
        else:
            self._apply_zoom()
            self._apply_tuning()
        self._save_cfg()
        return True, "ok"

    # ---------- stream ----------
    def _grab_view(self):
        # RGB888 của picamera2 = thứ tự BGR, dùng thẳng với OpenCV.
        # (Không dùng luồng lores YUV420: chuyển màu bị đảo đỏ/xanh dương.)
        req = self.picam.capture_request()
        try:
            img = req.make_array("main")      # bản sao, dùng được sau khi release
            md = req.get_metadata()
        finally:
            req.release()
        self.last_raw = img
        self._track_wb(img, md)
        self._n += 1
        if self._n % FOCUS_EVERY == 0:
            self._measure_focus(img)
            self.center_rgb = self._center_mean(img)
        if not self.viewers:          # không ai xem web -> khỏi thu nhỏ (MotionGate/model dùng last_raw)
            return None
        if (img.shape[1], img.shape[0]) == self.view_size:
            return img
        return cv2.resize(img, self.view_size, interpolation=cv2.INTER_AREA)

    def _measure_focus(self, img):
        """Điểm độ nét vùng giữa khung (phương sai Laplacian). Dùng khi vặn ống kính: số càng cao càng nét."""
        h, w = img.shape[:2]
        c = cv2.cvtColor(img[h // 3:2 * h // 3, w // 3:2 * w // 3], cv2.COLOR_BGR2GRAY)
        c = cv2.GaussianBlur(c, (3, 3), 0)            # bớt hạt nhiễu để điểm không bị ảo
        v = float(cv2.Laplacian(c, cv2.CV_64F).var())
        self.focus = v if self.focus is None else 0.5 * self.focus + 0.5 * v
        self.focus_peak = max(self.focus_peak, self.focus)

    def reset_focus_peak(self):
        self.focus_peak = 0.0

    def _loop(self):
        """Luồng camera. Một lỗi (camera trục trặc, lỗi đo màu...) chỉ bỏ qua khung đó, không giết luồng:
        luồng chết thì không còn khung mới và chu trình tự động đứng đợi mãi."""
        last_msg, last_t = None, 0.0
        while self._running:
            try:
                self._loop_once()
                self.loop_error = None
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                self.loop_error = msg
                if msg != last_msg or time.monotonic() - last_t > 10:   # không in tràn log
                    print(f"[Camera] Lỗi luồng camera (bỏ qua khung này): {msg}")
                    last_msg, last_t = msg, time.monotonic()
                time.sleep(0.1)

    def _loop_once(self):
        self._run_cmds()
        if self.picam is None:
            vw, vh = self.view_size
            img = np.full((vh, vw, 3), 40, np.uint8)
            cv2.putText(img, "NO CAMERA", (vw // 2 - 120, vh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
            time.sleep(0.5)
        else:
            img = self._grab_view()
            if img is None:
                return
        if self.encoder is not None:
            secs = int(time.time() - self.rec_start)   # chỉ vẽ lên ảnh xem, không vào video
            cv2.circle(img, (22, 22), 9, (0, 0, 255), -1)
            cv2.putText(img, f"REC {secs // 60:02d}:{secs % 60:02d}", (38, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            with self.cond:
                self.frame = jpg.tobytes()
                self.cond.notify_all()

    def frames(self):
        """Luồng MJPEG cho 1 trình duyệt. Đóng tab -> lần gửi sau lỗi -> finally giảm số người xem."""
        with self.cond:
            self.viewers += 1
        try:
            while True:
                with self.cond:
                    self.cond.wait(timeout=2)
                    frame = self.frame
                if frame:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        finally:
            with self.cond:
                self.viewers -= 1

    # ---------- chạy lệnh trên luồng camera ----------
    def _run_cmds(self):
        while not self.cmds.empty():
            fn, box, done, cancel, started = self.cmds.get_nowait()
            if cancel.is_set():                  # người gọi đã hết chờ (đã báo lỗi) -> không chạy muộn
                continue
            started.set()
            self.cmd_running = True              # vd khoá giấy trắng: không có khung mới tới ~40 s
            try:
                box.append(fn())
            except Exception as e:
                box.append((False, str(e)))
            finally:
                self.cmd_running = False
            done.set()

    def _call(self, fn, timeout=5):
        box, done, cancel, started = [], threading.Event(), threading.Event(), threading.Event()
        self.cmds.put((fn, box, done, cancel, started))
        if not done.wait(timeout=timeout):
            cancel.set()                         # vd bấm quay video lúc đang khoá giấy trắng: không tự quay 35 s sau
            if done.is_set():                    # vừa xong đúng lúc hết hạn
                return box[0]
            if started.is_set():                 # đã bắt đầu chạy thì không huỷ được, nó vẫn chạy cho xong
                return False, "Camera đang chạy lệnh này, chưa xong - đợi rồi xem lại"
            return False, "Camera đang bận (lệnh đã huỷ) - thử lại sau"
        return box[0]

    # ---------- quay video / chụp ảnh ----------
    def state(self):
        rec = self.encoder is not None
        return {"ok": self.picam is not None, "recording": rec, "file": self.rec_file,
                "elapsed": int(time.time() - self.rec_start) if rec else 0,
                "frame": {**self.cfg, "info": "%dx%d, %d fps" % (*self._mode()[0], self._mode()[2])},
                "focus": round((self.focus or 0) * 10), "focus_peak": round(self.focus_peak * 10),
                "center_rgb": [round(x) for x in self.center_rgb] if self.center_rgb else None,
                "wb": self.wb_state()}

    def start_record(self):
        return self._call(self._start_record)

    def stop_record(self):
        return self._call(self._stop_record)

    def snapshot(self):
        return self._call(self._snapshot)

    def _start_record(self):
        if self.picam is None:
            return False, "Không có camera"
        if self.encoder is not None:
            return False, "Đang quay rồi"
        from picamera2.encoders import H264Encoder
        from picamera2.outputs import FfmpegOutput
        name = datetime.now().strftime("video_%Y%m%d_%H%M%S.mp4")
        encoder = H264Encoder(bitrate=BITRATE[self.cfg["quality"]])
        self.picam.start_encoder(encoder, FfmpegOutput(os.path.join(VIDEO_DIR, name)))
        self.encoder, self.rec_file, self.rec_start = encoder, name, time.time()
        print(f"[Camera] ● Bắt đầu quay {name}")
        return True, name

    def _stop_record(self):
        if self.encoder is None:
            return False, "Chưa quay"
        self.picam.stop_encoder(self.encoder)
        name, dur = self.rec_file, time.time() - self.rec_start
        self.encoder = self.rec_file = None
        print(f"[Camera] ■ Đã lưu {name} ({dur:.1f}s)")
        return True, name

    def _snapshot(self):
        if self.picam is None:
            return False, "Không có camera"
        img = self.picam.capture_array("main")
        name = datetime.now().strftime("photo_%Y%m%d_%H%M%S.jpg")
        cv2.imwrite(os.path.join(VIDEO_DIR, name), img)
        print(f"[Camera] Đã chụp {name}")
        return True, name

    def close(self):
        if self.encoder is not None:
            self.stop_record()
        self._running = False
        self._thread.join(timeout=5)             # đợi luồng camera dừng hẳn rồi mới tắt camera
        if self.picam:
            self.picam.stop()
            self.picam.close()


# ======================= ĐẾM + KIỂM LỖI VIÊN THUỐC =======================
class PillAnalyzer:
    """Bấm BẬT -> liên tục lấy ảnh camera, đếm / nhận diện / kiểm lỗi viên thuốc (NCNN). Bấm TẮT -> dừng.

    Model nạp ở lần BẬT đầu tiên (mất vài giây). Chạy trên thread riêng nên không chặn camera / động cơ.
    """

    def __init__(self, camera):
        self.camera = camera
        self.model_version = None
        self.model_dir = None                   # thư mục model đang nạp: so với current để biết OTA đã đổi bản
        self.bad_model_dir = None               # bản OTA nạp lỗi (đã dùng bundle dự phòng): không thử lại mỗi khung hình
        self.on = False
        self.loading = False
        self.waiting = False
        self.error = None
        self.seq = 0
        self.jpg = None
        self.last_bgr = None
        self.summary = None
        self.last_result = None       # kết quả predict đầy đủ (toạ độ hộp theo ảnh gốc) cho PillRecorder
        self.predictor = None
        self.lock = threading.Lock()
        self.model_lock = threading.Lock()   # giữ trong lúc predict: close() đợi predict xong mới giải phóng model
        self._closed = False
        self._thread = None

    def set_on(self, on):
        with self.lock:
            self.on = bool(on)
            if self.on:
                self.error = None
                if self._thread is None or not self._thread.is_alive():
                    self._thread = threading.Thread(target=self._loop, daemon=True)
                    self._thread.start()

    def _load(self):
        if self.predictor is not None:
            return
        self.loading = True
        try:
            sys.path.insert(0, PILL_DIR)
            import infer
            import infer_ncnn
            infer_ncnn.use_ncnn()
            detect_clahe.install(infer)       # tăng tương phản ảnh vào YOLO (viên lẻ vùng tối trên khay)
            import camera as gate_module      # camera.py của gói hf-pill
            self.gate_module = gate_module
            self.MotionGate = gate_module.MotionGate
            # Model: bản OTA đang dùng (/opt/pill-counter/models/current), chưa có thì bundle chép tay.
            bundle_dir, config_path, version = model_update.model_paths(PILL_DIR)
            self.infer = infer
            try:
                self.predictor = self._new_predictor(bundle_dir, config_path)
                self.bad_model_dir = None
            except Exception as e:
                fallback = model_update.fallback_paths(PILL_DIR)
                if bundle_dir == fallback[0]:
                    raise
                # Bản OTA hỏng (không nạp được): dùng bundle chép tay trong hf-pill thay vì lỗi mọi khung hình.
                print(f"[Pill] Không nạp được model OTA {bundle_dir}: {e} -> dùng bundle dự phòng")
                self.bad_model_dir = bundle_dir
                bundle_dir, config_path, version = fallback
                self.predictor = self._new_predictor(bundle_dir, config_path)
            self.model_version = version
            self.model_dir = bundle_dir
            print(f"[Pill] Đã nạp model {'v' + version if version else '(bundle chép tay)'} từ {bundle_dir}")
        finally:
            self.loading = False

    def _loop(self):
        try:
            # Nạp trong model_lock: chu trình tự động (stop_and_wait chỉ đợi 30 s) hay OTA nạp lại cùng lúc
            # thì đợi lần nạp này xong, không nạp 2 model song song (tốn gấp đôi RAM, 1 model không được giải phóng).
            self.ensure_loaded()
        except Exception as e:
            self.error = f"Không nạp được model: {e}"
            self.on = False
            print(f"[Pill] {self.error}")
            return
        gate = self.MotionGate(refresh_seconds=PILL_REFRESH_S) if PILL_USE_GATE else None
        change_limit = tray_change.MIN_PIXELS
        if gate is not None:                    # quạt rung khay: chỉ phản ứng với vùng đổi cỡ viên thuốc
            tray_change.use_pill_sized_changes(gate, lambda: change_limit)
        last_bgr = None
        wb_seq = self.camera.wb_seq
        while self.on:
            if self.camera.wb_unsettled:        # ánh sáng vừa đổi màu, camera đang bù -> chưa predict
                self.waiting = True
                time.sleep(0.05)
                continue
            if self.camera.wb_seq != wb_seq:    # vừa bù màu xong -> predict lại cảnh hiện tại
                wb_seq = self.camera.wb_seq
                if gate is not None:
                    gate.forget()
            bgr = self.camera.last_raw
            if bgr is None:
                self.error = "Không có ảnh từ camera"
                time.sleep(0.5)
                continue
            self.error = None
            if bgr is last_bgr:                 # chưa có khung mới
                time.sleep(0.02)
                continue
            last_bgr = bgr
            trigger = "every_frame"
            if gate is not None:
                trigger = gate.update(gate_view(bgr), time.monotonic())
                self.waiting = trigger is None
                if trigger is None:             # cảnh đang động hoặc không đổi -> bỏ qua
                    continue
            if self.camera.wb_unsettled:        # đèn đổi đúng lúc cảnh vừa yên -> đợi bù xong
                if gate is not None:
                    gate.forget()
                continue
            try:
                res = self.run_predict(bgr, trigger)
                change_limit = tray_change.pill_change_limit(res["objects"], bgr.shape, self.gate_module.SMALL)
            except Exception as e:
                self.error = f"Lỗi predict: {e}"
                print(f"[Pill] {self.error}")
                if gate is not None:
                    gate.forget()               # thử lại cảnh này
                time.sleep(1)
        self.waiting = False
        print("[Pill] Đã dừng")

    def run_predict(self, bgr, trigger, count_only=False):
        """Predict 1 ảnh BGR, cập nhật ảnh / số liệu trên web. count_only=True: chỉ chạy YOLO để đếm (nhanh)."""
        from PIL import Image
        img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with self.model_lock:
            if self._closed:
                raise RuntimeError("model đã đóng")
            self._ensure_current_locked()
            res = self.predictor.predict(img, count_only=count_only)
        res["image_size"] = list(img.size)    # (rộng, cao) ảnh gốc: để quy khung từng viên về tỉ lệ 0-1 cho web
        ok, jpg = cv2.imencode(".jpg", self.infer.annotate(img, res), [cv2.IMWRITE_JPEG_QUALITY, 80])
        defects = sum(1 for o in res["objects"] if o.get("defect", {}).get("status") == "DEFECTIVE")
        self.summary = {"count": res["count"], "classes": res.get("class_counts") or {},
                        "defective": defects, "status": res["scene_status"],
                        "ms": round(res["timing_ms"]["total_ms"]), "trigger": trigger,
                        "count_only": count_only}
        if ok:
            self.jpg = jpg.tobytes()
        self.last_bgr = bgr                   # ảnh gốc của lần predict này: chốt khay gửi web ảnh sạch (web tự vẽ khung)
        self.last_result = res
        self.seq += 1
        return res

    def stop_and_wait(self, timeout=30):
        """Tắt predict tay và đợi luồng predict tay thoát hẳn (để chu trình tự động dùng model một mình)."""
        self.set_on(False)
        if self._thread is not None:
            self._thread.join(timeout)

    def state(self):
        return {"on": self.on, "loading": self.loading, "waiting": self.waiting, "error": self.error,
                "seq": self.seq, "result": self.summary}

    def reload(self):
        """Bỏ model đang nạp; lần predict tới nạp bản OTA mới (gọi sau khi OTA đổi current)."""
        with self.model_lock:
            self._drop_locked()

    def ensure_loaded(self):
        """Nạp model nếu chưa nạp hoặc current đã đổi (dùng trước khi chạy mẻ)."""
        with self.model_lock:
            if self._closed:
                raise RuntimeError("model đã đóng")
            self._ensure_current_locked()

    def _new_predictor(self, bundle_dir, config_path):
        cfg = self.infer.load_runtime_config(config_path)
        cfg["threads"] = PILL_THREADS
        return self.infer.Predictor(bundle_dir, keep_loaded=True, **cfg)

    def _ensure_current_locked(self):
        # OTA không do chương trình này gọi (lần chạy lúc khởi động máy) cũng đổi current:
        # thấy model đang nạp không còn là current thì bỏ và nạp bản mới (trừ bản vừa nạp lỗi).
        if model_update.loaded_is_stale(self.model_dir, PILL_DIR, ignore=self.bad_model_dir):
            print("[Pill] current đã đổi, nạp lại model")
            self._drop_locked()
        if self.predictor is None:
            self._load()

    def _drop_locked(self):
        if self.predictor is not None:
            self.predictor.close()
        self.predictor = None
        self.model_version = None
        self.model_dir = None

    def close(self):
        # Đợi lần predict đang chạy dở xong rồi mới giải phóng model
        # (giải phóng giữa chừng -> NCNN làm chết cả chương trình: "terminate called").
        self.on = False
        with self.model_lock:
            self._closed = True
            if self.predictor is not None:
                self.predictor.close()


def gate_view(bgr):
    """Ảnh đưa vào MotionGate: lấy 1 điểm mỗi 3 (1080 -> 360). MotionGate chỉ thu nhỏ về 160x120 xám,
    nên kết quả gần như y hệt (41/42 cặp khung thật cho cùng quyết định) mà nhanh hơn ~2.6 lần (10.8 -> 4.2 ms)."""
    return bgr[::3, ::3]


def draw_pill_overlay(bgr, res, status_text=""):
    """Vẽ kết quả predict lên ảnh ở ĐỘ PHÂN GIẢI GỐC (infer.annotate thu nhỏ về 960 px nên không dùng)."""
    img = bgr.copy()
    h, w = img.shape[:2]
    k = w / 1000                                   # cỡ chữ / nét theo độ phân giải
    th, fs = max(2, round(2 * k)), 0.6 * k
    lines = []
    if res:
        for obj, (x0, y0, x1, y1, score) in zip(res["objects"], res["detections"]):
            bad = obj.get("defect", {}).get("status") == "DEFECTIVE"
            color = (40, 40, 235) if bad else (0, 190, 255)
            cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)), color, th)
            label = f"#{obj['object_id']}"
            if "recognition" in obj:
                label += f" {obj['recognition']['label']} {obj['recognition']['confidence']:.0%}"
            if "defect" in obj:
                label += " " + obj["defect"]["status"]
            cv2.putText(img, label, (int(x0), max(int(20 * k), int(y0) - int(6 * k))),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, color, th, cv2.LINE_AA)
        bad = sum(1 for o in res["objects"] if o.get("defect", {}).get("status") == "DEFECTIVE")
        lines.append(f"COUNT: {res['count']}  DEFECTIVE: {bad}")
        lines += [f"{c}: {n}" for c, n in (res.get("class_counts") or {}).items() if n]
    if status_text:
        lines.append(status_text)
    if lines:
        lh = int(30 * k)
        band = img[:lh * len(lines) + int(12 * k)]
        cv2.convertScaleAbs(band, dst=band, alpha=0.4)    # nền tối mờ cho dễ đọc (tại chỗ, không tạo mảng float)
        for i, line in enumerate(lines):
            cv2.putText(img, line, (int(10 * k), lh * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 * k, (255, 255, 255), th, cv2.LINE_AA)
    return img


class PillRecorder:
    """Quay video bên predict: ảnh gốc camera (đúng ảnh model dùng) + khung / nhãn predict mới nhất.

    Mã hoá H.264 phần cứng (ffmpeg h264_v4l2m2m), mốc thời gian theo đồng hồ thật nên video đúng tốc độ.
    """

    def __init__(self, camera, pill):
        self.camera, self.pill = camera, pill
        self.proc = None
        self.file = None
        self.start_t = 0.0
        self.error = None
        self._running = False
        self._thread = None
        self.lock = threading.Lock()

    def start(self):
        with self.lock:
            if self._running:
                return False, "Đang quay rồi"
            if self.camera.last_raw is None:
                return False, "Không có ảnh từ camera"
            self.error = None
            self.file = datetime.now().strftime("predict_%Y%m%d_%H%M%S.mp4")
            self._running = True
            self.start_t = time.time()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        print(f"[PillRec] ● Bắt đầu quay {self.file}")
        return True, self.file

    def stop(self):
        with self.lock:
            if not self._running:
                return False, "Không đang quay"
            self._running = False
        self._thread.join(timeout=10)
        dur = time.time() - self.start_t
        print(f"[PillRec] ■ Đã lưu {self.file} ({dur:.1f}s)")
        return True, self.file

    def _open(self, w, h):
        import subprocess
        return subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
             "-use_wallclock_as_timestamps", "1", "-i", "-",
             "-pix_fmt", "yuv420p", "-c:v", "h264_v4l2m2m", "-b:v", PILL_REC_BITRATE,
             "-fps_mode", "vfr", "-movflags", "+faststart",
             os.path.join(VIDEO_DIR, self.file)],
            stdin=subprocess.PIPE)

    def _loop(self):
        last, size = None, None
        try:
            while self._running:
                bgr = self.camera.last_raw
                if bgr is None or bgr is last:
                    time.sleep(0.01)
                    continue
                last = bgr
                if size is None:
                    h, w = bgr.shape[:2]
                    size = (w - w % 2, h - h % 2)      # H.264 cần kích thước chẵn
                    self.proc = self._open(*size)
                frame = bgr[:size[1], :size[0]]
                p = self.pill
                # OpenCV không vẽ được chữ có dấu -> chữ trên video để không dấu / tiếng Anh
                st = "predict: OFF" if not p.on else ("predict: loading model" if p.loading else
                                                     "predict: waiting for scene change" if p.waiting else "")
                if self.camera.wb_busy:
                    st += "  color: correcting light change"
                secs = int(time.time() - self.start_t)
                st = (f"REC {secs // 60:02d}:{secs % 60:02d}  " + st).strip()
                img = draw_pill_overlay(frame, p.last_result if p.on else None, st)
                self.proc.stdin.write(memoryview(np.ascontiguousarray(img)))   # không chép thêm 1 lần
        except (BrokenPipeError, OSError) as e:
            self.error = f"Lỗi ghi video: {e}"
            print(f"[PillRec] {self.error}")
        finally:
            self._running = False
            if self.proc:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                self.proc.wait(timeout=10)
                self.proc = None

    def state(self):
        return {"recording": self._running, "file": self.file if self._running else None,
                "elapsed": int(time.time() - self.start_t) if self._running else 0,
                "error": self.error}

    def close(self):
        if self._running:
            self.stop()


# ======================= CHU TRÌNH TỰ ĐỘNG =======================
class Aborted(Exception):
    pass


def tray_counts(res):
    """Kết quả predict -> danh sách {label, count} theo quy ước của web.

    Viên model báo DEFECTIVE gộp vào nhãn "broken" (không tính vào nhãn thuốc).
    Chỉ giữ nhãn có số lượng > 0 (API bắt buộc count > 0).
    """
    counts = {}
    for o in res["objects"]:
        if o.get("defect", {}).get("status") == "DEFECTIVE":
            label = "broken"
        else:
            label = o.get("recognition", {}).get("label") or "unknown"
        counts[label] = counts.get(label, 0) + 1
    return [{"label": k, "count": v} for k, v in sorted(counts.items(), key=lambda kv: -kv[1])]


def tray_objects(res, limit=500):
    """Kết quả predict -> danh sách từng viên gửi web (mục "Từng viên").

    bbox = [x, y, rộng, cao] theo tỉ lệ 0-1 của ảnh gốc = ảnh chốt khay gửi web (web_jpeg: ảnh gốc thu nhỏ,
    không vẽ gì), để web tự vẽ khung và cắt đúng viên.
    Thiếu kích thước ảnh / khung lỗi thì bbox=None (web vẫn hiện nhãn). Số không hợp lệ (NaN...) -> None,
    vì một giá trị hỏng làm web từ chối cả kết quả khay (mất luôn số lượng).
    """
    def num(v):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    def unit(v):
        v = num(v)
        return None if v is None else min(max(v, 0.0), 1.0)

    def text(v, n):
        return None if v is None else str(v)[:n]

    size = res.get("image_size") or (None, None)
    iw, ih = num(size[0]), num(size[1])
    out = []
    for o in (res.get("objects") or [])[:limit]:
        bbox = None
        b = o.get("bbox")
        if iw and ih and iw > 0 and ih > 0 and b and len(b) == 4:
            x, y, w, h = (num(v) for v in b)
            if None not in (x, y, w, h):
                x0, y0 = min(max(x / iw, 0.0), 1.0), min(max(y / ih, 0.0), 1.0)
                bw = round(min(max(w / iw, 0.0), 1.0 - x0), 5)
                bh = round(min(max(h / ih, 0.0), 1.0 - y0), 5)
                if bw > 0 and bh > 0:
                    bbox = [round(x0, 5), round(y0, 5), bw, bh]
        rec = o.get("recognition") or {}
        dfx = o.get("defect") or {}
        oid = num(o.get("object_id"))
        out.append({"id": int(oid) if oid and oid >= 1 else len(out) + 1,
                    "label": text(rec.get("label"), 128),
                    "confidence": unit(rec.get("confidence")),
                    "defect": text(dfx.get("status"), 32),
                    "p_defect": unit(dfx.get("p_defect")),
                    "bbox": bbox})
    return out


WEB_IMAGE_WIDTH = 960                    # ảnh chốt khay gửi web: rộng như ảnh annotate cũ (dung lượng tương đương)


def web_jpeg(bgr):
    """Ảnh gốc (BGR) -> JPEG sạch gửi web: thu nhỏ còn rộng WEB_IMAGE_WIDTH, không vẽ gì. Lỗi -> None."""
    try:
        if bgr is None:
            return None
        h, w = bgr.shape[:2]
        if w > WEB_IMAGE_WIDTH:
            bgr = cv2.resize(bgr, (WEB_IMAGE_WIDTH, max(1, round(h * WEB_IMAGE_WIDTH / w))),
                             interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return buf.tobytes() if ok else None
    except Exception as e:
        print(f"[Web] Không tạo được ảnh gốc gửi web: {e}")
        return None


def _safe_tray_objects(res):
    """tray_objects nhưng không bao giờ làm hỏng chu trình: lỗi -> không gửi từng viên (số lượng vẫn gửi)."""
    try:
        return tray_objects(res)
    except Exception as e:
        print(f"[Web] Bỏ danh sách từng viên (lỗi dựng dữ liệu: {e})")
        return None


def send_result(tray, res, jpg=None, batch_id=None, raw_jpg=None):
    """Lưu bản dự phòng kết quả 1 khay vào results/ (JSON + ảnh). Trả về tên file (không đuôi).

    Việc gửi lên web làm riêng (WebClient), chạy nền để chu trình không phải chờ mạng.
    """
    os.makedirs(RESULT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    defects = sum(1 for o in res["objects"] if o.get("defect", {}).get("status") == "DEFECTIVE")
    payload = {
        "tray": tray,
        "batch_id": batch_id,
        "time": datetime.now().isoformat(timespec="seconds"),
        "count": res["count"],
        "class_counts": res.get("class_counts") or {},
        "defective": defects,
        "counts": tray_counts(res),           # đúng body gửi lên web
        "web": None,                          # cập nhật sau khi gửi web
        "objects": [{"id": o["object_id"],
                     "label": o.get("recognition", {}).get("label"),
                     "confidence": o.get("recognition", {}).get("confidence"),
                     "defect": o.get("defect", {}).get("status"),
                     "p_defect": o.get("defect", {}).get("p_defect")} for o in res["objects"]],
    }
    name = f"tray{tray}_{stamp}"
    with open(os.path.join(RESULT_DIR, name + ".json"), "w") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    if jpg:
        with open(os.path.join(RESULT_DIR, name + ".jpg"), "wb") as f:
            f.write(jpg)
    if raw_jpg:                              # ảnh sạch đã gửi web: nút "Thử lại" gửi lại đúng ảnh này
        with open(os.path.join(RESULT_DIR, name + "_raw.jpg"), "wb") as f:
            f.write(raw_jpg)
    print(f"[Auto] Khay {tray}: {payload['count']} viên, lỗi {defects} -> results/{name}.json")
    return name


def find_result(batch_id, tray):
    """Tìm bản dự phòng mới nhất của (mẻ, khay) trong results/. Trả về tên file (không đuôi) hoặc None."""
    try:
        names = sorted((f[:-5] for f in os.listdir(RESULT_DIR)
                        if f.startswith(f"tray{tray}_") and f.endswith(".json")), reverse=True)
    except FileNotFoundError:
        return None
    for name in names:
        try:
            with open(os.path.join(RESULT_DIR, name + ".json"), encoding="utf-8") as f:
                if json.load(f).get("batch_id") == batch_id:
                    return name
        except (OSError, ValueError):
            continue
    return None


def _note_web_status(name, status, key="web"):
    """Ghi trạng thái gửi web vào file dự phòng results/<name>.json (key "web": số lượng, "image": ảnh)."""
    path = os.path.join(RESULT_DIR, name + ".json")
    try:
        with open(path) as f:
            d = json.load(f)
        d[key] = status
        with open(path, "w") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except (OSError, ValueError):
        pass


class WebClient:
    """Gọi API của web (backend nhóm web). Địa chỉ và key lấy từ .env.

    - Kiểm tra kết nối định kỳ bằng GET /api/health (không cần key) để hiện trên web của Pi.
    - put_tray(): PUT /api/batches/{batch_id}/tray-results/{tray}. Lỗi mạng / server 5xx -> thử lại;
      lỗi 4xx (sai key, mẻ không chạy, sai dữ liệu) -> không thử lại. Gửi lại an toàn vì web THAY THẾ kết quả cũ.
    """
    HEALTH_EVERY = 30          # giây giữa 2 lần kiểm tra kết nối
    TIMEOUT = 8                # giây chờ mỗi request
    RETRY_DELAYS = (2, 5, 10)  # chờ trước mỗi lần thử lại

    def __init__(self, base_url, api_key):
        self.base_url, self.api_key = base_url, api_key
        self.online = None          # None = chưa kiểm tra / chưa cấu hình
        self.health_error = None
        self.checked_at = None
        self._running = True
        if self.base_url:
            threading.Thread(target=self._health_loop, daemon=True).start()

    def configured(self):
        return bool(self.base_url and self.api_key)

    def _request(self, method, path, body=None, key=True, raw=None, content_type=None):
        """Trả về (mã HTTP, dữ liệu JSON hoặc chuỗi). Mã 0 = không kết nối được.

        body: gửi JSON. raw + content_type: gửi bytes thô (vd ảnh JPEG).
        """
        import urllib.error
        import urllib.request
        if raw is not None:
            data, ctype = raw, content_type
        else:
            data = json.dumps(body).encode() if body is not None else None
            ctype = "application/json"
        req = urllib.request.Request(self.base_url + path, data=data, method=method)
        req.add_header("Accept", "application/json")
        if data is not None:
            req.add_header("Content-Type", ctype)
        if key and self.api_key:
            req.add_header("X-API-Key", self.api_key)
        try:
            with urllib.request.urlopen(req, timeout=self.TIMEOUT) as r:
                code, raw = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, raw = e.code, e.read()
        except Exception as e:                       # mất mạng, sai địa chỉ, quá thời gian...
            return 0, f"{type(e).__name__}: {getattr(e, 'reason', e)}"
        try:
            return code, json.loads(raw.decode() or "null")
        except ValueError:
            return code, raw.decode(errors="replace")[:200]

    def _health_loop(self):
        while self._running:
            self.check()
            time.sleep(self.HEALTH_EVERY)

    def check(self):
        code, data = self._request("GET", "/api/health", key=False)
        self.online = code == 200
        self.health_error = None if self.online else (data if code == 0 else f"HTTP {code}")
        self.checked_at = datetime.now().strftime("%H:%M:%S")
        return self.online

    @staticmethod
    def _detail(data):
        return data.get("detail") if isinstance(data, dict) else data

    def put_tray(self, batch_id, tray, counts, image_path=None, objects=None):
        """Gửi kết quả 1 khay (kèm danh sách từng viên nếu có). Trả về (ok, thông báo)."""
        if not self.configured():
            return False, "chưa cấu hình WEB_SERVER_URL / WEB_API_KEY trong .env"
        body = {"counts": counts}
        if objects is not None:
            body["objects"] = objects
        if image_path:
            body["image_path"] = image_path
        path = f"/api/batches/{int(batch_id)}/tray-results/{int(tray)}"
        last = ""
        for attempt in range(len(self.RETRY_DELAYS) + 1):
            code, data = self._request("PUT", path, body)
            if code == 200:
                self.online = True
                return True, "đã gửi"
            if code == 401:
                return False, "sai API key (WEB_API_KEY)"
            if code == 404:
                return False, f"web không tìm thấy mẻ {batch_id}"
            if code == 409:
                return False, f"mẻ {batch_id} không ở trạng thái đang chạy"
            if 400 <= code < 500:
                return False, f"web từ chối (HTTP {code}): {self._detail(data)}"
            last = f"không kết nối được server ({data})" if code == 0 else f"lỗi server HTTP {code}"
            if code == 0:
                self.online = False
            if attempt < len(self.RETRY_DELAYS):
                print(f"[Web] Khay {tray}: {last} -> thử lại sau {self.RETRY_DELAYS[attempt]}s")
                time.sleep(self.RETRY_DELAYS[attempt])
        return False, last

    def put_tray_image(self, batch_id, tray, jpg, retry=True):
        """Gửi ảnh chốt kết quả 1 khay (JPEG). Phải gửi số lượng khay đó trước. Trả về (ok, thông báo).

        retry=False: gửi đúng 1 lần (nút "Thử lại" trên web đang chờ trả lời, không được để lâu).
        """
        if not self.configured():
            return False, "chưa cấu hình WEB_SERVER_URL / WEB_API_KEY trong .env"
        if not jpg:
            return False, "không có ảnh"
        path = f"/api/batches/{int(batch_id)}/tray-results/{int(tray)}/image"
        delays = self.RETRY_DELAYS if retry else ()
        last = ""
        for attempt in range(len(delays) + 1):
            code, data = self._request("PUT", path, raw=bytes(jpg), content_type="image/jpeg")
            if code == 200:
                return True, f"đã gửi ảnh ({len(jpg) // 1024} KB)"
            if code == 401:
                return False, "sai API key (WEB_API_KEY)"
            if code == 404:
                return False, f"web chưa có kết quả khay {tray} của mẻ {batch_id}"
            if code == 409:
                return False, f"web không nhận ảnh cho mẻ {batch_id} (mẻ đã huỷ?)"
            if code == 413:
                return False, f"ảnh quá lớn ({len(jpg) // 1024} KB)"
            if 400 <= code < 500:
                return False, f"web từ chối ảnh (HTTP {code}): {self._detail(data)}"
            last = f"không kết nối được server ({data})" if code == 0 else f"lỗi server HTTP {code}"
            if attempt < len(delays):
                time.sleep(delays[attempt])
        return False, last

    def finish_batch(self, batch_id):
        """Báo web chu trình đã xong -> web chuyển mẻ sang done. Trả về (ok, thông báo)."""
        if not self.configured():
            return False, "chưa cấu hình WEB_SERVER_URL / WEB_API_KEY trong .env"
        path = f"/api/batches/{int(batch_id)}/finish"
        last = ""
        for attempt in range(len(self.RETRY_DELAYS) + 1):
            code, data = self._request("POST", path, {})
            if code == 200:
                return True, "web đã kết thúc mẻ"
            if code == 401:
                return False, "sai API key (WEB_API_KEY)"
            if code == 404:
                return False, f"web không tìm thấy mẻ {batch_id}"
            if code == 409:
                return False, f"mẻ {batch_id} không còn đang chạy (đã kết thúc / huỷ trên web?)"
            if 400 <= code < 500:
                return False, f"web từ chối (HTTP {code}): {self._detail(data)}"
            last = f"không kết nối được server ({data})" if code == 0 else f"lỗi server HTTP {code}"
            if attempt < len(self.RETRY_DELAYS):
                time.sleep(self.RETRY_DELAYS[attempt])
        return False, last

    def state(self):
        return {"url": self.base_url, "has_key": bool(self.api_key), "online": self.online,
                "error": self.health_error, "checked_at": self.checked_at}

    def close(self):
        self._running = False


class AutoCycle:
    """Bấm "Bắt đầu" -> chạy hết chu trình 2 khay, không cần bấm gì thêm.

    Thông số (tên khoá trong config/process.json, chỉnh trên web mục "Chu trình tự động"):
    1. Servo về servo_home. Động cơ 1 lắc thuận/ngược `swing`° -> viên nhỏ lọt xuống khay 1.
       Trong lúc lắc chỉ đếm nhanh (YOLO) mỗi khi khay thay đổi rồi yên.
    2. Đã lắc >= tmin VÀ khay yên >= t -> dừng động cơ 1 -> khay yên `settle` s
       -> predict đủ 3 model -> nếu khay đổi trong lúc predict thì đợi yên rồi predict lại -> gửi khay 1.
    3. Servo 2 quay tới SERVO2_TRAY2_ANGLE (khay 2), nghỉ `pause` s, servo tới servo_dump đổ phần còn lại.
       Khay yên >= t2 -> predict đủ (cùng cách kiểm tra) -> gửi khay 2 -> servo về 45°.
    Servo 2 giữ nguyên vị trí khi xong. DỪNG TẤT CẢ / "Dừng chu trình" huỷ ngay.
    4. Chạy cho mẻ của web: đợi gửi xong kết quả các khay, không khay nào lỗi -> báo web kết thúc mẻ.

    phase (cho web hiện tiến trình): idle, prepare, tray1, move, tray2, finishing, done, aborted, error.
    """

    def __init__(self, robot, camera, pill, web):
        self.robot, self.camera, self.pill, self.web = robot, camera, pill, web
        self.running = False
        self.abort = threading.Event()
        self.step = "Chưa chạy"
        self.error = None
        self.cfg = {k: d for k, _, _, d, *_ in AUTO_FIELDS}
        self.set_cfg(PROC, save=False)      # giá trị đang dùng từ config/process.json
        self.shake_s = 0.0
        self.still_s = 0.0
        self.need_still = 0.0
        self.temp_count = None
        self.change_limit = tray_change.MIN_PIXELS
        self.results = []
        self.batch_id = None          # mẻ trên web (web gửi kèm lệnh start). None = chạy thử, không gửi web
        self.phase = "idle"
        self.finish = None            # báo web kết thúc mẻ: None, "pending", "ok", "error", "skip"
        self.finish_msg = ""
        self._uploads = []
        self.warnings = []
        self.start_lock = threading.Lock()
        self._thread = None

    # ---------- điều khiển ----------
    def set_cfg(self, d, save=True):
        """Cập nhật thông số (giới hạn min/max) và ghi vào config/process.json."""
        for k, _, _, _, lo, hi, step, _ in AUTO_FIELDS:
            if d.get(k) is None:
                continue
            try:
                v = clamp(float(d[k]), lo, hi)
            except (TypeError, ValueError):
                continue
            self.cfg[k] = int(round(v)) if float(step).is_integer() else v
        if save:
            config_files.update("process", PROC, self.cfg)

    def reset_cfg(self):
        """Nút "Về mặc định": ghi giá trị mặc định (trong config.py) vào config/process.json."""
        self.cfg = {k: d for k, _, _, d, *_ in AUTO_FIELDS}
        config_files.update("process", PROC, self.cfg)

    def start(self, cfg=None, batch_id=None):
        """batch_id: mã mẻ trên web -> gửi kết quả 2 khay lên mẻ đó. None -> chỉ lưu vào results/."""
        # Khoá: 2 lệnh Bắt đầu tới cùng lúc (bấm đúp, web gọi /api/start đúng lúc bấm trên trang)
        # không thể cùng qua bước kiểm tra -> chỉ 1 chu trình chạy, lệnh sau nhận "đang chạy".
        with self.start_lock:
            return self._start(cfg, batch_id)

    def _start(self, cfg, batch_id):
        if self.running:
            return False, "Chu trình đang chạy"
        # Đánh dấu đang chạy dưới cùng khoá với /api/update_model: mẻ và cập nhật model không thể cùng bắt đầu.
        if not model_updater.begin_batch(lambda: setattr(self, "running", True)):
            return False, "Máy đang cập nhật model AI, thử lại sau ít phút"
        try:
            if cfg:
                self.set_cfg(cfg)
        except Exception as e:                  # vd không ghi được config/process.json: không để kẹt running=True
            self.running = False
            return False, f"Không lưu được thông số: {type(e).__name__}: {e}"
        self.abort.clear()
        self.error = None
        self.batch_id = batch_id
        self.results = []
        self.temp_count = None
        self.change_limit = tray_change.MIN_PIXELS
        self.shake_s = self.still_s = self.need_still = 0.0
        self.phase = "prepare"
        self.finish, self.finish_msg = None, ""
        self._uploads = []
        self.warnings = []
        if not batch_lock.acquire():            # OTA không đổi model khi đang chạy mẻ
            self._warn("Không ghi được tệp khoá mẻ: OTA lúc khởi động máy có thể đổi model giữa mẻ "
                       "(chạy lại device/install_pi.sh để tạo /run/pill-counter đúng quyền)")
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True, "Bắt đầu"

    def stop(self):
        if self.running:
            self.abort.set()

    # ---------- tiện ích ----------
    def _set_step(self, text):
        self.step = text
        print(f"[Auto] {text}")

    def _check(self):
        if self.abort.is_set():
            raise Aborted()

    def _sleep(self, secs):
        if self.abort.wait(secs):
            raise Aborted()

    def _gray(self, bgr):
        g = cv2.cvtColor(cv2.resize(gate_view(bgr), self.pill.gate_module.SMALL, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def _frame(self, last=None, timeout=10.0):
        """Đợi khung camera mới (khác `last`). Quá `timeout` s không có khung -> lỗi (dừng chu trình),
        không đứng đợi mãi với động cơ còn lắc."""
        end = time.monotonic() + timeout
        while True:
            self._check()
            bgr = self.camera.last_raw
            if bgr is not None and bgr is not last:
                return bgr
            if self.camera.cmd_running:          # camera đang chạy lệnh (khoá giấy trắng...) -> đợi tiếp
                end = time.monotonic() + timeout
            elif time.monotonic() > end:
                err = self.camera.loop_error
                raise RuntimeError(f"Camera không có khung hình mới quá {timeout:g} s"
                                   + (f" ({err})" if err else ""))
            time.sleep(0.02)

    def _warn(self, text):
        """Cảnh báo (vd có chỉnh tay) - hiện trên web, chu trình vẫn chạy tiếp."""
        self.warnings.append(text)
        print(f"[Auto] CẢNH BÁO: {text}")

    def _wait_servo(self, servo, set_angle, angle, name):
        """Ra lệnh servo tới `angle` rồi đợi tới nơi.
        Bị chỉnh tay (đích đổi) -> thôi đợi, cảnh báo, chạy tiếp. Lưới an toàn: thời gian quay cần + 30 s."""
        set_angle(angle=angle)
        want = servo.target                       # góc sau khi đã giới hạn
        end = time.monotonic() + abs(want - servo.angle) / max(servo.speed, 1) + 30
        while abs(servo.angle - want) > 0.5:
            if abs(servo.target - want) > 0.01:
                self._warn(f"{name} được chỉnh tay sang {servo.target:.0f}° (chu trình cần {want:.0f}°) "
                           "- chu trình chạy tiếp")
                return
            if time.monotonic() > end:
                self._warn(f"{name} chưa tới {want:.0f}° sau thời gian chờ - chu trình chạy tiếp")
                return
            self._sleep(0.05)
        self._sleep(0.3)

    def _servo(self, angle):
        self._wait_servo(self.robot.servo, self.robot.set_servo, angle, "Servo")

    def _servo2(self, angle):
        self._wait_servo(self.robot.servo2, self.robot.set_servo2, angle, "Servo 2")

    def _new_gate(self, **kw):
        """MotionGate chỉ phản ứng với thay đổi to cỡ viên thuốc (quạt làm khay rung nhẹ liên tục)."""
        return tray_change.use_pill_sized_changes(self.pill.MotionGate(**kw), lambda: self.change_limit)

    def _update_change_limit(self, objects, frame_shape):
        self.change_limit = tray_change.pill_change_limit(objects, frame_shape, self.pill.gate_module.SMALL)

    def _watch(self, done, count_live=True):
        """Theo dõi khay từng khung cho tới khi done(gate, now) đúng.

        Khay thay đổi -> đồng hồ "yên" đặt lại. Thay đổi rồi yên lại -> đếm nhanh (chỉ YOLO) để hiện số tạm.
        """
        gate = self._new_gate(refresh_seconds=0)
        bgr = None
        while True:
            bgr = self._frame(bgr)
            now = time.monotonic()
            trig = gate.update(gate_view(bgr), now)
            self.still_s = now - gate.still_since
            if trig and count_live:
                res = self.pill.run_predict(bgr, f"đếm nhanh ({trig})", count_only=True)
                self.temp_count = res["count"]
                self._update_change_limit(res["objects"], bgr.shape)
                continue                      # đếm mất ~1 s, đọc lại khung mới rồi mới xét điều kiện
            if done(gate, now):
                return bgr

    def _final(self, tray):
        """Predict đủ 3 model. Khay đổi trong lúc predict (vừa lọt viên) -> đợi yên rồi predict lại."""
        c = self.cfg
        bgr = self._wait_color(tray) if self.camera.wb_busy else self.camera.last_raw
        for attempt in range(c["max_repredict"] + 1):
            self._check()
            ref = self._gray(bgr)
            wb_seq = self.camera.wb_seq
            t_pred = time.monotonic()
            self._set_step(f"Khay {tray}: predict đủ 3 model...")
            res = self.pill.run_predict(bgr, f"chốt khay {tray}")
            gate = self.pill.MotionGate()
            now_bgr = self._frame()
            # Đèn đổi đúng lúc đang predict: bộ đo màu (0.5 s/lần) có thể chưa kịp báo -> đợi nó đo thêm 2 lần
            if self.camera.wb_state()["active"]:
                n0, end = self.camera.wb_n, time.monotonic() + 3
                while self.camera.wb_n < n0 + 2 and time.monotonic() < end:
                    self._sleep(0.05)
            color_changed = (self.camera.wb_busy or self.camera.wb_seq != wb_seq
                             or self.camera.wb_big_t > t_pred)
            # Quạt làm khay rung nhẹ liên tục: chỉ predict lại khi có vùng đổi to cỡ viên thuốc.
            changed = tray_change.largest_changed_blob(self._gray(now_bgr), ref, gate.pixel_threshold)
            self._update_change_limit(res["objects"], bgr.shape)
            limit = self.change_limit
            print(f"[Auto] Khay {tray}: vùng đổi lớn nhất {changed} px (ngưỡng {limit:.0f})", flush=True)
            if attempt == c["max_repredict"] or (not color_changed and changed < limit):
                return res
            if color_changed:
                self._set_step(f"Khay {tray}: ánh sáng đổi màu trong lúc predict -> bù màu xong rồi predict lại")
                bgr = self._wait_color(tray)
                continue
            self._set_step(f"Khay {tray}: khay thay đổi trong lúc predict -> đợi yên rồi predict lại")
            self.need_still = c["settle"]
            bgr = self._watch(lambda g, now: self.still_s >= c["settle"], count_live=False)

    def _wait_color(self, tray, timeout=10.0):
        """Đợi camera bù màu xong (tối đa `timeout` s, không kẹt mãi), trả về khung mới nhất."""
        self._set_step(f"Khay {tray}: ánh sáng đổi màu -> đợi camera bù màu")
        end = time.monotonic() + timeout
        while self.camera.wb_busy and time.monotonic() < end:
            self._sleep(0.1)
        return self._frame(self.camera.last_raw)

    def _send(self, tray, res):
        """Lưu bản dự phòng, rồi gửi lên web ở luồng nền (chu trình chạy tiếp, không chờ mạng)."""
        self._set_step(f"Khay {tray}: chốt kết quả ({res['count']} viên)")
        batch_id = self.batch_id
        jpg = self.pill.jpg                   # ảnh chốt khay này (giữ lại: lần predict sau sẽ thay pill.jpg)
        # Web nhận ảnh gốc (sạch) và tự vẽ khung từ danh sách từng viên; không có thì gửi ảnh đã vẽ như cũ.
        raw_jpg = web_jpeg(self.pill.last_bgr)
        name = send_result(tray, res, jpg, batch_id, raw_jpg)
        counts = tray_counts(res)
        defects = sum(c["count"] for c in counts if c["label"] == "broken")
        item = {"tray": tray, "count": res["count"], "defective": defects,
                "classes": res.get("class_counts") or {}, "counts": counts, "file": name,
                "web": "pending", "web_msg": "", "image": "pending", "image_msg": ""}
        self.results.append(item)
        if batch_id is None:
            item.update(web="skip", web_msg="chạy thử - không gửi web (chỉ lưu results/)",
                        image="skip", image_msg="")
        else:
            item["web_msg"] = f"đang gửi lên mẻ {batch_id}..."
            objects = _safe_tray_objects(res)
            if not raw_jpg and objects:      # gửi ảnh đã vẽ (có dải chữ): khung theo ảnh gốc sẽ lệch -> bỏ khung
                for o in objects:
                    o["bbox"] = None
            t = threading.Thread(target=self._upload, args=(item, batch_id, tray, counts, raw_jpg or jpg, objects),
                                 daemon=True)
            self._uploads.append(t)
            t.start()
            return
        _note_web_status(name, item["web_msg"])

    def _upload(self, item, batch_id, tray, counts, jpg, objects=None):
        """Gửi khay vừa chốt: số lượng (+ từng viên) trước, ảnh ngay sau (khay nào xong gửi khay đó)."""
        ok, msg = self.web.put_tray(batch_id, tray, counts, objects=objects)
        item.update(web="ok" if ok else "error", web_msg=msg)
        print(f"[Web] Mẻ {batch_id} khay {tray}: {msg}")
        if not ok:
            item.update(image="skip", image_msg="không gửi ảnh vì số lượng chưa lên web")
        elif not jpg:
            item.update(image="skip", image_msg="không có ảnh")
        else:
            img_ok, img_msg = self.web.put_tray_image(batch_id, tray, jpg)
            item.update(image="ok" if img_ok else "error", image_msg=img_msg)
            print(f"[Web] Mẻ {batch_id} khay {tray} ảnh: {img_msg}")
        _note_web_status(item["file"], msg)
        _note_web_status(item["file"], item["image_msg"] or item["image"], key="image")

    # ---------- chu trình ----------
    def _run(self):
        r = self.robot
        c = self.cfg = dict(self.cfg)      # chốt thông số lúc bấm Bắt đầu
        try:
            self._run_cycle(r, c)
        except Exception as e:                  # _finish() lỗi (vd gửi web): báo lên trang thay vì chết lặng
            self.error = f"{type(e).__name__}: {e}"
            self.phase = "error"
            self._set_step("Lỗi: " + self.error)
        finally:
            # Luôn nhả khoá mẻ, kể cả khi _finish() lỗi: không thì máy từ chối cả mẻ mới lẫn cập nhật model.
            batch_lock.release()
            self.running = False

    def _run_cycle(self, r, c):
        try:
            if self.pill.on:
                self._set_step("Tắt predict tay...")
                self.pill.stop_and_wait()
            if self.pill.predictor is None or model_update.loaded_is_stale(
                    self.pill.model_dir, PILL_DIR, ignore=self.pill.bad_model_dir):
                self._set_step("Đang nạp model...")
            self.pill.ensure_loaded()
            self._check()

            # ----- Khay 1 -----
            self.phase = "tray1"
            self.pill.last_result = None      # ảnh xem trước (?overlay=1) không vẽ khung cũ của mẻ trước
            self._set_step(f"Servo về {c['servo_home']}°")
            self._servo(c["servo_home"])
            # Servo 2 về khay 1: chu trình trước để nó ở khay 2 -> không về thì thuốc khay 1
            # rơi vào khay 2 và kết quả gửi đi sai
            self._set_step(f"Servo 2 về khay 1 ({SERVO2_START_ANGLE}°)")
            self._servo2(SERVO2_START_ANGLE)
            self._set_step(f"Khay 1: lắc động cơ 1 (±{c['swing']}°), đợi thuốc lọt xuống")
            r.command_stepper("1", zero=True, mode="swing", swing=c["swing"])
            t0 = time.monotonic()
            self.need_still = c["t"]

            def shake_done(gate, now):
                self.shake_s = now - t0
                return self.shake_s >= c["tmin"] and self.still_s >= c["t"]

            self._watch(shake_done)
            r.command_stepper("1", mode="stop")
            self._set_step(f"Khay 1: đã dừng động cơ 1, đợi khay yên {c['settle']:g}s")
            t_stop = time.monotonic()
            self.need_still = c["settle"]
            self._watch(lambda g, now: now - max(g.still_since, t_stop) >= c["settle"], count_live=False)
            self._send(1, self._final(1))

            # ----- Khay 2 -----
            self.phase = "move"
            self.change_limit = tray_change.MIN_PIXELS   # khay 2 trống: bỏ ngưỡng của viên ở khay 1
            self.pill.last_result = None      # đang đổi khay: khung của khay 1 không còn khớp hình
            self._set_step(f"Servo 2 quay tới {SERVO2_TRAY2_ANGLE}° sang khay 2")
            self._servo2(SERVO2_TRAY2_ANGLE)
            if c["pause"] > 0:
                self._set_step(f"Servo 2 đã tới khay 2, nghỉ {c['pause']:g}s")
                self._sleep(c["pause"])
            self._set_step(f"Servo {c['servo_dump']}°: đổ thuốc còn lại xuống khay 2")
            self._servo(c["servo_dump"])
            self.phase = "tray2"
            self.pill.last_result = None
            self._set_step(f"Khay 2: đợi khay yên {c['t2']:g}s")
            self.need_still = c["t2"]
            self._watch(lambda g, now: self.still_s >= c["t2"])
            self._send(2, self._final(2))
            self._set_step(f"Servo về {c['servo_home']}°")
            self._servo(c["servo_home"])
            finished = True
        except Aborted:
            r.command_stepper("all", mode="stop")
            self.phase = "aborted"
            self._set_step("Đã huỷ chu trình")
            finished = False
        except Exception as e:
            r.command_stepper("all", mode="stop")
            self.error = f"{type(e).__name__}: {e}"
            self.phase = "error"
            self._set_step("Lỗi: " + self.error)
            finished = False
        if finished:
            self._finish()

    def _finish(self):
        """Hết chu trình: đợi gửi xong kết quả các khay, rồi báo web kết thúc mẻ."""
        bid = self.batch_id
        if bid is None:
            self.phase = "done"
            self._set_step("XONG chu trình (chạy thử)")
            return
        self.phase = "finishing"
        self._set_step("Đợi gửi xong kết quả lên web...")
        for t in self._uploads:
            t.join(60)
        failed = [r["tray"] for r in self.results if r["web"] not in ("ok", "skip")]
        if failed:
            self.finish = "skip"
            self.finish_msg = (f"khay {', '.join(map(str, failed))} gửi lỗi -> không tự kết thúc, "
                               "người vận hành kiểm tra rồi bấm Kết thúc")
        else:
            self.finish = "pending"
            self.finish_msg = "đang báo web kết thúc mẻ..."
            ok, msg = self.web.finish_batch(bid)
            self.finish, self.finish_msg = ("ok" if ok else "error"), msg
        print(f"[Web] Mẻ {bid}: {self.finish_msg}")
        self.phase = "done"
        self._set_step("XONG chu trình")

    def state(self):
        return {"running": self.running, "step": self.step, "error": self.error,
                "batch_id": self.batch_id, "phase": self.phase, "finish": self.finish,
                "finish_msg": self.finish_msg, "cfg": self.cfg, "tmin": self.cfg["tmin"],
                "shake_s": round(self.shake_s), "still_s": round(self.still_s, 1),
                "need_still": self.need_still, "temp_count": self.temp_count, "results": self.results,
                "warnings": self.warnings}

    def close(self):
        self.stop()
        if self._thread is not None:
            self._thread.join(5)


# ======================= ROBOT =======================
class Robot:
    def __init__(self):
        self.lock = threading.Lock()
        self.stepper = {k: Stepper(k, p) for k, p in STEPPER_PINS.items()}
        self.stepper_driver = StepperDriver(list(self.stepper.values()))
        self.servo = ServoMotor(SERVO_PIN)
        self.servo2 = ServoMotor(SERVO2_PIN, channel=1, start=SERVO2_START_ANGLE, name="Servo2",
                                release_after=SERVO2_RELEASE_AFTER,
                                min_pulse=SERVO2_MIN_PULSE, max_pulse=SERVO2_MAX_PULSE, speed=SERVO2_SPEED)
        self.mock = all(s.dev is None for s in self.stepper.values()) and self.servo.dev is None
        self.last_ping = time.monotonic()
        self._running = True
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        last = time.monotonic()
        while self._running:
            time.sleep(LOOP_DT)
            now = time.monotonic()
            dt, last = now - last, now
            if WATCHDOG_TIMEOUT is not None and now - self.last_ping > WATCHDOG_TIMEOUT:
                if any(s.mode != "stop" for s in self.stepper.values()):
                    print("[Watchdog] Mất kết nối web -> dừng động cơ bước")
                    self.command_stepper("all", mode="stop")
            with self.lock:
                self.servo.update(dt)
                self.servo2.update(dt)

    def command_stepper(self, name, **kw):
        targets = list(self.stepper.values()) if name == "all" else [self.stepper[name]]
        for s in targets:
            s.command(**kw)
        # Lệnh "all": cho các động cơ bắt đầu cùng 1 thời điểm để bước đều nhau
        if name == "all":
            for s in targets:
                s.next_t = 0.0
        self.stepper_driver.wake.set()
        print(f"[Stepper {name}] {kw}")

    def set_servo(self, angle=None, speed=None):
        speed = None if speed is None else clamp(speed, 5, 600)      # kiểm tra hết trước khi đổi
        angle = None if angle is None else clamp(angle, 0, 180)
        with self.lock:
            if speed is not None:
                self.servo.speed = speed
            if angle is not None:
                self.servo.target = angle
        print(f"[Servo] góc -> {self.servo.target:.0f}°  tốc độ {self.servo.speed:.0f}°/s")

    def set_servo2(self, angle=None, speed=None):
        speed = None if speed is None else clamp(speed, 5, 600)      # kiểm tra hết trước khi đổi
        angle = None if angle is None else clamp(angle, SERVO2_MIN_ANGLE, SERVO2_MAX_ANGLE)
        with self.lock:
            if speed is not None:
                self.servo2.speed = speed
            if angle is not None:
                self.servo2.target = angle
        print(f"[Servo2] góc -> {self.servo2.target:.0f}°  tốc độ {self.servo2.speed:.0f}°/s")

    def stop_all(self):
        self.command_stepper("all", mode="stop")
        with self.lock:
            self.servo.target = self.servo.angle      # dừng servo tại chỗ
            self.servo2.target = self.servo2.angle
        print("[STOP] Dừng tất cả")

    def state(self):
        with self.lock:
            sv = {"target": self.servo.target, "angle": round(self.servo.angle, 1),
                  "speed": self.servo.speed}
            sv2 = {"target": self.servo2.target, "angle": round(self.servo2.angle, 1),
                   "speed": self.servo2.speed}
        return {
            "mock": self.mock,
            "stepper": {k: s.state() for k, s in self.stepper.items()},
            "servo": sv,
            "servo2": sv2,
        }

    def close(self):
        self._running = False
        time.sleep(LOOP_DT * 2)
        self.stepper_driver.close()
        self.servo.close()
        self.servo2.close()


# ======================= WEB =======================
robot = Robot()
camera = Camera()
pill = PillAnalyzer(camera)
pill_rec = PillRecorder(camera, pill)
web = WebClient(WEB_SERVER_URL, WEB_API_KEY)
auto = AutoCycle(robot, camera, pill, web)
model_updater = model_update.ModelUpdater()
batch_lock = model_update.BatchLock()
app = Flask(__name__)
app.json.ensure_ascii = False      # JSON trả về giữ nguyên tiếng Việt (dễ đọc khi gỡ lỗi)


def full_state():
    s = robot.state()
    s["camera"] = camera.state()
    s["pill"] = pill.state()
    s["pill"]["rec"] = pill_rec.state()
    s["auto"] = auto.state()
    s["web"] = web.state()
    return s


def _safe(name):
    if "/" in name or "\\" in name or name.startswith("."):
        abort(400)
    return name


@app.route("/")
def index():
    return render_template("index_servo2.html", steppers=list(STEPPER_PINS), s2min=SERVO2_MIN_ANGLE, s2max=SERVO2_MAX_ANGLE,
                                  maxrpm=MAX_RPM, swing=DEFAULT_SWING, afields=AUTO_FIELDS, acfg=auto.cfg, maxzoom=MAX_ZOOM,
                                  tuning=[("sharpness", "Độ nét"), ("ev", "Độ sáng (EV)"),
                                          ("contrast", "Tương phản"), ("saturation", "Độ đậm màu")],
                                  tmin={k: v[0] for k, v in IMAGE_TUNING.items()},
                                  tmax={k: v[1] for k, v in IMAGE_TUNING.items()})


@app.route("/video")
def video():
    return Response(camera.frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/state")
def state():
    return jsonify(full_state())


@app.route("/ping", methods=["POST"])
def ping():
    robot.last_ping = time.monotonic()
    return jsonify(full_state())


@app.route("/stepper/<name>", methods=["POST"])
def stepper(name):
    if name not in robot.stepper and name != "all":
        return jsonify(error="sai tên động cơ"), 404
    d = request.get_json(silent=True) or {}
    robot.last_ping = time.monotonic()
    robot.command_stepper(name, mode=d.get("mode"), rpm=d.get("rpm"), swing=d.get("swing"),
                          angle=d.get("angle"), zero=bool(d.get("zero")), move=d.get("move"))
    return jsonify(full_state())


@app.route("/servo2", methods=["POST"])
def servo2():
    d = request.get_json(silent=True) or {}
    robot.set_servo2(d.get("angle"), d.get("speed"))
    return jsonify(full_state())


@app.route("/servo", methods=["POST"])
def servo():
    d = request.get_json(silent=True) or {}
    robot.set_servo(d.get("angle"), d.get("speed"))
    return jsonify(full_state())


@app.route("/pill/toggle", methods=["POST"])
def pill_toggle():
    with auto.start_lock:                # cùng khoá với Bắt đầu: không bật predict tay chen vào lúc chu trình vừa chạy
        if auto.running:
            pill.error = "Chu trình tự động đang chạy - không bật predict tay được"
        else:
            pill.set_on(not pill.on)
    return jsonify(full_state())


@app.errorhandler(ValueError)
def bad_value(e):
    """Số không hợp lệ (NaN, vô cực, chữ) gửi tới các nút điều khiển -> báo lỗi 400, không làm gì."""
    return jsonify(ok=False, error=f"Giá trị không hợp lệ: {e}"), 400


@app.route("/auto/start", methods=["POST"])
def auto_start():
    d = request.get_json(silent=True) or {}
    ok, msg = auto.start(d)
    return jsonify(ok=ok, error=None if ok else msg, state=full_state())


# ======================= API CHO WEB (backend nhóm web gọi vào) =======================
# Tài liệu: API.md. Không cần khoá (mạng ZeroTier riêng, máy mới phải được duyệt).
def _batch_id(d):
    """Lấy batch_id số nguyên dương từ body JSON, sai -> None."""
    v = d.get("batch_id")
    if isinstance(v, bool):
        return None
    try:
        v = int(v)
    except (TypeError, ValueError):
        return None
    return v if v > 0 and str(d.get("batch_id")).strip().lstrip("+").isdigit() else None


def _api_status():
    a = auto.state()
    return {"running": a["running"], "batch_id": a["batch_id"], "phase": a["phase"],
            "step": a["step"], "error": a["error"],
            "finish": a["finish"], "finish_msg": a["finish_msg"],
            "progress": {"shake_s": a["shake_s"], "tmin": a["tmin"], "still_s": a["still_s"],
                         "need_still": a["need_still"], "temp_count": a["temp_count"]},
            "results": [{"tray": r["tray"], "count": r["count"], "defective": r["defective"],
                         "counts": r["counts"], "web": r["web"], "web_msg": r["web_msg"],
                         "image": r.get("image"), "image_msg": r.get("image_msg", "")}
                        for r in a["results"]],
            "server": web.state(),
            "model": {**model_updater.state(), "loaded_version": pill.model_version,
                      "loaded": pill.predictor is not None}}


@app.route("/api/start", methods=["POST"])
def api_start():
    """Web bấm Start mẻ -> Pi chạy chu trình và gửi kết quả 2 khay lên mẻ đó."""
    d = request.get_json(silent=True) or {}
    bid = _batch_id(d)
    if bid is None:
        return jsonify(ok=False, error="Thiếu hoặc sai batch_id (số nguyên dương)"), 400
    if auto.running:
        return jsonify(ok=False, error=f"Máy đang chạy mẻ {auto.batch_id}", status=_api_status()), 409
    ok, msg = auto.start(batch_id=bid)
    if not ok:
        return jsonify(ok=False, error=msg, status=_api_status()), 409
    print(f"[API] Web yêu cầu chạy mẻ {bid} (từ {request.remote_addr})")
    return jsonify(ok=True, batch_id=bid, status=_api_status())


@app.route("/api/stop", methods=["POST"])
def api_stop():
    """Web bấm Pause / Stop / Huỷ mẻ -> Pi dừng chu trình (chỉ khi đúng mẻ đang chạy)."""
    d = request.get_json(silent=True) or {}
    bid = _batch_id(d)
    if bid is None:
        return jsonify(ok=False, error="Thiếu hoặc sai batch_id (số nguyên dương)"), 400
    if not auto.running:
        return jsonify(ok=True, stopped=False, message="Máy không chạy mẻ nào", status=_api_status())
    if auto.batch_id != bid:
        return jsonify(ok=False, error=f"Máy đang chạy mẻ {auto.batch_id}, không phải mẻ {bid}",
                       status=_api_status()), 409
    auto.stop()
    print(f"[API] Web yêu cầu dừng mẻ {bid} (từ {request.remote_addr})")
    return jsonify(ok=True, stopped=True, batch_id=bid, status=_api_status())


@app.route("/api/update_model", methods=["POST"])
def api_update_model():
    """Web vừa xuất bản model -> chạy OTA 1 lần (tải, kiểm SHA-256, self-test, đổi bản) rồi nạp lại model.

    Đang chạy mẻ thì từ chối (409): web gọi lại khi mẻ kết thúc. Trả lời ngay, OTA chạy nền;
    tiến trình xem ở "model" trong /api/status.
    """
    def busy():
        return f"Máy đang chạy mẻ {auto.batch_id}" if auto.running else None

    ok, msg = model_updater.start(busy, pill.reload)
    if not ok:
        # reason: web chọn cách gọi lại (updating: gọi lại sau ít phút; batch: gọi lại khi hết mẻ)
        reason = "updating" if model_updater.updating else "batch"
        return jsonify(ok=False, error=msg, reason=reason, status=_api_status()), 409
    print(f"[API] Web yêu cầu cập nhật model (từ {request.remote_addr})")
    return jsonify(ok=True, message=msg, status=_api_status()), 202


@app.route("/api/status")
def api_status():
    return jsonify(_api_status())


@app.route("/api/retry_image", methods=["POST"])
def api_retry_image():
    """Web bấm "Thử lại" ảnh khay -> lấy ảnh trong results/ gửi lại lên web (1 lần, trả lời ngay)."""
    d = request.get_json(silent=True) or {}
    bid = _batch_id(d)
    tray = d.get("tray")
    if bid is None or tray not in (1, 2):
        return jsonify(ok=False, error="Thiếu hoặc sai batch_id / tray (1 hoặc 2)"), 400
    name = find_result(bid, tray)
    jpg_path = None
    if name:                                 # ưu tiên ảnh sạch đã gửi web; bản cũ chỉ có ảnh đã vẽ
        for suffix in ("_raw.jpg", ".jpg"):
            if os.path.isfile(os.path.join(RESULT_DIR, name + suffix)):
                jpg_path = os.path.join(RESULT_DIR, name + suffix)
                break
    if not jpg_path:
        return jsonify(ok=False, error=f"Pi không còn ảnh khay {tray} của mẻ {bid}"), 404
    with open(jpg_path, "rb") as f:
        jpg = f.read()
    ok, msg = web.put_tray_image(bid, tray, jpg, retry=False)
    print(f"[API] Web yêu cầu gửi lại ảnh mẻ {bid} khay {tray}: {msg}")
    if auto.batch_id == bid:                 # cập nhật trạng thái đang hiện trên web
        for item in auto.results:
            if item["tray"] == tray:
                item.update(image="ok" if ok else "error", image_msg=msg)
    _note_web_status(name, f"gửi lại: {msg}", key="image")
    if not ok:
        return jsonify(ok=False, error=msg), 502
    return jsonify(ok=True, message=msg)


# ---------- cấu hình cho web quản lý (trang "Cấu hình máy") ----------
# hardware.json chỉ được đọc lúc khởi động (chân GPIO, PWM đã được cấp cho động cơ), nên lưu
# xong phải CHẠY LẠI chương trình mới có hiệu lực. HW_SAVED là nội dung đang nằm trong file;
# HW là cái chương trình đang thực sự dùng. Hai cái khác nhau -> restart_required.
# Bản này dùng mô tả phần cứng riêng (config.SERVO2_HARDWARE_FIELDS): 1 động cơ bước + 2 servo.
HW_SAVED = copy.deepcopy(HW)
PROCESS_FIELDS = [
    config_files.field(k, label, "int" if float(step).is_integer() else "float", lo, hi, step, unit, group)
    for k, label, unit, _, lo, hi, step, group in AUTO_FIELDS
]


# Camera: dùng đúng giới hạn của giao diện Pi (IMAGE_TUNING, WB_GAIN_RANGE, MAX_ZOOM, CAM_MODES).
_f = config_files.field
CAMERA_FIELDS = [
    _f("mode", "Khung hình", "choice", group="Khung hình",
       hint="4:3 rộng nhất; 16:9 hẹp (như zoom sẵn); 1:1 vuông. Đổi khung thì khởi động lại camera vài giây.",
       options=[{"value": m, "label": m} for m in CAM_MODES]),
    _f("quality", "Chất lượng", "choice", group="Khung hình",
       hint="Nét: đọc đủ cảm biến (4:3, 1:1 còn 15 fps). Mượt: 30 fps nhưng mờ hơn.",
       options=[{"value": "hq", "label": "Nét"}, {"value": "fast", "label": "Mượt"}]),
    _f("hflip", "Lật ngang", "bool", group="Khung hình"),
    _f("vflip", "Lật dọc", "bool", group="Khung hình"),
    _f("zoom", "Zoom", "float", 1.0, MAX_ZOOM, 0.1, "x", "Khung hình"),
    _f("pan_x", "Dịch ngang", "float", -1.0, 1.0, 0.05, "", "Khung hình", hint="-1 trái, 0 giữa, 1 phải (khi zoom > 1)."),
    _f("pan_y", "Dịch dọc", "float", -1.0, 1.0, 0.05, "", "Khung hình", hint="-1 trên, 0 giữa, 1 dưới (khi zoom > 1)."),
    _f("ev", "Độ sáng (EV)", "float", *IMAGE_TUNING["ev"][:2], 0.1, "", "Chỉnh ảnh",
       hint="Âm = tối hơn, dương = sáng hơn."),
    _f("sharpness", "Độ nét", "float", *IMAGE_TUNING["sharpness"][:2], 0.1, "", "Chỉnh ảnh"),
    _f("contrast", "Tương phản", "float", *IMAGE_TUNING["contrast"][:2], 0.05, "", "Chỉnh ảnh"),
    _f("saturation", "Độ đậm màu", "float", *IMAGE_TUNING["saturation"][:2], 0.05, "", "Chỉnh ảnh"),
    _f("awb_auto", "Cân bằng trắng tự động", "bool", group="Cân bằng trắng",
       hint="Tắt = dùng gain đỏ / xanh dương cố định bên dưới (màu ổn định hơn cho model)."),
    _f("red_gain", "Gain đỏ", "float", *WB_GAIN_RANGE, 0.01, "", "Cân bằng trắng",
       hint="Đổi gain sẽ tắt cân bằng trắng tự động và tự bù màu."),
    _f("blue_gain", "Gain xanh dương", "float", *WB_GAIN_RANGE, 0.01, "", "Cân bằng trắng"),
    _f("wb_track", "Tự bù khi ánh sáng đổi màu", "bool", group="Cân bằng trắng",
       hint="Chỉ có tác dụng sau khi khoá màu bằng giấy trắng trên giao diện Pi."),
]


def _camera_save(values):
    """Chỉ gửi các khoá THAY ĐỔI cho camera (đổi gain sẽ tắt AWB, nên không gửi lại gain cũ)."""
    changed = {k: v for k, v in values.items() if camera.cfg.get(k) != v}
    if not changed:
        return True, "ok"
    return camera.set_frame(changed)


PREVIEW_WIDTH = 720           # ảnh xem trước gửi cho web (nhẹ, đủ thấy màu / độ sáng)


def _config_sections():
    return [
        {"name": "hardware", "title": "Phần cứng", "apply": "restart",
         "fields": config_files.SERVO2_HARDWARE_FIELDS,
         "values": config_files.servo2_hardware_form(HW_SAVED),
         "defaults": config_files.servo2_hardware_form(config_files.DEFAULTS["hardware"])},
        {"name": "process", "title": "Chu trình tự động", "apply": "live",
         "fields": PROCESS_FIELDS, "values": dict(auto.cfg),
         "defaults": {spec["key"]: _PD[spec["key"]] for spec in PROCESS_FIELDS}},
        {"name": "camera", "title": "Camera", "apply": "live",
         "fields": CAMERA_FIELDS, "values": {spec["key"]: camera.cfg[spec["key"]] for spec in CAMERA_FIELDS},
         "defaults": {spec["key"]: CAM_DEFAULTS[spec["key"]] for spec in CAMERA_FIELDS}},
    ]


def _config_body(**extra):
    return {"ok": True, "sections": _config_sections(),
            "restart_required": HW_SAVED != HW, "running": auto.running, **extra}


# Chữ trên ảnh xem trước khi chu trình đang chạy (OpenCV không vẽ được chữ có dấu).
AUTO_OVERLAY_TEXT = {
    "prepare": "auto: preparing",
    "tray1": "auto: tray 1",
    "move": "auto: moving to tray 2",
    "tray2": "auto: tray 2",
    "finishing": "auto: sending results",
}


@app.route("/api/camera/preview.jpg")
def api_camera_preview():
    """Ảnh camera hiện tại (thu nhỏ) cho web: trang Cấu hình máy (ảnh gốc, để chỉnh camera)
    và nút "Xem camera" ở trang mẻ (?overlay=1: vẽ thêm khung / nhãn của lần predict gần nhất).

    Chỉ làm khi web hỏi: không ai hỏi thì không nén, không gửi gì.
    """
    img = camera.last_raw
    if img is None:
        return jsonify(ok=False, error="Camera chưa có ảnh"), 503
    if request.args.get("overlay") == "1":
        # Chỉ vẽ kết quả có sẵn, không chạy model thêm. Khung là của lần predict gần nhất
        # (Pi predict lại khi cảnh vừa đứng yên), nên lúc khay đang chạy có thể lệch một nhịp.
        # OpenCV không vẽ được chữ có dấu -> chữ trên ảnh để không dấu / tiếng Anh, giống video quay.
        if auto.running:
            # Chu trình gọi predict trực tiếp (pill.on = False): vẽ kết quả của khay đang đếm.
            # Lúc chuyển khay / chuẩn bị thì không vẽ khung (khung cũ không khớp hình).
            phase = auto.phase
            res = pill.last_result if phase in ("tray1", "tray2") else None
            st = AUTO_OVERLAY_TEXT.get(phase, f"auto: {phase}")
            if res is not None and pill.summary and pill.summary.get("count_only"):
                st += "  (quick count, no labels)"
        else:
            res = pill.last_result if pill.on else None
            st = ("predict: OFF" if not pill.on else "predict: loading model" if pill.loading else
                  "predict: waiting for scene change" if pill.waiting else "")
        if camera.wb_busy:
            st += "  color: correcting light change"
        img = draw_pill_overlay(img, res, st.strip())
    h, w = img.shape[:2]
    if w > PREVIEW_WIDTH:
        img = cv2.resize(img, (PREVIEW_WIDTH, round(h * PREVIEW_WIDTH / w)), interpolation=cv2.INTER_AREA)
    ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        return jsonify(ok=False, error="Không mã hoá được ảnh"), 500
    return Response(jpg.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/api/config")
def api_config():
    """Cấu hình đang lưu + mô tả từng ô nhập (nhãn, đơn vị, giới hạn) để web vẽ form."""
    return jsonify(_config_body())


@app.route("/api/config/<name>", methods=["PUT"])
def api_config_save(name):
    """Lưu một nhóm cấu hình. Body: {"values": {khoá: giá trị}} hoặc {"reset": true}.

    Giá trị sai bị TỪ CHỐI (400, kèm lỗi theo khoá), không tự kéo về giới hạn như form trên Pi.
    """
    global HW_SAVED
    if name not in ("hardware", "process", "camera"):
        return jsonify(ok=False, error=f"Không có nhóm cấu hình {name}"), 404
    if auto.running:
        return jsonify(ok=False, error="Chu trình đang chạy - dừng rồi mới đổi cấu hình"), 409
    d = request.get_json(silent=True) or {}
    reset = d.get("reset") is True

    if name == "camera":
        if reset:
            clean = {spec["key"]: CAM_DEFAULTS[spec["key"]] for spec in CAMERA_FIELDS}
        else:
            clean, errors = config_files.validate(CAMERA_FIELDS, d.get("values"))
            if errors:
                return jsonify(ok=False, errors=errors,
                               error=config_files.error_text(CAMERA_FIELDS, errors)), 400
        ok, msg = _camera_save(clean)
        if not ok:
            # Không có camera / đang quay video (không đổi khung được): báo lại, không lưu gì.
            return jsonify(ok=False, error=msg), 409
    elif name == "process":
        if reset:
            auto.reset_cfg()
        else:
            clean, errors = config_files.validate(PROCESS_FIELDS, d.get("values"))
            if errors:
                return jsonify(ok=False, errors=errors,
                               error=config_files.error_text(PROCESS_FIELDS, errors)), 400
            auto.set_cfg(clean)
    else:
        if reset:
            merged = copy.deepcopy(config_files.DEFAULTS["hardware"])
        else:
            clean, errors = config_files.validate_hardware_servo2(HW_SAVED, d.get("values"))
            if errors:
                return jsonify(ok=False, errors=errors,
                               error=config_files.error_text(config_files.SERVO2_HARDWARE_FIELDS, errors)), 400
            merged = {**HW_SAVED, **clean}
        config_files.save("hardware", merged)
        HW_SAVED = merged
    print(f"[API] Web {'đưa về mặc định' if reset else 'lưu'} cấu hình {name} (từ {request.remote_addr})")
    return jsonify(_config_body())


@app.route("/auto/config", methods=["POST"])
def auto_config():
    """Lưu thông số (không chạy). Gửi {"reset": true} để về mặc định trong code."""
    d = request.get_json(silent=True) or {}
    if auto.running:
        return jsonify(ok=False, error="Chu trình đang chạy - dừng rồi mới đổi thông số", state=full_state())
    auto.reset_cfg() if d.get("reset") else auto.set_cfg(d)
    return jsonify(ok=True, state=full_state())


@app.route("/auto/stop", methods=["POST"])
def auto_stop():
    auto.stop()
    return jsonify(full_state())


@app.route("/pill/record/start", methods=["POST"])
def pill_record_start():
    return _result(pill_rec.start())


@app.route("/pill/record/stop", methods=["POST"])
def pill_record_stop():
    return _result(pill_rec.stop())


@app.route("/pill/image")
def pill_image():
    if pill.jpg is None:
        abort(404)
    return Response(pill.jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/stop", methods=["POST"])
def stop():
    auto.stop()
    robot.stop_all()
    return jsonify(full_state())


def _result(ok_msg):
    ok, msg = ok_msg
    return jsonify(ok=True, file=msg) if ok else jsonify(ok=False, error=msg)


@app.route("/record/start", methods=["POST"])
def record_start():
    return _result(camera.start_record())


@app.route("/record/stop", methods=["POST"])
def record_stop():
    return _result(camera.stop_record())


@app.route("/camera/frame", methods=["POST"])
def camera_frame():
    ok, msg = camera.set_frame(request.get_json(silent=True) or {})
    return jsonify(ok=ok, error=None if ok else msg, camera=camera.state())


@app.route("/camera/wb_calibrate", methods=["POST"])
def camera_wb_calibrate():
    ok, msg = camera.calibrate_wb()
    return jsonify(ok=ok, msg=msg, error=None if ok else msg, camera=camera.state())


@app.route("/camera/focus_reset", methods=["POST"])
def camera_focus_reset():
    camera.reset_focus_peak()
    return jsonify(ok=True)


@app.route("/snapshot", methods=["POST"])
def snapshot():
    return _result(camera.snapshot())


@app.route("/files")
def files():
    out = []
    for n in sorted(os.listdir(VIDEO_DIR), reverse=True):
        if n.endswith((".mp4", ".jpg")) and n not in (camera.rec_file, pill_rec.state()["file"]):
            size = os.path.getsize(os.path.join(VIDEO_DIR, n))
            out.append({"name": n, "size": f"{size / 1024 / 1024:.1f} MB"})
    return jsonify(files=out)


@app.route("/files/<name>", methods=["GET"])
def get_file(name):
    return send_from_directory(VIDEO_DIR, _safe(name))


@app.route("/files/<name>", methods=["DELETE"])
def delete_file(name):
    path = os.path.join(VIDEO_DIR, _safe(name))
    if name in (camera.rec_file, pill_rec.state()["file"]) or not os.path.isfile(path):
        return jsonify(ok=False)
    os.remove(path)
    return jsonify(ok=True)


def shutdown(*_):
    print("\nĐang dừng và giải phóng GPIO / camera...")
    auto.close()
    web.close()
    pill_rec.close()
    pill.close()
    robot.close()
    camera.close()
    sys.exit(0)


if __name__ == "__main__":
    sys.setswitchinterval(0.0005)   # luồng động cơ bước lấy lại CPU nhanh hơn khi camera đang chạy
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    print(f"Mở trình duyệt: http://<ip-pi>:{PORT}")
    app.run(host="0.0.0.0", port=PORT, threaded=True)
