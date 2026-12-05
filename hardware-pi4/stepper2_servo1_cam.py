"""Điều khiển 2 động cơ bước + 1 servo + Camera Pi (xem + quay video) qua trình duyệt (Raspberry Pi 4).

- Động cơ bước 28BYJ-48 (driver ULN2003, half-step 4096 bước/vòng), điều khiển RIÊNG từng động cơ:
    quay thuận / quay ngược liên tục, lắc qua lại (0° ⇄ biên độ), đi tới góc, về 0, đặt 0,
    chỉnh tốc độ (vòng/phút). Có thẻ "Cả 2 động cơ" để ra lệnh cho cả 2 cùng lúc.
- Servo: chỉnh góc 0..180° và tốc độ quay (độ/giây).
- Camera Pi (cổng CSI): xem trực tiếp, nút RECORD quay video .mp4, nút chụp ảnh .jpg,
    file lưu ở thư mục videos/ (xem / tải / xoá ngay trên web).

Sơ đồ nối dây (số BCM, trong ngoặc là chân vật lý) - xem chi tiết HUONG_DAN_LAP_MACH_STEPPER.md:
    Động cơ bước 1 (ULN2003 #1): IN1 -> GPIO5  (pin 29)  IN2 -> GPIO6  (pin 31)
                                 IN3 -> GPIO13 (pin 33)  IN4 -> GPIO19 (pin 35)
    Động cơ bước 2 (ULN2003 #2): IN1 -> GPIO16 (pin 36)  IN2 -> GPIO20 (pin 38)
                                 IN3 -> GPIO21 (pin 40)  IN4 -> GPIO26 (pin 37)
    ULN2003 "+" -> 5V nguồn ngoài, "-" -> GND chung.
    Servo: tín hiệu (cam) -> GPIO18 (pin 12, PWM phần cứng), đỏ -> 5V nguồn ngoài, nâu -> GND chung.
           Thêm dòng  dtoverlay=pwm,pin=18,func=2  vào /boot/firmware/config.txt rồi reboot
           để servo không rung (không có thì tự dùng PWM phần mềm).
    Camera: cáp dẹt vào cổng CSI.
    GND của Pi, 2 ULN2003, nguồn servo PHẢI NỐI CHUNG. Không lấy nguồn động cơ từ chân 5V của Pi.

Chạy:  python3 stepper2_servo1_cam.py      rồi mở  http://<ip-pi>:5000
Không có GPIO / camera (chạy trên PC) thì phần đó tự chuyển sang chế độ mô phỏng.
"""
import json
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
from flask import (Flask, Response, abort, jsonify, render_template_string, request,
                   send_from_directory)

# ======================= CẤU HÌNH =======================
STEPPER_PINS = {
    "1": (5, 6, 13, 19),      # IN1, IN2, IN3, IN4
    "2": (16, 20, 21, 26),
}
# GPIO18 (pin 12) = PWM PHẦN CỨNG -> servo không rung (cần dtoverlay=pwm,pin=18,func=2, xem docstring
# HardwarePWMServo). Chân khác (vd 17) dùng PWM phần mềm: xung bị lệch khi CPU bận -> servo rung.
SERVO_PIN = 18

# --- Động cơ bước 28BYJ-48 ---
STEPS_PER_REV = 4096          # half-step
MIN_STEP_DELAY = 0.0008       # giây, bước nhanh nhất (~18 vòng/phút). Nhỏ hơn dễ trượt bước
DEFAULT_RPM = 12              # vòng/phút
MAX_RPM = 15
DEFAULT_SWING = 180           # biên độ lắc mặc định (độ)
STEPPER_HOLD = False          # True = giữ điện cuộn dây khi đứng yên (giữ lực nhưng nóng)

# --- Servo ---
# Độ rộng xung (giây) ứng với 0° và 180°. Servo kêu rè ở biên -> thu hẹp (vd 0.0006 .. 0.0024).
SERVO_MIN_PULSE = 0.0005
SERVO_MAX_PULSE = 0.0025
SERVO_START_ANGLE = 45        # góc khi khởi động
SERVO_DEFAULT_SPEED = 120     # độ/giây
SERVO_RELEASE_AFTER = 1.0     # giây đứng yên rồi ngắt xung (chống rung). None = luôn giữ lực

# --- Camera ---
# Khung hình (chọn trên web, mục "Khung camera"):
#   "16:9": cảm biến ov5647 cắt giữa -> góc nhìn HẸP (như zoom sẵn)
#   "4:3" : dùng toàn bộ cảm biến -> góc nhìn RỘNG nhất
#   "1:1" : khung VUÔNG, cắt giữa toàn bộ cảm biến (giữ hết chiều cao)
# Chất lượng:
#   "hq"  : NÉT - đọc cảm biến đầy đủ 2592x1944 (không gộp điểm ảnh), video 1080p. 4:3 và 1:1 còn 15 fps.
#   "fast": MƯỢT - 4:3 / 1:1 đọc cảm biến kiểu gộp 2x2 (1296x972) nên mờ hơn, nhưng 30 fps.
# Mỗi mục: (kích thước video, chế độ cảm biến (None = để picamera2 tự chọn), fps)
CAM_MODES = {
    "16:9": {"hq": ((1920, 1080), None, 30), "fast": ((1280, 720), None, 30)},
    "4:3": {"hq": ((1440, 1080), (2592, 1944), 15), "fast": ((1280, 960), (1296, 972), 30)},
    "1:1": {"hq": ((1080, 1080), (2592, 1944), 15), "fast": ((960, 960), (1296, 972), 30)},
}
BITRATE = {"hq": 12_000_000, "fast": 6_000_000}
# Chỉnh ảnh (thanh trượt trên web): (min, max, mặc định)
IMAGE_TUNING = {
    "sharpness": (0.0, 4.0, 1.3),     # độ nét (1 = mặc định libcamera; cao quá sẽ lộ hạt nhiễu)
    "ev": (-2.0, 2.0, 0.0),           # độ sáng (bù phơi sáng, đơn vị EV)
    "contrast": (0.5, 2.0, 1.1),      # tương phản
    "saturation": (0.0, 2.0, 1.1),    # độ đậm màu
}
VIEW_WIDTH = 1080             # chiều ngang tối đa ảnh xem trên web. Nhỏ hơn (vd 640) đỡ tốn CPU nhưng nhìn mờ hơn
MAX_ZOOM = 4.0
CAM_SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cam_settings.json")
CAM_DEFAULTS = {"mode": "16:9", "quality": "hq", "hflip": False, "vflip": False,
                "zoom": 1.0, "pan_x": 0.0, "pan_y": 0.0,
                **{k: v[2] for k, v in IMAGE_TUNING.items()}}
JPEG_QUALITY = 85            # chất lượng ảnh xem trên web (không ảnh hưởng video quay)
VIDEO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")

PILL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf-pill", "pill-ai-pi4-ncnn")
PILL_USE_GATE = True          # True = chỉ predict khi cảnh thay đổi rồi đứng yên (MotionGate). False = predict liên tục
# --- Chu trình tự động (nút "Bắt đầu") ---
AUTO_SWING = 480              # động cơ bước 1: lắc thuận 480° ⇄ ngược 480°
AUTO_TMIN = 60                # giây lắc tối thiểu
AUTO_T = 20                   # giây khay 1 phải yên (không có viên rớt) thì coi là xong
AUTO_T2 = 5                   # giây khay 2 phải yên sau khi servo đổ thuốc rồi mới predict
AUTO_SETTLE = 3               # giây khay phải yên sau khi dừng động cơ 1 / sau khi phát hiện thay đổi, rồi mới predict
AUTO_MAX_REPREDICT = 3        # khay cứ đổi trong lúc predict: predict lại tối đa N lần rồi gửi luôn (không kẹt mãi)
AUTO_TRAY_PAUSE = 1           # giây nghỉ sau khi động cơ 2 quay xong rồi servo mới đổ (chỉnh được trên web)
AUTO_TRAY_MOVE = 185          # động cơ bước 2: quay thêm bao nhiêu độ để đổi sang khay 2
AUTO_SERVO_HOME = 45          # góc servo bình thường
AUTO_SERVO_DUMP = 155         # góc servo để đổ thuốc còn lại xuống khay 2
RESULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
AUTO_SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "auto_settings.json")
# Các thông số chỉnh được trên web: (khoá, nhãn, đơn vị, mặc định, min, max, bước, nhóm).
# Giá trị trên là MẶC ĐỊNH; người dùng chỉnh trên web sẽ lưu vào auto_settings.json và dùng cho các lần sau.
AUTO_FIELDS = [
    ("tmin", "Lắc tối thiểu", "s", AUTO_TMIN, 0, 3600, 1, "Thời gian"),
    ("t", "Khay 1 yên", "s", AUTO_T, 1, 600, 1, "Thời gian"),
    ("t2", "Khay 2 yên", "s", AUTO_T2, 1, 600, 1, "Thời gian"),
    ("settle", "Yên sau khi dừng ĐC1", "s", AUTO_SETTLE, 0, 60, 0.5, "Thời gian"),
    ("pause", "Nghỉ trước khi đổ", "s", AUTO_TRAY_PAUSE, 0, 60, 0.5, "Thời gian"),
    ("max_repredict", "Predict lại tối đa", "lần", AUTO_MAX_REPREDICT, 0, 10, 1, "Thời gian"),
    ("swing", "ĐC1 lắc biên độ", "°", AUTO_SWING, 5, 3600, 1, "Góc"),
    ("tray_move", "ĐC2 quay thêm", "°", AUTO_TRAY_MOVE, -3600, 3600, 1, "Góc"),
    ("servo_home", "Servo bình thường", "°", AUTO_SERVO_HOME, 0, 180, 1, "Góc"),
    ("servo_dump", "Servo đổ", "°", AUTO_SERVO_DUMP, 0, 180, 1, "Góc"),
]

PILL_REC_BITRATE = "10M"      # bitrate video quay bên predict (độ phân giải gốc camera)
PILL_THREADS = 2              # luồng NCNN. Nhiều hơn thì nhanh hơn nhưng giật động cơ bước / stream

WATCHDOG_TIMEOUT = None       # giây mất kết nối web -> dừng động cơ bước. None = chạy tiếp
LOOP_DT = 0.02                # chu kỳ cập nhật servo (50 Hz)
PORT = 5000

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
    return max(lo, min(hi, v))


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
        with self.lock:
            if rpm is not None:
                self.rpm = clamp(float(rpm), 1, MAX_RPM)
            if swing is not None:
                self.swing = deg2steps(clamp(float(swing), 5, 3600))
            if zero:
                self.position = 0
            if move is not None:
                # Quay tương đối: thêm `move` độ (âm = quay ngược). Bấm liên tiếp khi đang quay thì cộng dồn.
                base = self.target if self.mode == "goto" else self.position
                self.target = base + deg2steps(float(move))
                mode = "goto"
            elif mode == "goto":
                self.target = deg2steps(float(angle or 0))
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
            for pin, v in zip(self.dev, values):
                pin.value = v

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

    def __init__(self, initial_angle):
        import glob
        chips = sorted(glob.glob("/sys/class/pwm/pwmchip*"))
        if not chips:
            raise RuntimeError("chưa bật PWM phần cứng (thiếu dtoverlay=pwm)")
        self.chip = chips[0]
        self.path = f"{self.chip}/pwm0"
        if not os.path.isdir(self.path):
            self._write(f"{self.chip}/export", "0")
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
        pulse = SERVO_MIN_PULSE + (SERVO_MAX_PULSE - SERVO_MIN_PULSE) * self._angle / 180
        self._write(f"{self.path}/duty_cycle", str(round(pulse * 1e9)))
        self._write(f"{self.path}/enable", "1")

    def detach(self):
        self._write(f"{self.path}/enable", "0")

    def close(self):
        try:
            self.detach()
            self._write(f"{self.chip}/unexport", "0")
        except OSError:
            pass


class ServoMotor:
    """Servo quay từ góc hiện tại tới góc đích với tốc độ speed (độ/giây)."""

    def __init__(self, pin):
        self.angle = float(SERVO_START_ANGLE)
        self.target = float(SERVO_START_ANGLE)
        self.speed = float(SERVO_DEFAULT_SPEED)
        self.idle_since = time.monotonic()
        self.attached = True
        self.dev = None
        self.hw = False
        if pin == 18:
            try:
                self.dev = HardwarePWMServo(self.angle)
                self.hw = True
                print("[Servo] GPIO18 - PWM PHẦN CỨNG (không rung)")
                return
            except Exception as e:
                print(f"[Servo] Không dùng được PWM phần cứng ({e}) -> dùng PWM phần mềm")
        try:
            from gpiozero import AngularServo
            self.dev = AngularServo(pin, min_angle=0, max_angle=180,
                                    min_pulse_width=SERVO_MIN_PULSE,
                                    max_pulse_width=SERVO_MAX_PULSE,
                                    initial_angle=self.angle)
            print(f"[Servo] GPIO{pin} - PWM PHẦN MỀM (servo có thể rung khi CPU bận)")
        except Exception as e:
            print(f"[Servo] Mô phỏng ({e})")

    def update(self, dt):
        diff = self.target - self.angle
        if abs(diff) > 0.01:
            step = self.speed * dt
            self.angle += clamp(diff, -step, step)
            self.attached = True
            if self.dev:
                self.dev.angle = clamp(self.angle, 0, 180)
            self.idle_since = time.monotonic()
        elif (SERVO_RELEASE_AFTER is not None and self.attached
              and time.monotonic() - self.idle_since > SERVO_RELEASE_AFTER):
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
        self.picam = None
        self.encoder = None
        self.rec_file = None
        self.rec_start = 0.0
        self._running = True
        # Lệnh quay/dừng phải chạy trên luồng camera (sống suốt chương trình): FfmpegOutput
        # gắn ffmpeg với luồng đã tạo nó, luồng request của Flask kết thúc là ffmpeg bị kill.
        self.cmds = queue.Queue()
        self.cfg = dict(CAM_DEFAULTS)
        try:
            with open(CAM_SETTINGS_FILE) as f:
                self.cfg.update({k: v for k, v in json.load(f).items() if k in CAM_DEFAULTS})
            if self.cfg["mode"] not in CAM_MODES:
                self.cfg["mode"] = CAM_DEFAULTS["mode"]
            if self.cfg["quality"] not in ("hq", "fast"):
                self.cfg["quality"] = CAM_DEFAULTS["quality"]
        except (OSError, ValueError):
            pass
        self.base_crop = None
        self.focus, self.focus_peak = None, 0.0
        self.last_raw = None          # ảnh gốc mới nhất (BGR) cho PillAnalyzer
        self._set_view_size()
        try:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            self._configure()
        except Exception as e:
            print(f"[Camera] Không mở được camera ({e})")
            self.picam = None
        threading.Thread(target=self._loop, daemon=True).start()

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
        self.picam.set_controls({"Sharpness": float(c["sharpness"]), "ExposureValue": float(c["ev"]),
                                 "Contrast": float(c["contrast"]), "Saturation": float(c["saturation"])})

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
        try:
            with open(CAM_SETTINGS_FILE, "w") as f:
                json.dump(self.cfg, f, indent=1)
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
        if d.get("reset"):
            new.update(zoom=1.0, pan_x=0.0, pan_y=0.0)
        new["zoom"] = clamp(new["zoom"], 1.0, MAX_ZOOM)
        new["pan_x"] = clamp(new["pan_x"], -1.0, 1.0)
        new["pan_y"] = clamp(new["pan_y"], -1.0, 1.0)
        need_reconfig = any(new[k] != self.cfg[k] for k in ("mode", "quality", "hflip", "vflip"))
        if need_reconfig and self.encoder is not None:
            return False, "Đang quay video - dừng quay rồi mới đổi khung / chất lượng / lật ảnh"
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
        img = self.picam.capture_array("main")
        self.last_raw = img
        self._measure_focus(img)
        if (img.shape[1], img.shape[0]) == self.view_size:
            return img
        return cv2.resize(img, self.view_size, interpolation=cv2.INTER_AREA)

    def _measure_focus(self, img):
        """Điểm độ nét vùng giữa khung (phương sai Laplacian). Dùng khi vặn ống kính: số càng cao càng nét."""
        h, w = img.shape[:2]
        c = cv2.cvtColor(img[h // 3:2 * h // 3, w // 3:2 * w // 3], cv2.COLOR_BGR2GRAY)
        c = cv2.GaussianBlur(c, (3, 3), 0)            # bớt hạt nhiễu để điểm không bị ảo
        v = float(cv2.Laplacian(c, cv2.CV_64F).var())
        self.focus = v if self.focus is None else 0.8 * self.focus + 0.2 * v
        self.focus_peak = max(self.focus_peak, self.focus)

    def reset_focus_peak(self):
        self.focus_peak = 0.0

    def _loop(self):
        while self._running:
            self._run_cmds()
            if self.picam is None:
                vw, vh = self.view_size
                img = np.full((vh, vw, 3), 40, np.uint8)
                cv2.putText(img, "NO CAMERA", (vw // 2 - 120, vh // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 2)
                time.sleep(0.5)
            else:
                img = self._grab_view()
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
        while True:
            with self.cond:
                self.cond.wait(timeout=2)
                frame = self.frame
            if frame:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"

    # ---------- chạy lệnh trên luồng camera ----------
    def _run_cmds(self):
        while not self.cmds.empty():
            fn, box, done = self.cmds.get_nowait()
            try:
                box.append(fn())
            except Exception as e:
                box.append((False, str(e)))
            done.set()

    def _call(self, fn):
        box, done = [], threading.Event()
        self.cmds.put((fn, box, done))
        if not done.wait(timeout=5):
            return False, "Camera không phản hồi"
        return box[0]

    # ---------- quay video / chụp ảnh ----------
    def state(self):
        rec = self.encoder is not None
        return {"ok": self.picam is not None, "recording": rec, "file": self.rec_file,
                "elapsed": int(time.time() - self.rec_start) if rec else 0,
                "frame": {**self.cfg, "info": "%dx%d, %d fps" % (*self._mode()[0], self._mode()[2])},
                "focus": round((self.focus or 0) * 10), "focus_peak": round(self.focus_peak * 10)}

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
        time.sleep(0.2)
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
        self.on = False
        self.loading = False
        self.waiting = False
        self.error = None
        self.seq = 0
        self.jpg = None
        self.summary = None
        self.last_result = None       # kết quả predict đầy đủ (toạ độ hộp theo ảnh gốc) cho PillRecorder
        self.predictor = None
        self.lock = threading.Lock()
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
            import camera as gate_module      # camera.py của gói hf-pill
            self.gate_module = gate_module
            self.MotionGate = gate_module.MotionGate
            cfg = infer.load_runtime_config(os.path.join(PILL_DIR, "runtime-config.json"))
            cfg["threads"] = PILL_THREADS
            self.infer = infer
            self.predictor = infer.Predictor(os.path.join(PILL_DIR, "bundle"), keep_loaded=True, **cfg)
            print("[Pill] Đã nạp model")
        finally:
            self.loading = False

    def _loop(self):
        try:
            self._load()
        except Exception as e:
            self.error = f"Không nạp được model: {e}"
            self.on = False
            print(f"[Pill] {self.error}")
            return
        gate = self.MotionGate() if PILL_USE_GATE else None
        last_bgr = None
        while self.on:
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
                trigger = gate.update(bgr, time.monotonic())
                self.waiting = trigger is None
                if trigger is None:             # cảnh đang động hoặc không đổi -> bỏ qua
                    continue
            try:
                self.run_predict(bgr, trigger)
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
        res = self.predictor.predict(img, count_only=count_only)
        ok, jpg = cv2.imencode(".jpg", self.infer.annotate(img, res), [cv2.IMWRITE_JPEG_QUALITY, 80])
        defects = sum(1 for o in res["objects"] if o.get("defect", {}).get("status") == "DEFECTIVE")
        self.summary = {"count": res["count"], "classes": res.get("class_counts") or {},
                        "defective": defects, "status": res["scene_status"],
                        "ms": round(res["timing_ms"]["total_ms"]), "trigger": trigger,
                        "count_only": count_only}
        if ok:
            self.jpg = jpg.tobytes()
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

    def close(self):
        self.on = False
        if self.predictor is not None:
            self.predictor.close()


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
        band[:] = (band * 0.4).astype(band.dtype)        # nền tối mờ cho dễ đọc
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
                secs = int(time.time() - self.start_t)
                st = (f"REC {secs // 60:02d}:{secs % 60:02d}  " + st).strip()
                img = draw_pill_overlay(frame, p.last_result if p.on else None, st)
                self.proc.stdin.write(np.ascontiguousarray(img).tobytes())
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


def send_result(tray, res, jpg=None):
    """Gửi kết quả 1 khay. Hiện chỉ lưu file JSON (+ ảnh) vào results/ và in log.

    TODO: nối API server (nhánh main) ở đây. Trả về True nếu gửi thành công.
    """
    os.makedirs(RESULT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    defects = sum(1 for o in res["objects"] if o.get("defect", {}).get("status") == "DEFECTIVE")
    payload = {
        "tray": tray,
        "time": datetime.now().isoformat(timespec="seconds"),
        "count": res["count"],
        "class_counts": res.get("class_counts") or {},
        "defective": defects,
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
    print(f"[Auto] Gửi kết quả khay {tray}: {payload['count']} viên, lỗi {defects} -> {name}.json")
    return True, name


class AutoCycle:
    """Bấm "Bắt đầu" -> chạy hết chu trình 2 khay, không cần bấm gì thêm.

    1. Servo 45°. Động cơ 1 lắc thuận/ngược AUTO_SWING° -> viên nhỏ lọt xuống khay 1.
       Trong lúc lắc chỉ đếm nhanh (YOLO) mỗi khi khay thay đổi rồi yên.
    2. Đã lắc >= Tmin VÀ khay yên >= T -> dừng động cơ 1 -> khay yên AUTO_SETTLE s
       -> predict đủ 3 model -> nếu khay đổi trong lúc predict thì đợi yên rồi predict lại -> gửi khay 1.
    3. Động cơ 2 quay thêm AUTO_TRAY_MOVE° (khay 2). Servo 155° đổ phần còn lại.
       Khay yên >= T2 -> predict đủ (cùng cách kiểm tra) -> gửi khay 2 -> servo về 45°.
    Động cơ 2 giữ nguyên vị trí khi xong. DỪNG TẤT CẢ / "Dừng chu trình" huỷ ngay.
    """

    def __init__(self, robot, camera, pill):
        self.robot, self.camera, self.pill = robot, camera, pill
        self.running = False
        self.abort = threading.Event()
        self.step = "Chưa chạy"
        self.error = None
        self.cfg = {k: d for k, _, _, d, *_ in AUTO_FIELDS}
        try:
            with open(AUTO_SETTINGS_FILE) as f:
                self.set_cfg(json.load(f), save=False)
        except (OSError, ValueError):
            pass
        self.shake_s = 0.0
        self.still_s = 0.0
        self.need_still = 0.0
        self.temp_count = None
        self.results = []
        self._thread = None

    # ---------- điều khiển ----------
    def set_cfg(self, d, save=True):
        """Cập nhật thông số (giới hạn min/max) và lưu ra auto_settings.json."""
        for k, _, _, _, lo, hi, step, _ in AUTO_FIELDS:
            if d.get(k) is None:
                continue
            try:
                v = clamp(float(d[k]), lo, hi)
            except (TypeError, ValueError):
                continue
            self.cfg[k] = int(round(v)) if float(step).is_integer() else v
        if save:
            with open(AUTO_SETTINGS_FILE, "w") as f:
                json.dump(self.cfg, f, indent=2)

    def reset_cfg(self):
        self.cfg = {k: d for k, _, _, d, *_ in AUTO_FIELDS}
        if os.path.exists(AUTO_SETTINGS_FILE):
            os.remove(AUTO_SETTINGS_FILE)

    def start(self, cfg=None):
        if self.running:
            return False, "Chu trình đang chạy"
        if cfg:
            self.set_cfg(cfg)
        self.abort.clear()
        self.error = None
        self.results = []
        self.temp_count = None
        self.running = True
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
        g = cv2.cvtColor(cv2.resize(bgr, self.pill.gate_module.SMALL, interpolation=cv2.INTER_AREA),
                         cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def _frame(self, last=None):
        """Đợi khung camera mới (khác `last`)."""
        while True:
            self._check()
            bgr = self.camera.last_raw
            if bgr is not None and bgr is not last:
                return bgr
            time.sleep(0.02)

    def _servo(self, angle):
        self.robot.set_servo(angle=angle)
        while abs(self.robot.servo.angle - angle) > 0.5:
            self._sleep(0.05)
        self._sleep(0.3)

    def _watch(self, done, count_live=True):
        """Theo dõi khay từng khung cho tới khi done(gate, now) đúng.

        Khay thay đổi -> đồng hồ "yên" đặt lại. Thay đổi rồi yên lại -> đếm nhanh (chỉ YOLO) để hiện số tạm.
        """
        gate = self.pill.MotionGate(refresh_seconds=0)
        bgr = None
        while True:
            bgr = self._frame(bgr)
            now = time.monotonic()
            trig = gate.update(bgr, now)
            self.still_s = now - gate.still_since
            if trig and count_live:
                res = self.pill.run_predict(bgr, f"đếm nhanh ({trig})", count_only=True)
                self.temp_count = res["count"]
                continue                      # đếm mất ~1 s, đọc lại khung mới rồi mới xét điều kiện
            if done(gate, now):
                return bgr

    def _final(self, tray):
        """Predict đủ 3 model. Khay đổi trong lúc predict (vừa lọt viên) -> đợi yên rồi predict lại."""
        c = self.cfg
        bgr = self.camera.last_raw
        for attempt in range(c["max_repredict"] + 1):
            self._check()
            ref = self._gray(bgr)
            self._set_step(f"Khay {tray}: predict đủ 3 model...")
            res = self.pill.run_predict(bgr, f"chốt khay {tray}")
            gate = self.pill.MotionGate()
            now_bgr = self._frame()
            if (gate.changed_fraction(self._gray(now_bgr), ref) <= gate.change_fraction
                    or attempt == c["max_repredict"]):
                return res
            self._set_step(f"Khay {tray}: khay thay đổi trong lúc predict -> đợi yên rồi predict lại")
            self.need_still = c["settle"]
            bgr = self._watch(lambda g, now: self.still_s >= c["settle"], count_live=False)

    def _send(self, tray, res):
        self._set_step(f"Khay {tray}: gửi kết quả ({res['count']} viên)")
        ok, info = send_result(tray, res, self.pill.jpg)
        defects = sum(1 for o in res["objects"] if o.get("defect", {}).get("status") == "DEFECTIVE")
        self.results.append({"tray": tray, "count": res["count"], "defective": defects,
                             "classes": res.get("class_counts") or {}, "sent": ok, "file": info})

    # ---------- chu trình ----------
    def _run(self):
        r = self.robot
        c = self.cfg = dict(self.cfg)      # chốt thông số lúc bấm Bắt đầu
        try:
            if self.pill.on:
                self._set_step("Tắt predict tay...")
                self.pill.stop_and_wait()
            if self.pill.predictor is None:
                self._set_step("Đang nạp model...")
                self.pill._load()
            self._check()

            # ----- Khay 1 -----
            self._set_step(f"Servo về {c['servo_home']}°")
            self._servo(c["servo_home"])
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
            self._set_step(f"Động cơ 2 quay thêm {c['tray_move']}° sang khay 2")
            r.command_stepper("2", move=c["tray_move"])
            while r.stepper["2"].mode != "stop":
                self._sleep(0.1)
            if c["pause"] > 0:
                self._set_step(f"Động cơ 2 đã tới khay 2, nghỉ {c['pause']:g}s")
                self._sleep(c["pause"])
            self._set_step(f"Servo {c['servo_dump']}°: đổ thuốc còn lại xuống khay 2")
            self._servo(c["servo_dump"])
            self._set_step(f"Khay 2: đợi khay yên {c['t2']:g}s")
            self.need_still = c["t2"]
            self._watch(lambda g, now: self.still_s >= c["t2"])
            self._send(2, self._final(2))
            self._set_step(f"Servo về {c['servo_home']}°")
            self._servo(c["servo_home"])
            self._set_step("XONG chu trình")
        except Aborted:
            r.command_stepper("1", mode="stop")
            self._set_step("Đã huỷ chu trình")
        except Exception as e:
            r.command_stepper("1", mode="stop")
            self.error = f"{type(e).__name__}: {e}"
            self._set_step("Lỗi: " + self.error)
        finally:
            self.running = False

    def state(self):
        return {"running": self.running, "step": self.step, "error": self.error,
                "cfg": self.cfg, "tmin": self.cfg["tmin"],
                "shake_s": round(self.shake_s), "still_s": round(self.still_s, 1),
                "need_still": self.need_still, "temp_count": self.temp_count, "results": self.results}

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
        self.mock = all(s.dev is None for s in self.stepper.values())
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
        with self.lock:
            if speed is not None:
                self.servo.speed = clamp(float(speed), 5, 600)
            if angle is not None:
                self.servo.target = clamp(float(angle), 0, 180)
        print(f"[Servo] góc -> {self.servo.target:.0f}°  tốc độ {self.servo.speed:.0f}°/s")

    def stop_all(self):
        self.command_stepper("all", mode="stop")
        with self.lock:
            self.servo.target = self.servo.angle      # dừng servo tại chỗ
        print("[STOP] Dừng tất cả")

    def state(self):
        with self.lock:
            sv = {"target": self.servo.target, "angle": round(self.servo.angle, 1),
                  "speed": self.servo.speed}
        return {
            "mock": self.mock,
            "stepper": {k: s.state() for k, s in self.stepper.items()},
            "servo": sv,
        }

    def close(self):
        self._running = False
        time.sleep(LOOP_DT * 2)
        self.stepper_driver.close()
        self.servo.close()


# ======================= WEB =======================
robot = Robot()
camera = Camera()
pill = PillAnalyzer(camera)
pill_rec = PillRecorder(camera, pill)
auto = AutoCycle(robot, camera, pill)
app = Flask(__name__)

PAGE = """<!doctype html><html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>2 Động cơ bước + Servo + Camera</title>
<style>
 body{font-family:system-ui,sans-serif;background:#111;color:#eee;margin:0;padding:16px}
 h1{font-size:20px;margin:0 0 12px} .mock{color:#ffb300;font-size:14px}
 :root{--ar:1/1}
 .top{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:12px;align-items:start}
 .top+.top{margin-top:12px}
 .frame{background:#1d1d1d;border:1px solid #333;border-radius:10px;padding:10px}
 .ftitle{font-size:14px;font-weight:600;color:#ccc;margin:0 0 6px}
 .frame img,.pillph{display:block;width:100%;aspect-ratio:var(--ar);object-fit:contain;background:#222;border-radius:6px}
 .pillph{display:flex;align-items:center;justify-content:center;color:#777;font-size:14px}
 .pill{background:#1d1d1d;border:1px solid #333;border-radius:10px;padding:12px}
 .pill h2{font-size:16px;margin:0 0 8px}
 .agrp{font-size:12px;color:#8bc34a;text-transform:uppercase;letter-spacing:.5px;margin:8px 0 4px}
 .aform{display:grid;grid-template-columns:auto auto auto auto;gap:6px 12px;align-items:center;justify-content:start}
 .aform label{display:inline;margin:0;color:#ccc;font-size:13px}
 .aform input{width:72px}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:12px;margin-top:12px}
 .card{background:#1d1d1d;border:1px solid #333;border-radius:10px;padding:14px}
 .card h2{font-size:16px;margin:0 0 10px} label{display:block;font-size:13px;color:#aaa;margin-top:8px}
 input[type=range]{width:100%} input[type=number]{width:70px;padding:6px;background:#222;color:#eee;border:1px solid #444;border-radius:6px}
 .val{float:right;color:#fff;font-weight:600}
 .row{display:flex;gap:6px;margin-top:10px;flex-wrap:wrap;align-items:center}
 button{flex:1;padding:9px;border:0;border-radius:6px;background:#333;color:#eee;cursor:pointer;white-space:nowrap}
 button:hover{background:#444} .go{background:#2d6cdf} .go:hover{background:#3b7bf0}
 .act{outline:2px solid #8bc34a}
 .stop{background:#b3261e;width:100%;padding:14px;font-size:18px;margin-top:12px} .stop:hover{background:#d32f2f}
 .now{font-size:13px;color:#8bc34a;margin-top:8px}
 .rec{background:#c62828;color:#fff;font-size:17px;font-weight:700} .rec.on{background:#555}
 .snap{background:#1565c0;color:#fff;font-size:17px}
 .red{color:#ff5252;font-weight:700}
 table{width:100%;border-collapse:collapse;font-size:13px} td{padding:5px;border-bottom:1px solid #333}
 a{color:#64b5f6} .del{color:#ff8a80;cursor:pointer}
</style></head><body>
<h1>2 động cơ bước + servo + camera <span id="mock" class="mock"></span></h1>
<div class="top">
 <div class="frame"><div class="ftitle">Camera trực tiếp</div>
  <img id="live" src="/video" alt="camera" onerror="liveRetry()"></div>
 <div class="frame"><div class="ftitle">Kết quả predict</div>
  <div class="pillph" id="pillph">Chưa có kết quả — bấm BẬT PREDICT hoặc BẮT ĐẦU</div>
  <img id="pillimg" alt="kết quả predict" style="display:none"></div>
</div>
<div class="top">
 <div class="pill"><h2>Chu trình tự động</h2>
  {% for grp in ["Thời gian", "Góc"] %}
  <div class="agrp">{{grp}}</div>
  <div class="aform">
  {% for k, label, unit, d, lo, hi, step, g in afields if g == grp %}
   <label for="a_{{k}}">{{label}}</label>
   <span><input type="number" id="a_{{k}}" value="{{acfg[k]}}" min="{{lo}}" max="{{hi}}" step="{{step}}"
     title="mặc định {{d}}{{unit}}, từ {{lo}} tới {{hi}}"> {{unit}}</span>
  {% endfor %}
  </div>
  {% endfor %}
  <div class="row">
   <button onclick="saveAuto()">💾 Lưu thông số</button>
   <button onclick="resetAuto()">↺ Về mặc định</button>
  </div>
  <button id="autoBtn" class="go" style="width:100%;margin-top:8px;font-size:18px;padding:12px" onclick="toggleAuto()">▶ BẮT ĐẦU</button>
  <div class="now" id="autost"></div>
 </div>
 <div class="pill"><h2>Đếm + kiểm lỗi viên thuốc (chạy tay)</h2>
  <button id="pillBtn" class="snap" style="width:100%;font-size:17px" onclick="post('/pill/toggle',{}).then(show)">▶ BẬT PREDICT</button>
  <button id="pillRec" class="rec" style="width:100%;margin-top:6px" onclick="togglePillRec()">● RECORD PREDICT</button>
  <div class="now" id="pillst"></div>
 </div>
</div>
<div class="row" style="max-width:640px;margin:10px auto 0">
 <button id="recBtn" class="rec" onclick="toggleRec()">● RECORD</button>
 <button class="snap" onclick="snap()">📷 Chụp ảnh</button>
</div>
<div class="now" id="camst" style="text-align:center"></div>
<div class="card" style="max-width:612px;margin:10px auto 0"><h2>Khung camera</h2>
 <div class="row">
  <button id="cm169" onclick="frame({mode:'16:9'})">16:9 (hẹp)</button>
  <button id="cm43" onclick="frame({mode:'4:3'})">4:3 (rộng nhất)</button>
  <button id="cm11" onclick="frame({mode:'1:1'})">1:1 (vuông)</button>
  <button id="chf" onclick="frame({hflip:!cf.hflip})">⇋ Lật ngang</button>
  <button id="cvf" onclick="frame({vflip:!cf.vflip})">⇵ Lật dọc</button>
  <button onclick="frame({hflip:!(cf.hflip&&cf.vflip),vflip:!(cf.hflip&&cf.vflip)})">↻ Xoay 180°</button>
 </div>
 <label>Zoom <span class="val" id="zv">-</span></label>
 <input type="range" min="1" max="{{maxzoom}}" step="0.1" id="zoom" oninput="zoomIn()">
 <label>Dịch ngang ← → <span class="val" id="pxv">-</span></label>
 <input type="range" min="-1" max="1" step="0.05" id="px" oninput="zoomIn()">
 <label>Dịch dọc ↑ ↓ <span class="val" id="pyv">-</span></label>
 <input type="range" min="-1" max="1" step="0.05" id="py" oninput="zoomIn()">
 <div class="row"><button onclick="frame({reset:true}).then(()=>fillFrame(true))">Đặt lại zoom</button></div>
</div>
<div class="card" style="max-width:612px;margin:10px auto 0"><h2>Chất lượng ảnh</h2>
 <div class="row">
  <button id="qhq" onclick="frame({quality:'hq'})">Nét cao (1080p)</button>
  <button id="qfast" onclick="frame({quality:'fast'})">Mượt (30 fps)</button>
 </div>
 <div class="now" id="qinfo"></div>
 <label>Độ nét vùng giữa khung (vặn ống kính sao cho số này CAO nhất) <span class="val" id="fv">-</span></label>
 <div style="background:#333;border-radius:4px;height:12px;overflow:hidden"><div id="fbar" style="height:100%;width:0;background:#8bc34a;transition:width .3s"></div></div>
 <div class="row"><button onclick="post('/camera/focus_reset',{})">Đặt lại mốc cao nhất</button></div>
 {% for k, name in tuning %}
 <label>{{name}} <span class="val" id="{{k}}v">-</span></label>
 <input type="range" min="{{tmin[k]}}" max="{{tmax[k]}}" step="0.1" id="{{k}}" oninput="tune()">
 {% endfor %}
 <div class="row"><button onclick="frame({reset_tuning:true}).then(()=>fillFrame(true))">Đặt lại chỉnh ảnh</button></div>
</div>

<div class="grid">
{% for k in steppers %}
 <div class="card"><h2>{{ 'Cả 2 động cơ bước' if k=='all' else 'Động cơ bước '+k }}</h2>
  <div class="row">
   <button id="m{{k}}ccw" onclick="st('{{k}}',{mode:'ccw'})">⟲ Ngược</button>
   <button id="m{{k}}stop" onclick="st('{{k}}',{mode:'stop'})">■ Dừng</button>
   <button id="m{{k}}cw" onclick="st('{{k}}',{mode:'cw'})">⟳ Thuận</button>
  </div>
  <label>Tốc độ <span class="val" id="rv{{k}}">-</span></label>
  <input type="range" min="1" max="{{maxrpm}}" step="0.5" id="r{{k}}"
         oninput="$('rv{{k}}').textContent=this.value+' vòng/phút';throttle('r{{k}}',()=>st('{{k}}',{rpm:+this.value}))">
  <div class="row">
   <button id="m{{k}}swing" onclick="st('{{k}}',{mode:'swing',swing:+$('sw{{k}}').value})">⇄ Lắc</button>
   biên độ <input type="number" id="sw{{k}}" value="{{swing}}">°
  </div>
  <div class="row">
   <button class="go" onclick="st('{{k}}',{move:+$('g{{k}}').value})">Quay thêm</button>
   <input type="number" id="g{{k}}" value="90" title="số âm = quay ngược">°
   <button onclick="st('{{k}}',{mode:'goto',angle:0})">Về 0</button>
   <button onclick="st('{{k}}',{zero:true})">Đặt 0</button>
  </div>
  <div class="now" id="sn{{k}}"></div>
 </div>
{% endfor %}
 <div class="card"><h2>Servo</h2>
  <label>Góc <span class="val" id="sav">-</span></label>
  <input type="range" min="0" max="180" id="sa" oninput="sv()">
  <label>Tốc độ quay <span class="val" id="ssv">-</span></label>
  <input type="range" min="5" max="600" id="ss" oninput="sv()">
  <div class="row">
   <button onclick="svSet(0)">0°</button><button onclick="svSet(45)">45°</button>
   <button onclick="svSet(90)">90°</button><button onclick="svSet(135)">135°</button>
   <button onclick="svSet(180)">180°</button>
  </div><div class="now" id="svn"></div>
 </div>
 <div class="card"><h2>Video / ảnh đã lưu</h2><table id="files"></table></div>
</div>
<button class="stop" onclick="post('/stop',{}).then(load)">DỪNG TẤT CẢ (phím Space)</button>
<script>
const $=id=>document.getElementById(id);
const post=(u,b)=>fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b)}).then(r=>r.json());
let timers={};
function throttle(key,fn){clearTimeout(timers[key]);timers[key]=setTimeout(fn,80);}
function st(k,b){return post('/stepper/'+k,b).then(show);}
function sv(){const a=$('sa').value,s=$('ss').value;$('sav').textContent=a+'°';$('ssv').textContent=s+'°/s';
 throttle('sv',()=>post('/servo',{angle:+a,speed:+s}));}
function svSet(a){$('sa').value=a;sv();}
let rec=false;
function showCam(c){
 rec=c.recording;$('recBtn').textContent=rec?'■ STOP':'● RECORD';$('recBtn').classList.toggle('on',rec);
 if(rec)$('camst').innerHTML='<span class="red">● ĐANG QUAY '+c.elapsed+'s</span> — '+c.file;
 else if(!c.ok)$('camst').textContent='Không có camera';
 if(c.focus!==undefined){$('fv').textContent=c.focus+' (cao nhất '+c.focus_peak+')';
  $('fbar').style.width=(c.focus_peak?Math.min(100,100*c.focus/c.focus_peak):0)+'%';}}
function toggleRec(){post(rec?'/record/stop':'/record/start',{}).then(r=>{
 $('camst').textContent=r.ok?(rec?'Đã lưu: ':'Đang quay: ')+r.file:r.error;rec=!rec&&r.ok;loadFiles();});}
let cf={};
const TUNE=['sharpness','ev','contrast','saturation'];
function fillFrame(force){
 if(!force&&document.activeElement&&['zoom','px','py',...TUNE].includes(document.activeElement.id))return;
 $('zoom').value=cf.zoom;$('px').value=cf.pan_x;$('py').value=cf.pan_y;
 TUNE.forEach(k=>$(k).value=cf[k]);labels();}
function labels(){$('zv').textContent=(+$('zoom').value).toFixed(1)+'x';
 TUNE.forEach(k=>$(k+'v').textContent=(+$(k).value).toFixed(1));
 $('pxv').textContent=(+$('px').value).toFixed(2);$('pyv').textContent=(+$('py').value).toFixed(2);}
function showFrame(f){if(!f)return;const first=!cf.mode;cf=f;
 if(f.mode)document.documentElement.style.setProperty('--ar',f.mode.replace(':','/'));
 $('cm169').classList.toggle('act',f.mode==='16:9');$('cm43').classList.toggle('act',f.mode==='4:3');
 $('cm11').classList.toggle('act',f.mode==='1:1');
 $('qhq').classList.toggle('act',f.quality==='hq');$('qfast').classList.toggle('act',f.quality==='fast');
 if(f.info)$('qinfo').textContent='Video: '+f.info;
 $('chf').classList.toggle('act',f.hflip);$('cvf').classList.toggle('act',f.vflip);if(first)fillFrame(true);}
function frame(b){return post('/camera/frame',b).then(r=>{if(!r.ok)$('camst').textContent=r.error;
 showFrame(r.camera.frame);return r;});}
function tune(){labels();const b={};TUNE.forEach(k=>b[k]=+$(k).value);throttle('tune',()=>post('/camera/frame',b));}
function zoomIn(){labels();throttle('zoom',()=>post('/camera/frame',{zoom:+$('zoom').value,pan_x:+$('px').value,pan_y:+$('py').value}));}
function snap(){post('/snapshot',{}).then(r=>{$('camst').textContent=r.ok?'Đã chụp: '+r.file:r.error;loadFiles();});}
function delFile(n){if(confirm('Xoá '+n+'?'))fetch('/files/'+encodeURIComponent(n),{method:'DELETE'}).then(loadFiles);}
function loadFiles(){fetch('/files').then(r=>r.json()).then(r=>{
 $('files').innerHTML=r.files.map(f=>`<tr><td><a href="/files/${f.name}" target="_blank">${f.name}</a></td>
  <td>${f.size}</td><td><a href="/files/${f.name}" download>Tải</a></td>
  <td><span class="del" onclick="delFile('${f.name}')">Xoá</span></td></tr>`).join('')||'<tr><td>(chưa có file)</td></tr>';});}
let wasRec=false,pillSeq=-1,pillRecOn=false,autoOn=false;
function liveRetry(){setTimeout(()=>{$('live').src='/video?'+Date.now();},1500);}
const AKEYS={{ afields|map(attribute=0)|list|tojson }};
function autoCfg(){const c={};AKEYS.forEach(k=>c[k]=+$('a_'+k).value);return c;}
function fillAuto(c){if(c)AKEYS.forEach(k=>{if(c[k]!==undefined)$('a_'+k).value=c[k];});}
function toggleAuto(){if(autoOn){post('/auto/stop',{}).then(show);return;}
 post('/auto/start',autoCfg()).then(r=>{if(!r.ok)alert(r.error);fillAuto(r.state.auto.cfg);show(r.state);});}
function saveAuto(){post('/auto/config',autoCfg()).then(r=>{if(!r.ok)alert(r.error);else{fillAuto(r.state.auto.cfg);alert('Đã lưu');}});}
function resetAuto(){if(confirm('Đưa thông số về mặc định trong code?'))post('/auto/config',{reset:true}).then(r=>{if(!r.ok)alert(r.error);else fillAuto(r.state.auto.cfg);});}
function showAuto(a){
 autoOn=a.running;$('autoBtn').textContent=autoOn?'■ DỪNG CHU TRÌNH':'▶ BẮT ĐẦU';
 $('autoBtn').style.background=autoOn?'#c62828':'';
 let t='<b>'+a.step+'</b>';
 if(autoOn){t+='<br>Đã lắc: '+a.shake_s+'s / tối thiểu '+a.tmin+'s — Khay yên: '+a.still_s+'s / cần '+a.need_still+'s';
  if(a.temp_count!==null)t+='<br>Đếm tạm: <b>'+a.temp_count+'</b> viên';}
 if(a.error)t+='<br><span class="red">'+a.error+'</span>';
 for(const r of a.results)t+='<br>✔ Khay '+r.tray+': '+r.count+' viên, lỗi '+r.defective+(r.sent?' — đã gửi':' — GỬI LỖI');
 $('autost').innerHTML=t;}
function togglePillRec(){post(pillRecOn?'/pill/record/stop':'/pill/record/start',{}).then(r=>{
 if(!r.ok)alert(r.error);loadFiles();});}
function showPill(p){
 const rc=p.rec||{};if(pillRecOn&&!rc.recording)loadFiles();pillRecOn=!!rc.recording;
 $('pillRec').textContent=pillRecOn?'■ DỪNG QUAY ('+rc.elapsed+'s)':'● RECORD PREDICT';
 $('pillRec').classList.toggle('on',pillRecOn);
 $('pillBtn').textContent=p.on?'■ TẮT PREDICT':'▶ BẬT PREDICT';$('pillBtn').style.background=p.on?'#c62828':'';
 let t='';
 if(p.error)t='<span class="red">'+p.error+'</span>';
 else if(p.loading)t='Đang nạp model...';
 else if(p.result){const r=p.result;
  t='Tổng: <b>'+r.count+'</b> viên — lỗi: <b>'+r.defective+'</b> — '+r.ms+' ms<br>'+
    Object.entries(r.classes).map(([k,v])=>k+': '+v).join(' | ')+
    (p.waiting?'<br>⏸ Chờ cảnh thay đổi (lần predict: '+r.trigger+')':'');}
 else if(p.on)t='Đang chờ kết quả đầu tiên...';
 if(rc.error)t+='<br><span class="red">'+rc.error+'</span>';
 $('pillst').innerHTML=t;
 if(p.seq!==pillSeq&&p.seq>0){pillSeq=p.seq;$('pillimg').src='/pill/image?'+p.seq;$('pillimg').style.display='block';$('pillph').style.display='none';}}
function show(s){
 if(s.pill)showPill(s.pill);
 if(s.auto)showAuto(s.auto);
 const modes=['ccw','stop','cw','swing'];
 for(const k in s.stepper){const v=s.stepper[k];
  $('sn'+k).textContent='Góc: '+v.angle+'° — '+v.text+' — '+v.rpm+' vòng/phút';
  modes.forEach(m=>$('m'+k+m).classList.toggle('act',v.mode===m));}
 $('svn').textContent='Thực tế: '+s.servo.angle+'°';
 if(s.camera){showCam(s.camera);showFrame(s.camera.frame);if(wasRec&&!s.camera.recording)loadFiles();wasRec=s.camera.recording;}}
function load(){fetch('/state').then(r=>r.json()).then(s=>{
 $('mock').textContent=s.mock?'(MÔ PHỎNG - không có GPIO)':'';
 for(const k of ['1','2','all']){const v=s.stepper[k]||s.stepper['1'];
  $('r'+k).value=v.rpm;$('rv'+k).textContent=v.rpm+' vòng/phút';}
 $('sa').value=s.servo.target;$('ss').value=s.servo.speed;
 $('sav').textContent=s.servo.target+'°';$('ssv').textContent=s.servo.speed+'°/s';
 show(s);});}
setInterval(()=>post('/ping',{}).then(show),400);
document.addEventListener('keydown',e=>{if(e.code==='Space'&&e.target.tagName!=='INPUT'){e.preventDefault();post('/stop',{}).then(load);}});
load();loadFiles();
</script></body></html>"""


def full_state():
    s = robot.state()
    st = s["stepper"]
    # Thẻ "Cả 2": chỉ sáng nút chế độ khi cả 2 động cơ cùng chế độ
    same = st["1"]["mode"] == st["2"]["mode"]
    st["all"] = {"mode": st["1"]["mode"] if same else "", "text": "cùng lúc 2 động cơ",
                 "angle": f'{st["1"]["angle"]} / {st["2"]["angle"]}', "rpm": st["1"]["rpm"]}
    s["camera"] = camera.state()
    s["pill"] = pill.state()
    s["pill"]["rec"] = pill_rec.state()
    s["auto"] = auto.state()
    return s


def _safe(name):
    if "/" in name or "\\" in name or name.startswith("."):
        abort(400)
    return name


@app.route("/")
def index():
    return render_template_string(PAGE, steppers=list(STEPPER_PINS) + ["all"],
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


@app.route("/servo", methods=["POST"])
def servo():
    d = request.get_json(silent=True) or {}
    robot.set_servo(d.get("angle"), d.get("speed"))
    return jsonify(full_state())


@app.route("/pill/toggle", methods=["POST"])
def pill_toggle():
    if auto.running:
        pill.error = "Chu trình tự động đang chạy - không bật predict tay được"
    else:
        pill.set_on(not pill.on)
    return jsonify(full_state())


@app.route("/auto/start", methods=["POST"])
def auto_start():
    d = request.get_json(silent=True) or {}
    ok, msg = auto.start(d)
    return jsonify(ok=ok, error=None if ok else msg, state=full_state())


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
