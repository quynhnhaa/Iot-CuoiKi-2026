"""Đọc / ghi 3 file cấu hình trong thư mục config/.

    config/hardware.json  chân GPIO, động cơ bước, servo, web server   (chỉ sửa tay)
    config/camera.json    khung hình, chỉnh ảnh, stream, quay video     (web ghi lại khi chỉnh camera)
    config/process.json   chu trình tự động + model predict             (web ghi lại khi bấm "Lưu thông số")

Ý nghĩa từng khoá: xem config/README.md.
Sửa tay file JSON thì phải chạy lại chương trình mới có hiệu lực.
Thiếu file hoặc thiếu khoá -> dùng giá trị MẶC ĐỊNH bên dưới và ghi bổ sung vào file.
File hỏng (sai cú pháp JSON) -> đổi tên thành *.json.bad và tạo file mới từ mặc định.
"""
import json
import os
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_DIR = os.path.join(HERE, "config")

# ---------- giá trị mặc định (dùng khi thiếu file / thiếu khoá, và cho nút "Về mặc định") ----------
DEFAULTS = {
    "hardware": {
        "stepper_pins": {"1": [5, 6, 13, 19], "2": [16, 20, 21, 26]},
        "steps_per_rev": 4096,
        "min_step_delay": 0.0008,
        "default_rpm": 12,
        "max_rpm": 15,
        "default_swing": 180,
        "stepper_hold": False,
        "servo_pin": 18,
        "servo_min_pulse": 0.0005,
        "servo_max_pulse": 0.0025,
        "servo_start_angle": 45,
        "servo_speed": 120,
        "servo_release_after": 1.0,
        "loop_dt": 0.02,
        "watchdog_timeout": None,
        "port": 5000,
        # chỉ dùng cho stepper1_servo2_cam.py (động cơ 2 thay bằng servo 2)
        "servo2_stepper1_pins": [5, 6, 13, 16],   # IN4 sang GPIO16 để nhường GPIO19 cho servo 2
        "servo2_pin": 19,
        "servo2_min_angle": 8,
        "servo2_max_angle": 180,
        "servo2_tray2_angle": 180,
        "servo2_speed": 230,
    },
    "camera": {
        # chỉnh trên web
        "mode": "16:9",
        "quality": "hq",
        "hflip": False,
        "vflip": False,
        "zoom": 1.0,
        "pan_x": 0.0,
        "pan_y": 0.0,
        "sharpness": 1.3,
        "ev": -1.5,
        "contrast": 1.1,
        "saturation": 1.1,
        "awb_auto": True,          # True = camera tự cân bằng trắng. False = dùng red_gain / blue_gain cố định
        "red_gain": 1.6,
        "blue_gain": 1.6,
        "wb_track": True,          # sau khi khoá bằng giấy trắng: tự bù khi ánh sáng đổi màu (so với ảnh mốc)
        # chỉ sửa tay
        "view_width": 1080,
        "jpeg_quality": 85,
        "max_zoom": 4.0,
        "focus_every": 5,
        "record_bitrate": {"hq": 12000000, "fast": 6000000},
        "predict_record_bitrate": "10M",
    },
    "process": {
        # chỉnh trên web (mục "Chu trình tự động")
        "tmin": 60,
        "t": 20,
        "t2": 5,
        "settle": 3,
        "pause": 1,
        "max_repredict": 3,
        "swing": 480,
        "tray_move": 185,
        "servo_home": 45,
        "servo_dump": 155,
        # chỉ sửa tay
        "pill_use_gate": True,
        "pill_threads": 2,
    },
}

# File cũ (trước khi tách config/): lần chạy đầu sẽ chép giá trị sang file mới
_OLD_FILES = {"camera": "cam_settings.json", "process": "auto_settings.json"}

_lock = threading.Lock()


ENV_FILE = os.path.join(HERE, ".env")


def load_env(env_file=ENV_FILE):
    """Đọc .env (dạng KHOA=gia_tri, dòng bắt đầu bằng # là chú thích) vào os.environ.

    .env chứa khoá bí mật nên KHÔNG commit (đã có trong .gitignore). Mẫu: .env.example.
    Biến đã có sẵn trong môi trường (vd export trước khi chạy) được ưu tiên, không bị .env ghi đè.
    """
    try:
        with open(env_file, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except FileNotFoundError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def path(name):
    return os.path.join(CONFIG_DIR, name + ".json")


def _merge(defaults, data):
    """Lấy khoá có trong mặc định; giá trị trong file đè lên. Bỏ khoá lạ."""
    out = {}
    for k, d in defaults.items():
        v = data.get(k, d)
        if isinstance(d, dict) and isinstance(v, dict):
            v = {**d, **v}
        out[k] = v
    return out


def load(name):
    """Đọc config/<name>.json, bổ sung khoá thiếu từ mặc định, ghi lại nếu có thay đổi."""
    defaults = DEFAULTS[name]
    p = path(name)
    data = None
    try:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("không phải object JSON")
    except FileNotFoundError:
        old = os.path.join(HERE, _OLD_FILES.get(name, ""))
        if name in _OLD_FILES and os.path.isfile(old):
            try:
                with open(old, encoding="utf-8") as f:
                    data = json.load(f)
                print(f"[Config] Chép cấu hình cũ {_OLD_FILES[name]} -> config/{name}.json")
            except (OSError, ValueError):
                data = None
    except (OSError, ValueError) as e:
        bad = p + ".bad"
        os.replace(p, bad)
        print(f"[Config] config/{name}.json lỗi ({e}) -> đổi tên thành {os.path.basename(bad)}, dùng mặc định")
    cfg = _merge(defaults, data or {})
    if cfg != data:
        save(name, cfg)
    return cfg


def save(name, cfg):
    """Ghi an toàn (ghi file tạm rồi đổi tên): mất điện giữa chừng không làm hỏng file."""
    os.makedirs(CONFIG_DIR, exist_ok=True)
    p = path(name)
    tmp = p + ".tmp"
    with _lock:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp, p)


def update(name, cfg, values):
    """Cập nhật một số khoá của cfg (dict đang dùng) rồi ghi cả file."""
    cfg.update(values)
    save(name, cfg)
