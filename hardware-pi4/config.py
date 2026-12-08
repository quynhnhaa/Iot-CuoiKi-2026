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


# ======================= KIỂM TRA GIÁ TRỊ (API cấu hình cho web quản lý) =======================
# Web quản lý (web/) cho admin sửa hardware.json và process.json từ xa qua GET / PUT /api/config.
# Mô tả từng ô nhập nằm ở đây, cạnh giá trị mặc định: web chỉ vẽ lại form theo mô tả này, nên
# giới hạn chỉ có MỘT bản. Khác với form trên Pi (tự kéo giá trị về trong giới hạn), API TỪ CHỐI
# giá trị sai: người ở xa không nhìn thấy máy, sửa âm thầm thành số khác là nguy hiểm.

GPIO_MIN, GPIO_MAX = 2, 27          # chân BCM dùng được trên header 40 chân (0, 1 dành cho EEPROM HAT)


def field(key, label, kind, lo=None, hi=None, step=None, unit="", group="", nullable=False, hint="",
          options=None, motors=None):
    """kind: "int" | "float" | "bool" | "pins" (4 chân GPIO cho mỗi động cơ bước)
    | "choice" (chọn một trong options: [{"value": ..., "label": ...}]).

    motors (chỉ cho "pins"): các động cơ cần nhập chân, mặc định ("1", "2").
    """
    spec = {"key": key, "label": label, "kind": kind, "min": lo, "max": hi, "step": step,
            "unit": unit, "group": group, "nullable": nullable, "hint": hint, "options": options}
    if kind == "pins":
        spec["motors"] = list(motors or ("1", "2"))
    return spec


HARDWARE_FIELDS = [
    field("stepper_pins", "Chân GPIO động cơ bước", "pins", GPIO_MIN, GPIO_MAX, group="Động cơ bước",
          hint="Số BCM nối IN1–IN4 của từng ULN2003. Không chân nào được trùng nhau hoặc trùng chân servo."),
    field("steps_per_rev", "Số bước mỗi vòng", "int", 1, 100000, 1, "bước", "Động cơ bước",
          hint="28BYJ-48 chạy half-step là 4096."),
    field("min_step_delay", "Nghỉ ngắn nhất giữa 2 bước", "float", 0.0002, 0.05, 0.0001, "s", "Động cơ bước",
          hint="Nhỏ hơn thì động cơ dễ trượt bước."),
    field("default_rpm", "Tốc độ khi khởi động", "float", 1, 30, 0.5, "vòng/phút", "Động cơ bước"),
    field("max_rpm", "Tốc độ tối đa", "float", 1, 30, 0.5, "vòng/phút", "Động cơ bước",
          hint="Động cơ rung mà không quay thì giảm."),
    field("default_swing", "Biên độ lắc khi chạy tay", "float", 5, 3600, 1, "°", "Động cơ bước"),
    field("stepper_hold", "Giữ điện cuộn dây khi dừng", "bool", group="Động cơ bước",
          hint="Giữ lực nhưng động cơ nóng."),
    field("servo_pin", "Chân GPIO servo", "int", GPIO_MIN, GPIO_MAX, 1, "", "Servo",
          hint="GPIO18 dùng được PWM phần cứng (servo không rung)."),
    field("servo_min_pulse", "Xung ứng với 0°", "float", 0.0003, 0.0015, 0.00005, "s", "Servo"),
    field("servo_max_pulse", "Xung ứng với 180°", "float", 0.0015, 0.003, 0.00005, "s", "Servo",
          hint="Servo kêu rè ở biên thì thu hẹp hai xung lại."),
    field("servo_start_angle", "Góc khi khởi động", "float", 0, 180, 1, "°", "Servo"),
    field("servo_speed", "Tốc độ servo", "float", 1, 720, 1, "°/s", "Servo"),
    field("servo_release_after", "Ngắt xung sau khi đứng yên", "float", 0, 60, 0.1, "s", "Servo", nullable=True,
          hint="Chống rung. Để trống = luôn giữ lực."),
    field("loop_dt", "Chu kỳ cập nhật servo", "float", 0.005, 0.2, 0.005, "s", "Hệ thống"),
    field("watchdog_timeout", "Mất kết nối web bao lâu thì dừng động cơ", "float", 1, 3600, 1, "s", "Hệ thống",
          nullable=True, hint="Để trống = chạy tiếp."),
    field("port", "Cổng web của Pi", "int", 1024, 65535, 1, "", "Hệ thống",
          hint="Đổi cổng thì phải sửa WEB_MACHINE_URL trên máy chạy web."),
]


def _number(spec, raw):
    """Trả về (giá trị, None) hoặc (None, lý do)."""
    # bool là lớp con của int trong Python: true/false không phải một con số ở đây.
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None, "phải là một con số"
    if raw != raw or raw in (float("inf"), float("-inf")):
        return None, "phải là một con số"
    if spec["kind"] == "int":
        if float(raw) != int(raw):
            return None, "phải là số nguyên"
        raw = int(raw)
    lo, hi = spec["min"], spec["max"]
    if (lo is not None and raw < lo) or (hi is not None and raw > hi):
        return None, f"phải từ {lo} đến {hi}"
    return raw, None


def _pins(spec, raw):
    motors = spec.get("motors") or ["1", "2"]
    if not isinstance(raw, dict) or set(raw) != set(motors):
        return None, "cần đủ 4 chân cho " + " và ".join(f'động cơ "{m}"' for m in motors)
    out = {}
    for motor in motors:
        pins = raw[motor]
        if not isinstance(pins, (list, tuple)) or len(pins) != 4:
            return None, f"động cơ {motor} cần đúng 4 chân (IN1–IN4)"
        clean = []
        for pin in pins:
            value, error = _number({"kind": "int", "min": spec["min"], "max": spec["max"]}, pin)
            if error:
                return None, f"động cơ {motor}: mỗi chân {error}"
            clean.append(value)
        out[motor] = clean
    used = [pin for motor in motors for pin in out[motor]]
    if len(set(used)) != len(used):
        return None, f"{len(used)} chân phải khác nhau"
    return out, None


def validate(fields, values):
    """Kiểm tra `values` (chỉ các khoá được gửi) theo mô tả `fields`.

    Trả về (giá trị sạch, lỗi theo khoá). Có lỗi thì không được ghi gì.
    """
    specs = {spec["key"]: spec for spec in fields}
    clean, errors = {}, {}
    if not isinstance(values, dict):
        return {}, {"_": "values phải là một object JSON"}
    for key, raw in values.items():
        spec = specs.get(key)
        if spec is None:
            errors[key] = "không có khoá cấu hình này"
            continue
        if raw is None:
            if spec["nullable"]:
                clean[key] = None
            else:
                errors[key] = "không được để trống"
            continue
        if spec["kind"] == "bool":
            if isinstance(raw, bool):
                clean[key] = raw
            else:
                errors[key] = "phải là bật hoặc tắt"
            continue
        if spec["kind"] == "choice":
            allowed = [opt["value"] for opt in spec["options"] or []]
            if raw in allowed:
                clean[key] = raw
            else:
                errors[key] = "phải chọn một trong: " + ", ".join(str(v) for v in allowed)
            continue
        value, error = (_pins if spec["kind"] == "pins" else _number)(spec, raw)
        if error:
            errors[key] = error
        else:
            clean[key] = value
    return clean, errors


def validate_hardware(current, values):
    """Kiểm tra từng khoá rồi kiểm tra các ràng buộc giữa các khoá trên cấu hình SAU KHI gộp."""
    clean, errors = validate(HARDWARE_FIELDS, values)
    if errors:
        return clean, errors
    merged = {**current, **clean}
    if merged["default_rpm"] > merged["max_rpm"]:
        errors["default_rpm"] = "không được lớn hơn tốc độ tối đa"
    if merged["servo_min_pulse"] >= merged["servo_max_pulse"]:
        errors["servo_min_pulse"] = "phải nhỏ hơn xung ứng với 180°"
    stepper = [pin for pins in merged["stepper_pins"].values() for pin in pins]
    if merged["servo_pin"] in stepper:
        errors["servo_pin"] = "trùng với một chân của động cơ bước"
    return clean, errors


# ---------- bản servo 2 (stepper1_servo2_cam.py): động cơ bước 1 + servo 1 + servo 2 ----------
# Bản này không có động cơ bước 2 (bỏ "stepper_pins"), động cơ 1 lấy chân ở "servo2_stepper1_pins"
# (danh sách 4 chân trong file). Trên web khoá này hiện như ô "pins" của một động cơ: {"1": [4 chân]}.
SERVO2_HARDWARE_FIELDS = [
    field("servo2_stepper1_pins", "Chân GPIO động cơ bước 1", "pins", GPIO_MIN, GPIO_MAX, group="Động cơ bước",
          motors=("1",),
          hint="Số BCM nối IN1–IN4 của ULN2003. IN4 dùng GPIO16 để nhường GPIO19 cho servo 2. "
               "Không trùng chân servo."),
    *[spec for spec in HARDWARE_FIELDS if spec["key"] not in ("stepper_pins", "servo_pin", "port",
                                                               "loop_dt", "watchdog_timeout")],
    field("servo_pin", "Chân GPIO servo 1 (đổ thuốc)", "int", GPIO_MIN, GPIO_MAX, 1, "", "Servo",
          hint="GPIO18 = PWM phần cứng kênh 0 (servo không rung). Chân khác ngoài 18 / 19 thì PWM phần mềm (có thể rung)."),
    field("servo2_pin", "Chân GPIO servo 2 (đổi khay)", "int", GPIO_MIN, GPIO_MAX, 1, "", "Servo 2",
          hint="GPIO19 = PWM phần cứng kênh 1 (cần dtoverlay=pwm-2chan). Xung và thời gian nhả dùng chung với servo 1."),
    field("servo2_min_angle", "Góc khay 1 (góc nhỏ nhất)", "float", 0, 180, 1, "°", "Servo 2",
          hint="Không để 0°: sát chốt chặn servo gồng, rung và lệch góc."),
    field("servo2_max_angle", "Góc lớn nhất", "float", 0, 180, 1, "°", "Servo 2"),
    field("servo2_tray2_angle", "Góc khay 2", "float", 0, 180, 1, "°", "Servo 2",
          hint="Phải nằm trong khoảng góc nhỏ nhất – lớn nhất."),
    field("servo2_speed", "Tốc độ servo 2", "float", 1, 720, 1, "°/s", "Servo 2"),
    *[spec for spec in HARDWARE_FIELDS if spec["key"] in ("loop_dt", "watchdog_timeout", "port")],
]


def servo2_hardware_form(hw):
    """hardware.json -> giá trị cho web: chân động cơ 1 thành {"1": [4 chân]} (ô "pins")."""
    return {spec["key"]: ({"1": list(hw["servo2_stepper1_pins"])} if spec["key"] == "servo2_stepper1_pins"
                          else hw[spec["key"]])
            for spec in SERVO2_HARDWARE_FIELDS}


def validate_hardware_servo2(current, values):
    """Như validate_hardware nhưng cho bản servo 2. current: nội dung hardware.json.

    Trả về (giá trị sạch ĐÚNG DẠNG FILE — chân động cơ 1 là danh sách 4 chân, lỗi theo khoá).
    """
    clean, errors = validate(SERVO2_HARDWARE_FIELDS, values)
    if errors:
        return clean, errors
    if "servo2_stepper1_pins" in clean:
        clean["servo2_stepper1_pins"] = clean["servo2_stepper1_pins"]["1"]
    merged = {**current, **clean}
    if merged["default_rpm"] > merged["max_rpm"]:
        errors["default_rpm"] = "không được lớn hơn tốc độ tối đa"
    if merged["servo_min_pulse"] >= merged["servo_max_pulse"]:
        errors["servo_min_pulse"] = "phải nhỏ hơn xung ứng với 180°"
    stepper = list(merged["servo2_stepper1_pins"])
    if merged["servo_pin"] in stepper:
        errors["servo_pin"] = "trùng với một chân của động cơ bước"
    if merged["servo2_pin"] in stepper:
        errors["servo2_pin"] = "trùng với một chân của động cơ bước"
    elif merged["servo2_pin"] == merged["servo_pin"]:
        errors["servo2_pin"] = "trùng với chân servo 1"
    # stepper1_servo2_cam.py: servo 1 luôn mở kênh PWM 0, servo 2 kênh PWM 1 khi chân là 18 / 19.
    # GPIO18 = kênh 0, GPIO19 = kênh 1 -> đổi chéo thì servo xuất xung ra nhầm chân.
    if merged["servo_pin"] == 19 and "servo_pin" not in errors:
        errors["servo_pin"] = "GPIO19 là kênh PWM 1, dành cho servo 2 (servo 1 dùng GPIO18 hoặc chân khác)"
    if merged["servo2_pin"] == 18 and "servo2_pin" not in errors:
        errors["servo2_pin"] = "GPIO18 là kênh PWM 0, dành cho servo 1 (servo 2 dùng GPIO19 hoặc chân khác)"
    if merged["servo2_min_angle"] >= merged["servo2_max_angle"]:
        errors["servo2_min_angle"] = "phải nhỏ hơn góc lớn nhất"
    elif not merged["servo2_min_angle"] <= merged["servo2_tray2_angle"] <= merged["servo2_max_angle"]:
        errors["servo2_tray2_angle"] = (f"phải từ {merged['servo2_min_angle']:g} "
                                        f"đến {merged['servo2_max_angle']:g}")
    return clean, errors


def error_text(fields, errors):
    """Gộp lỗi thành một câu cho người đọc: "Nhãn: lý do; Nhãn: lý do"."""
    labels = {spec["key"]: spec["label"] for spec in fields}
    return "; ".join(f"{labels.get(key, key)}: {reason}" for key, reason in errors.items())
