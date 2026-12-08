"""Kiểm tra giá trị cấu hình gửi từ web quản lý. Chạy trên máy nào cũng được, không cần Pi:

    cd hardware-pi4 && python -m pytest tests
"""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402

HW = config.DEFAULTS["hardware"]


def check(values):
    return config.validate_hardware(copy.deepcopy(HW), values)


def test_every_default_is_described_and_valid():
    # Mỗi khoá mặc định phải có ô nhập trên web ở ít nhất một bản chương trình.
    described = {spec["key"] for spec in config.HARDWARE_FIELDS}
    servo2 = {spec["key"] for spec in config.SERVO2_HARDWARE_FIELDS}
    assert described | servo2 == set(HW)
    stepper2 = {key: value for key, value in copy.deepcopy(HW).items() if key in described}
    clean, errors = check(stepper2)
    assert errors == {}
    assert clean == stepper2


# ---------- bản servo 2 (stepper1_servo2_cam.py) ----------

def check_servo2(values):
    return config.validate_hardware_servo2(copy.deepcopy(HW), values)


def test_servo2_defaults_round_trip_through_web_form():
    form = config.servo2_hardware_form(HW)
    assert form["servo2_stepper1_pins"] == {"1": HW["servo2_stepper1_pins"]}
    assert "stepper_pins" not in form           # bản này không có động cơ bước 2
    clean, errors = check_servo2(form)
    assert errors == {}
    # Lưu lại đúng dạng file: chân động cơ 1 là danh sách 4 chân.
    assert clean == {key: HW[key] for key in form}


def test_servo2_pins_need_exactly_motor_1():
    _, errors = check_servo2({"servo2_stepper1_pins": {"1": [5, 6, 13, 16], "2": [20, 21, 22, 23]}})
    assert "servo2_stepper1_pins" in errors
    _, errors = check_servo2({"servo2_stepper1_pins": {"1": [5, 6, 13, 13]}})
    assert "khác nhau" in errors["servo2_stepper1_pins"]


def test_servo2_pin_conflicts_are_rejected():
    _, errors = check_servo2({"servo2_pin": 13})
    assert errors == {"servo2_pin": "trùng với một chân của động cơ bước"}
    _, errors = check_servo2({"servo2_pin": 18})
    assert errors == {"servo2_pin": "trùng với chân servo 1"}
    _, errors = check_servo2({"servo_pin": 16})
    assert errors == {"servo_pin": "trùng với một chân của động cơ bước"}


def test_servo2_hardware_pwm_channels_cannot_be_swapped():
    # Đổi chéo 2 chân PWM phần cứng (19 và 18 không trùng chân động cơ 1 mặc định).
    _, errors = check_servo2({"servo_pin": 19, "servo2_pin": 18})
    assert set(errors) == {"servo_pin", "servo2_pin"}
    _, errors = check_servo2({"servo_pin": 17})        # PWM phần mềm: được
    assert errors == {}


def test_servo2_angles_must_be_ordered():
    _, errors = check_servo2({"servo2_min_angle": 180, "servo2_max_angle": 90})
    assert set(errors) == {"servo2_min_angle"}
    _, errors = check_servo2({"servo2_tray2_angle": 5})
    assert errors == {"servo2_tray2_angle": "phải từ 8 đến 180"}


def test_servo2_rejects_stepper2_key():
    _, errors = check_servo2({"stepper_pins": HW["stepper_pins"]})
    assert set(errors) == {"stepper_pins"}


def test_out_of_range_is_rejected_not_clamped():
    clean, errors = check({"servo_pin": 99, "max_rpm": 0})
    assert set(errors) == {"servo_pin", "max_rpm"}
    assert "2 đến 27" in errors["servo_pin"]


def test_wrong_types_are_rejected():
    _, errors = check({"steps_per_rev": 4096.5, "port": "5000", "stepper_hold": 1, "loop_dt": True})
    assert set(errors) == {"steps_per_rev", "port", "stepper_hold", "loop_dt"}


def test_unknown_key_is_rejected():
    assert "rm_rf" in check({"rm_rf": 1})[1]


def test_only_nullable_keys_accept_null():
    clean, errors = check({"watchdog_timeout": None, "servo_release_after": None})
    assert errors == {} and clean == {"watchdog_timeout": None, "servo_release_after": None}
    assert "port" in check({"port": None})[1]


def test_pins_must_be_complete_and_distinct():
    assert "stepper_pins" in check({"stepper_pins": {"1": [5, 6, 13, 19]}})[1]
    assert "stepper_pins" in check({"stepper_pins": {"1": [5, 6, 13], "2": [16, 20, 21, 26]}})[1]
    assert "stepper_pins" in check({"stepper_pins": {"1": [5, 6, 13, 19], "2": [5, 20, 21, 26]}})[1]
    assert "stepper_pins" in check({"stepper_pins": {"1": [5, 6, 13, 40], "2": [16, 20, 21, 26]}})[1]
    clean, errors = check({"stepper_pins": {"1": [4, 6, 13, 19], "2": [16, 20, 21, 26]}})
    assert errors == {} and clean["stepper_pins"]["1"][0] == 4


def test_constraints_between_keys_use_the_merged_config():
    # Chân servo mới trùng một chân động cơ đang dùng (không gửi kèm stepper_pins).
    assert "servo_pin" in check({"servo_pin": 5})[1]
    assert "default_rpm" in check({"max_rpm": 10})[1]          # default_rpm đang là 12
    assert check({"max_rpm": 10, "default_rpm": 8})[1] == {}
    assert "servo_min_pulse" in check({"servo_min_pulse": 0.0015, "servo_max_pulse": 0.0015})[1]


def test_error_text_uses_labels():
    _, errors = check({"servo_pin": 99})
    assert config.error_text(config.HARDWARE_FIELDS, errors).startswith("Chân GPIO servo: ")


# --- Ô chọn (choice), dùng cho nhóm Camera ---------------------------------------

CHOICE = [config.field("mode", "Khung hình", "choice",
                       options=[{"value": "16:9", "label": "16:9"}, {"value": "4:3", "label": "4:3"}])]


def test_choice_accepts_listed_value():
    clean, errors = config.validate(CHOICE, {"mode": "4:3"})
    assert errors == {} and clean == {"mode": "4:3"}


def test_choice_rejects_unlisted_value():
    clean, errors = config.validate(CHOICE, {"mode": "21:9"})
    assert clean == {} and "16:9" in errors["mode"]


def test_field_carries_options_for_web():
    assert CHOICE[0]["options"][1] == {"value": "4:3", "label": "4:3"}
    assert config.HARDWARE_FIELDS[0]["options"] is None
