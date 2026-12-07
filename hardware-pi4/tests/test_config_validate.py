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
    assert {spec["key"] for spec in config.HARDWARE_FIELDS} == set(HW)
    clean, errors = check(copy.deepcopy(HW))
    assert errors == {}
    assert clean == HW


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
