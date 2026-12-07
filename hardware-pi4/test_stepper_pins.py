"""Kiểm tra động cơ bước: bật lần lượt IN1..IN4 (nhìn đèn LED A,B,C,D trên ULN2003), rồi quay 1 vòng.

Chạy (tắt stepper_servo_cam.py trước):
    python3 test_stepper_pins.py 1      # chỉ động cơ bước 1
    python3 test_stepper_pins.py 2      # chỉ động cơ bước 2
    python3 test_stepper_pins.py all    # CẢ 2 CÙNG LÚC (1 luồng, không camera/servo/web)
"""
import sys
import time

from gpiozero import DigitalOutputDevice

PINS = {
    "1": (5, 6, 13, 19),     # chân vật lý 29, 31, 33, 35
    "2": (16, 20, 21, 26),   # chân vật lý 36, 38, 40, 37
}
PHYS = {5: 29, 6: 31, 13: 33, 19: 35, 16: 36, 20: 38, 21: 40, 26: 37}
HALF_STEP = ((1, 0, 0, 0), (1, 1, 0, 0), (0, 1, 0, 0), (0, 1, 1, 0),
             (0, 0, 1, 0), (0, 0, 1, 1), (0, 0, 0, 1), (1, 0, 0, 1))

arg = sys.argv[1] if len(sys.argv) > 1 else "2"
names = list(PINS) if arg == "all" else [arg]
motors = {n: [DigitalOutputDevice(p, initial_value=False) for p in PINS[n]] for n in names}
try:
    for n in names:
        print(f"[1] Động cơ {n}: bật từng chân 1.5 s - LED trên ULN2003 phải sáng lần lượt A, B, C, D")
        for i, (o, p) in enumerate(zip(motors[n], PINS[n])):
            o.on()
            print(f"   IN{i + 1} = GPIO{p} (chân vật lý {PHYS[p]}) -> LED {'ABCD'[i]}")
            time.sleep(1.5)
            o.off()

    print(f"[2] Quay thuận 1 vòng: động cơ {', '.join(names)} cùng lúc (khoảng 3.3 s)")
    for k in range(4096):
        for outs in motors.values():
            for o, v in zip(outs, HALF_STEP[k % 8]):
                o.value = v
        time.sleep(0.0008)
    print("Xong.")
finally:
    for outs in motors.values():
        for o in outs:
            o.off()
            o.close()
    print("vcgencmd:", __import__("subprocess").getoutput("vcgencmd get_throttled"))
