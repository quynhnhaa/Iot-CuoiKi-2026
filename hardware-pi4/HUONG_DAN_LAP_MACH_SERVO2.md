# Lắp mạch: 1 động cơ bước + 2 servo + Camera Pi (Raspberry Pi 4)

Chương trình: [stepper1_servo2_cam.py](stepper1_servo2_cam.py) (thay động cơ bước 2 bằng servo 2).
Camera, nguồn ngoài, tụ lọc giữ nguyên như [HUONG_DAN_LAP_MACH_STEPPER.md](HUONG_DAN_LAP_MACH_STEPPER.md).

| Thiết bị | Dây | Nối vào |
|---|---|---|
| ULN2003 (động cơ bước 1) | IN1 / IN2 / IN3 | GPIO5 (pin 29) / GPIO6 (pin 31) / GPIO13 (pin 33) |
| | IN4 | **GPIO16 (pin 36)**, đổi từ GPIO19 |
| Servo 1 | cam | GPIO18 (pin 12), PWM phần cứng kênh 0 |
| Servo 2 | cam | **GPIO19 (pin 35)**, PWM phần cứng kênh 1 |
| Cả 2 servo | đỏ / nâu | +5V nguồn ngoài / GND chung |

Tháo ULN2003 #2. Pi 4 chỉ có 2 kênh PWM phần cứng (GPIO18 và GPIO19), nên cả 2 servo đều không rung.

## config.txt (làm 1 lần)
```bash
sudo nano /boot/firmware/config.txt
# xoá dòng dtoverlay=pwm,pin=18,func=2 (nếu có), thêm:
dtoverlay=pwm-2chan,pin=18,func=2,pin2=19,func2=2
sudo reboot
```
Khi chạy phải thấy `[Servo] GPIO18 - PWM PHẦN CỨNG` và `[Servo2] GPIO19 - PWM PHẦN CỨNG`.

Góc servo 2: khay 1 = `SERVO2_START_ANGLE` (0°), khay 2 = `SERVO2_TRAY2_ANGLE` (180°) ở đầu file.
Không chạy cùng lúc với `stepper2_servo1_cam.py`.
