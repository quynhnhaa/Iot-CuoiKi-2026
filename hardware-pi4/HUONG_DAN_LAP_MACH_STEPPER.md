# Hướng dẫn lắp mạch: 2 động cơ bước + 1 servo + Camera Pi trên Raspberry Pi 4

Chương trình đi kèm: [stepper2_servo1_cam.py](stepper2_servo1_cam.py)

## 1. Linh kiện cần có

| Linh kiện | Số lượng | Ghi chú |
|---|---|---|
| Raspberry Pi 4 + nguồn 5V/3A USB-C | 1 | Nguồn riêng cho Pi |
| Động cơ bước 28BYJ-48 (5V) | 2 | Loại 5 dây, giắc trắng 5 chân |
| Mạch driver ULN2003 (bán kèm 28BYJ-48) | 2 | Mỗi động cơ 1 mạch |
| Servo SG90 / MG90S (hoặc MG996R) | 1 | |
| Camera Pi (Camera Module v1 / v2 / v3) + cáp dẹt CSI | 1 | |
| Nguồn 5V ngoài ≥ 2A: adapter 5V/2–3A, hoặc mạch hạ áp LM2596 / XL4015 chỉnh ra 5.0V | 1 | Cấp cho 2 ULN2003 + servo (MG996R → nguồn ≥ 3A) |
| Tụ hoá 470–1000 µF 16V | 1 | Đặt ở đường 5V ngoài, chống sụt áp khi động cơ chạy |
| Breadboard, dây Dupont đực–cái, cái–cái | | |

Dòng điện tiêu thụ ước tính: mỗi 28BYJ-48 khoảng 240 mA, SG90 tối đa khoảng 700 mA khi kẹt. Tổng khoảng 1.2 A, nên nguồn 5V/2A là đủ.

> ⚠️ **Không** lấy nguồn cho động cơ bước hay servo từ chân 5V của Pi. Khi động cơ khởi động, điện áp bị sụt, Pi sẽ khởi động lại, camera bị lỗi khung hình, thẻ nhớ có thể hỏng.

## 2. Bảng nối chân

Đánh số chân theo **BCM** (trong code), trong ngoặc là **số chân vật lý** trên header 40 chân.

### Động cơ bước qua ULN2003

| ULN2003 #1 (động cơ bước 1) | Raspberry Pi | | ULN2003 #2 (động cơ bước 2) | Raspberry Pi |
|---|---|---|---|---|
| IN1 | GPIO5 (pin 29) | | IN1 | GPIO16 (pin 36) |
| IN2 | GPIO6 (pin 31) | | IN2 | GPIO20 (pin 38) |
| IN3 | GPIO13 (pin 33) | | IN3 | GPIO21 (pin 40) |
| IN4 | GPIO19 (pin 35) | | IN4 | GPIO26 (pin 37) |
| + (5–12V) | **+5V nguồn ngoài** | | + (5–12V) | **+5V nguồn ngoài** |
| − | GND chung | | − | GND chung |

- Cắm giắc trắng 5 chân của 28BYJ-48 vào ổ trên mạch ULN2003. Giắc có khấc nên chỉ cắm được một chiều.
- **Giữ jumper ON/OFF** (2 chân cạnh cọc +/−) trên ULN2003, vì tháo ra là động cơ mất nguồn.
- 4 đèn LED A, B, C, D trên ULN2003 sáng lần lượt khi động cơ chạy, dùng để kiểm tra dây IN1–IN4.

### Servo

Servo có 3 dây: **nâu/đen = GND**, **đỏ = +5V**, **cam/vàng = tín hiệu**.

| Dây servo | Nối vào |
|---|---|
| Cam (tín hiệu) | GPIO18 (pin 12), chân PWM phần cứng |
| Đỏ | +5V nguồn ngoài |
| Nâu | GND chung |

**Bật PWM phần cứng cho servo (làm 1 lần, để servo không rung):**

```bash
echo "dtoverlay=pwm,pin=18,func=2" | sudo tee -a /boot/firmware/config.txt
sudo reboot
```

Sau khi khởi động lại, chạy chương trình sẽ thấy dòng `[Servo] GPIO18 - PWM PHẦN CỨNG`. Nếu chưa thêm dòng này, chương trình vẫn chạy nhưng dùng PWM phần mềm, và servo sẽ rung khi camera hoặc động cơ bước đang chạy.

### Camera Pi

1. **Tắt Pi** trước khi cắm cáp camera.
2. Nhấc nhẹ lẫy nhựa của cổng **CAMERA** (cổng CSI nằm giữa cổng HDMI và jack âm thanh, *không phải* cổng DISPLAY).
3. Cắm cáp dẹt, **mặt tiếp điểm kim loại quay về phía cổng HDMI**, ấn lẫy xuống.
4. Đầu cáp phía camera: mặt kim loại quay về phía bo mạch camera.
5. Kiểm tra: `rpicam-hello --list-cameras` phải hiện tên cảm biến (ov5647 = v1, imx219 = v2, imx708 = v3).

## 3. Sơ đồ

```
  NGUỒN 5V NGOÀI (≥2A)                             RASPBERRY PI 4 (nguồn USB-C riêng)
  (+5V) ──┬──► ULN2003 #1 [+]                      ┌────────────────────────────────────┐
          ├──► ULN2003 #2 [+]                      │ pin 29  GPIO5  ───► ULN2003 #1 IN1 │
          ├──► Servo (đỏ)                          │ pin 31  GPIO6  ───► ULN2003 #1 IN2 │
          └──► Tụ 1000µF (+)                       │ pin 33  GPIO13 ───► ULN2003 #1 IN3 │
  (GND) ──┬──► ULN2003 #1 [−]                      │ pin 35  GPIO19 ───► ULN2003 #1 IN4 │
          ├──► ULN2003 #2 [−]                      │                                    │
          ├──► Servo (nâu)                         │ pin 36  GPIO16 ───► ULN2003 #2 IN1 │
          └──► Tụ 1000µF (−)                       │ pin 38  GPIO20 ───► ULN2003 #2 IN2 │
                 │                                 │ pin 40  GPIO21 ───► ULN2003 #2 IN3 │
  ULN2003 #1 [giắc 5 chân] ──► 28BYJ-48 số 1       │ pin 37  GPIO26 ───► ULN2003 #2 IN4 │
  ULN2003 #2 [giắc 5 chân] ──► 28BYJ-48 số 2       │                                    │
                 │                                 │ pin 12  GPIO18 ───► Servo (cam)    │
                 │                                 │ pin 39  GND ──┐                    │
                 │                                 │ [CSI] ◄═══════╪═══ cáp dẹt Camera  │
                 │                                 └───────────────┼────────────────────┘
       ══════════╧═════════ ĐƯỜNG GND CHUNG ═══════════════════════╛
   (GND nguồn ngoài = GND 2 ULN2003 = GND servo = GND Pi pin 39)
```

Vị trí chân trên header 40 chân (pin 1 là chân có đế hàn vuông, nằm ở đầu header xa cổng USB; cột lẻ ở phía trong bo mạch, cột chẵn sát mép):

```
              3V3  (1) (2)  5V   ← KHÔNG dùng cho động cơ
                   (3) (4)  5V
                   (5) (6)  GND
                   (7) (8)
              GND  (9) (10)
                  (11) (12) GPIO18 ← Servo
                  (13) (14) GND
                  (15) (16)
              3V3 (17) (18)
                  (19) (20) GND
                  (21) (22)
                  (23) (24)
              GND (25) (26)
                  (27) (28)
  ST1 IN1 → GPIO5 (29) (30) GND
  ST1 IN2 → GPIO6 (31) (32)
  ST1 IN3 → GPIO13(33) (34) GND
  ST1 IN4 → GPIO19(35) (36) GPIO16 ← ST2 IN1
  ST2 IN4 → GPIO26(37) (38) GPIO20 ← ST2 IN2
              GND (39) (40) GPIO21 ← ST2 IN3
```

**Nguyên tắc quan trọng nhất: tất cả GND phải nối chung**, gồm GND Pi, GND nguồn ngoài, GND 2 mạch ULN2003 và GND servo. Không có GND chung thì tín hiệu GPIO không có điểm tham chiếu, động cơ sẽ rung tại chỗ hoặc không chạy.

## 4. Thứ tự lắp ráp an toàn

1. Tắt Pi, rút hết nguồn.
2. Cắm camera vào cổng CSI (mục 2).
3. Nếu dùng mạch hạ áp LM2596: chỉnh ra **5.0V** bằng đồng hồ **trước khi** nối động cơ và servo.
4. Nối toàn bộ GND trước (dây đen chung trên breadboard), gồm cả 1 dây từ pin 39 của Pi.
5. Nối 8 dây IN1–IN4 của 2 ULN2003 và dây tín hiệu servo theo bảng ở mục 2.
6. Nối +5V ngoài vào cọc + của 2 ULN2003 và dây đỏ servo. Cắm tụ 470–1000 µF song song đường 5V (chân dài là +).
7. Kiểm tra lại: không có dây 5V nào chạm vào chân GPIO, vì GPIO chỉ chịu được 3.3V.
8. Bật nguồn Pi trước, sau đó mới bật nguồn 5V ngoài.

## 5. Kiểm tra từng phần trước khi chạy chương trình chính

```bash
cd ~/Documents/iot-teams-2026/CuoiKi
python3 test_stepper_pins.py 1      # LED A,B,C,D trên ULN2003 #1 sáng lần lượt, rồi động cơ 1 quay 1 vòng
python3 test_stepper_pins.py 2      # tương tự với động cơ 2
python3 test_camera_record.py       # xem camera + thử quay video tại http://<ip-pi>:5000
```

## 6. Chạy chương trình

```bash
cd ~/Documents/iot-teams-2026/CuoiKi
python3 stepper2_servo1_cam.py
```

Mở trình duyệt trên máy cùng mạng: `http://<ip-của-pi>:5000` (xem IP bằng `hostname -I`).

- **Camera**: xem trực tiếp. Nút **● RECORD / ■ STOP** quay video `.mp4` (1280x720), nút **Chụp ảnh** lưu `.jpg`. File nằm ở thư mục `videos/`, có thể xem, tải về hoặc xoá ở thẻ "Video / ảnh đã lưu".
- **Khung camera**: chọn 16:9 (góc hẹp), 4:3 (góc rộng nhất) hoặc 1:1 (khung vuông), lật ngang / lật dọc / xoay 180° (khi camera gắn ngược), zoom 1–4x và dịch khung ngang/dọc. Zoom và dịch khung chỉnh được cả khi đang quay. Đổi khung hoặc lật ảnh thì phải dừng quay trước. Cài đặt được lưu lại cho lần chạy sau.
- **Động cơ bước 1 / 2**: điều khiển riêng từng động cơ.
  - ⟲ Ngược / ■ Dừng / ⟳ Thuận: quay liên tục theo chiều đã chọn.
  - Thanh **Tốc độ**: 1–15 vòng/phút.
  - **⇄ Lắc**: quay qua lại giữa 0° và biên độ đã nhập.
  - **Tới góc**: quay tới góc nhập vào (tính từ điểm 0) rồi dừng. **Về 0**: quay về điểm 0. **Đặt 0**: lấy vị trí hiện tại làm điểm 0.
- **Cả 2 động cơ bước**: các nút giống trên nhưng ra lệnh cho cả 2 động cơ cùng lúc.
- **Servo**: thanh "Góc" chọn 0–180°, thanh "Tốc độ quay" chọn 5–600 °/s.
- **Dừng tất cả**: nút đỏ hoặc phím Space.

Không được chạy cùng lúc với `stepper_servo_cam.py` hoặc `test_camera_record.py`, vì các chương trình này dùng chung camera, GPIO và cổng 5000.

## 7. Tinh chỉnh trong code (phần CẤU HÌNH)

| Biến | Ý nghĩa |
|---|---|
| `STEPPER_PINS`, `SERVO_PIN` | Đổi chân GPIO nếu nối khác |
| `MAX_RPM`, `MIN_STEP_DELAY` | Tốc độ tối đa động cơ bước. Động cơ rung mà không quay thì giảm `MAX_RPM` |
| `STEPPER_HOLD` | `True` = giữ điện cuộn dây khi dừng (giữ lực, nhưng động cơ và ULN2003 nóng) |
| `DEFAULT_SWING` | Biên độ lắc mặc định |
| `SERVO_MIN_PULSE`, `SERVO_MAX_PULSE` | Độ rộng xung ứng với 0° và 180°. Servo kêu rè ở biên thì thu hẹp lại |
| `SERVO_RELEASE_AFTER` | Ngắt xung sau khi servo đứng yên (chống rung). Đặt `None` nếu servo cần giữ lực |
| `CAM_MODES`, `BITRATE` | Độ phân giải, fps, bitrate của từng khung (16:9 / 4:3 / 1:1) ở 2 mức chất lượng "Nét cao" và "Mượt" |
| `IMAGE_TUNING` | Giới hạn và giá trị mặc định của độ nét, độ sáng, tương phản, độ đậm màu |
| `VIEW_WIDTH` | Chiều ngang ảnh xem trên web. Để nhỏ giúp động cơ bước chạy mượt hơn |
| `MAX_ZOOM` | Mức zoom lớn nhất trên thanh trượt |
| `cam_settings.json` | Tự tạo khi chỉnh khung trên web. Xoá file này để về mặc định |
| `WATCHDOG_TIMEOUT` | Số giây mất kết nối web thì tự dừng động cơ bước (`None` = không dừng) |

## 8. Xử lý sự cố

| Hiện tượng | Nguyên nhân thường gặp |
|---|---|
| Động cơ bước rung tại chỗ, không quay | Sai thứ tự dây IN1–IN4 (chạy `test_stepper_pins.py` xem LED); tốc độ quá cao; nguồn 5V yếu |
| LED ULN2003 không sáng | Chưa nối GND chung; dây IN lỏng; quên jumper ON/OFF |
| Động cơ quay ngược chiều mong muốn | Bình thường, chỉ cần bấm nút chiều kia. Muốn đảo hẳn thì đổi thứ tự chân trong `STEPPER_PINS` thành (IN4, IN3, IN2, IN1) |
| Góc bị lệch dần sau nhiều vòng | Trượt bước do tải nặng hoặc chạy nhanh. Giảm tốc độ, rồi dùng "Đặt 0" để chỉnh lại |
| Pi tự khởi động lại khi động cơ chạy | Đang lấy nguồn động cơ hoặc servo từ Pi; thiếu GND chung |
| Servo rung, giật | Chưa bật PWM phần cứng (xem mục 2, servo phải ở pin 12); nguồn 5V yếu hoặc thiếu tụ lọc; thiếu GND chung |
| `Không mở được camera` / `Device or resource busy` | Cáp CSI cắm ngược hoặc lỏng; đang có chương trình khác dùng camera (`pkill -f stepper_servo_cam.py`) |
| Ảnh mờ, nhòe | Chọn "Nét cao"; vặn ống kính camera để chỉnh nét (camera ov5647 nét sẵn ở khoảng 1 m trở ra); thêm đèn chiếu sáng |
| Bấm RECORD nhưng không có file video | Thiếu ffmpeg: `sudo apt install ffmpeg` |
| ULN2003 / động cơ nóng | Bình thường khi chạy lâu. Giữ `STEPPER_HOLD = False` để ngắt điện khi dừng |
