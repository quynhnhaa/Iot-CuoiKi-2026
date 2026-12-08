# Cấu hình

Mọi thông số của chương trình nằm trong 3 file JSON ở thư mục này.

| File | Nội dung | Ai ghi |
|---|---|---|
| `hardware.json` | Chân GPIO, động cơ bước, servo, web server | Sửa tay, hoặc admin sửa trên trang «Cấu hình máy» của web quản lý. Lưu xong phải chạy lại chương trình |
| `camera.json` | Khung hình, chỉnh ảnh, stream, quay video | Web ghi khi chỉnh camera. Các khoá khác sửa tay |
| `process.json` | Chu trình tự động, model predict | Web ghi khi bấm "Lưu thông số" hoặc "Về mặc định". Các khoá khác sửa tay |

- Chỉnh trên web: lưu vào file ngay, có hiệu lực luôn.
- Sửa tay: tắt chương trình, sửa file, rồi chạy lại. Nếu sửa khi chương trình đang chạy, lần web lưu tiếp theo sẽ ghi đè lên phần bạn sửa.
- Thiếu file hoặc thiếu khoá: chương trình dùng giá trị mặc định trong [../config.py](../config.py) và ghi bổ sung vào file.
- File sai cú pháp JSON: chương trình đổi tên nó thành `*.json.bad` rồi tạo file mới từ mặc định.
- JSON không có chú thích, nên ý nghĩa từng khoá được ghi ở dưới. `null` nghĩa là "không dùng".

## hardware.json

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `stepper_pins` | `{"1": [5,6,13,19], "2": [16,20,21,26]}` | Chân GPIO (số BCM) nối IN1–IN4 của từng ULN2003 |
| `steps_per_rev` | `4096` | Số bước mỗi vòng của 28BYJ-48 (half-step) |
| `min_step_delay` | `0.0008` | Thời gian ngắn nhất giữa 2 bước (giây). Nhỏ hơn dễ trượt bước |
| `default_rpm` | `12` | Tốc độ động cơ bước khi khởi động (vòng/phút) |
| `max_rpm` | `15` | Tốc độ tối đa trên web. Động cơ rung mà không quay thì giảm |
| `default_swing` | `180` | Biên độ lắc mặc định ở chế độ chạy tay (độ) |
| `stepper_hold` | `false` | `true` = giữ điện cuộn dây khi dừng (giữ lực nhưng nóng) |
| `servo_pin` | `18` | Chân servo. GPIO18 dùng được PWM phần cứng (servo không rung) |
| `servo_min_pulse`, `servo_max_pulse` | `0.0005`, `0.0025` | Độ rộng xung (giây) ứng với 0° và 180°. Servo kêu rè ở biên thì thu hẹp |
| `servo_start_angle` | `45` | Góc servo khi khởi động |
| `servo_speed` | `120` | Tốc độ servo mặc định (độ/giây) |
| `servo_release_after` | `1.0` | Đứng yên bao nhiêu giây thì ngắt xung (chống rung). `null` = luôn giữ lực |
| `loop_dt` | `0.02` | Chu kỳ cập nhật servo (giây) |
| `watchdog_timeout` | `null` | Mất kết nối web bao nhiêu giây thì dừng động cơ bước. `null` = chạy tiếp |
| `port` | `5000` | Cổng web |

Các khoá sau dùng cho chương trình chính `stepper1_servo2_cam.py` (động cơ bước 2 thay bằng servo 2); bản cũ `stepper2_servo1_cam.py` bỏ qua chúng:

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `servo2_stepper1_pins` | `[5, 6, 13, 16]` | Chân IN1–IN4 của động cơ 1. IN4 dùng GPIO16 để nhường GPIO19 cho servo 2 |
| `servo2_pin` | `19` | Chân servo 2 (PWM phần cứng kênh 1, cần `dtoverlay=pwm-2chan`) |
| `servo2_min_angle`, `servo2_max_angle` | `8`, `180` | Giới hạn góc servo 2. Góc nhỏ nhất cũng là góc khay 1. Không nên để 0°: servo gồng vào chốt chặn |
| `servo2_tray2_angle` | `180` | Góc servo 2 ở khay 2 (bị giới hạn trong min–max) |
| `servo2_speed` | `230` | Tốc độ servo 2 (độ/giây) |

## camera.json

**Chỉnh trên web** (mục camera):

| Khoá | Ý nghĩa |
|---|---|
| `mode` | Khung hình: `"16:9"`, `"4:3"` hoặc `"1:1"` |
| `quality` | `"hq"` (nét, 15 fps ở 4:3 và 1:1) hoặc `"fast"` (mượt, 30 fps) |
| `hflip`, `vflip` | Lật ngang, lật dọc |
| `zoom`, `pan_x`, `pan_y` | Zoom (1 tới `max_zoom`) và dịch khung (-1 tới 1) |
| `sharpness`, `ev`, `contrast`, `saturation` | Độ nét, độ sáng (EV), tương phản, độ đậm màu. Mặc định: 1.3, **-1.5**, 1.1, 1.1 |
| `awb_auto` | `true` = camera tự cân bằng trắng (màu có thể trôi theo vật trong khay). `false` = khoá màu bằng 2 gain dưới. Nút "Khoá bằng giấy trắng" tự đặt `false` |
| `red_gain`, `blue_gain` | Gain kênh đỏ / xanh dương khi khoá cân bằng trắng (0.3–8). Nút "Khoá bằng giấy trắng" tự tính, tự bù màu sẽ tự chỉnh tiếp |
| `wb_track` | `true` = **tự bù màu**: sau khi khoá bằng giấy trắng, khi ánh sáng đổi màu thì tự chỉnh 2 gain cho ảnh về đúng màu lúc khoá (so với ảnh mốc `config/wb_ref.png`). Kéo tay thanh gain thì tự tắt |

**Tự bù màu.** Lúc bấm "Khoá bằng giấy trắng", chương trình chụp một ảnh mốc thu nhỏ (`config/wb_ref.png`, không commit).
Sau đó cứ 0.5 giây nó so ảnh camera với ảnh mốc: nền khay, thành khay không đổi màu theo thuốc, nên nếu cả khung cùng ngả
một màu thì đó là do đèn, và nó chỉnh gain để bù. Ánh sáng lệch lớn (trên 8%) thì tạm ngừng predict, bù xong (thường 3–5 giây) thì predict lại.
Ảnh mốc bị bỏ khi đổi khung hình, chất lượng, lật, zoom, dịch khung, tương phản hoặc độ đậm màu: khi đó cần bấm khoá lại.
Không đo được (thuốc che gần hết khung, quá tối) thì giữ nguyên gain. Hai khay phải cùng màu nền thì mới bù đúng cho cả hai.

**Chỉ sửa tay:**

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `view_width` | `1080` | Chiều ngang ảnh xem trên web. Nhỏ hơn (vd 640) đỡ tốn CPU nhưng mờ hơn |
| `jpeg_quality` | `85` | Chất lượng ảnh xem trên web (không ảnh hưởng video) |
| `max_zoom` | `4.0` | Mức zoom lớn nhất |
| `focus_every` | `5` | Đo độ nét mỗi bao nhiêu khung (dùng khi vặn ống kính) |
| `record_bitrate` | `{"hq": 12000000, "fast": 6000000}` | Bitrate video nút RECORD (bit/giây) |
| `predict_record_bitrate` | `"10M"` | Bitrate video nút RECORD PREDICT |

## process.json

**Chỉnh trên web** (mục "Chu trình tự động"):

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `tmin` | `60` | Lắc tối thiểu bao nhiêu giây |
| `t` | `20` | Khay 1 phải yên bao nhiêu giây (không còn viên rớt) thì dừng lắc |
| `t2` | `5` | Khay 2 phải yên bao nhiêu giây sau khi đổ thì predict |
| `settle` | `3` | Sau khi dừng động cơ 1, hoặc khay vừa thay đổi, đợi yên bao nhiêu giây rồi predict |
| `pause` | `1` | Động cơ 2 quay xong, nghỉ bao nhiêu giây rồi servo mới đổ |
| `max_repredict` | `3` | Khay cứ thay đổi trong lúc predict thì predict lại tối đa bấy nhiêu lần rồi gửi luôn |
| `swing` | `480` | Động cơ 1 lắc thuận/ngược bao nhiêu độ |
| `tray_move` | `185` | Động cơ 2 quay thêm bao nhiêu độ để sang khay 2 (âm = quay ngược) |
| `servo_home` | `45` | Góc servo bình thường |
| `servo_dump` | `155` | Góc servo để đổ thuốc còn lại xuống khay 2 |

**Chỉ sửa tay:**

| Khoá | Mặc định | Ý nghĩa |
|---|---|---|
| `pill_use_gate` | `true` | Predict chạy tay: `true` = chỉ predict khi khay thay đổi rồi yên (MotionGate). `false` = predict liên tục |
| `pill_threads` | `2` | Số luồng NCNN. Nhiều hơn thì predict nhanh hơn nhưng động cơ bước dễ giật |

## Khoá bí mật: file `.env`

Khoá không để trong `config/` (thư mục này được commit), mà để trong file `hardware-pi4/.env`. File này **không commit** (có trong `.gitignore`) và chỉ chủ máy đọc được (`chmod 600`). Mẫu xem ở `.env.example`.

| Biến | Ý nghĩa |
|---|---|
| `WEB_API_KEY` | API key web cấp cho tài khoản máy (role `machine`). Pi gửi kèm header `X-API-Key` khi gửi kết quả khay lên web |

Sửa `.env` xong phải chạy lại chương trình.
