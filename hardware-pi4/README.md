# Phần cứng Raspberry Pi 4

Chương trình chạy trên Raspberry Pi 4 để điều khiển máy đếm thuốc qua trình duyệt:

- 1 động cơ bước 28BYJ-48 (driver ULN2003) lắc trụ giấy để viên thuốc lọt xuống khay.
- Servo 1 nghiêng trụ giấy để đổ phần thuốc còn lại. Servo 2 xoay để đổi từ khay 1 sang khay 2.
- Camera Pi nhìn xuống khay.
- Model AI (NCNN) đếm viên, nhận diện loại thuốc và kiểm tra viên lỗi.
- **Chu trình tự động**: bấm một nút, máy tự lắc, predict, gửi kết quả khay 1, đổi khay, đổ thuốc, rồi predict và gửi kết quả khay 2.

| File | Nội dung |
|---|---|
| [stepper1_servo2_cam.py](stepper1_servo2_cam.py) | **Chương trình chính** (1 động cơ bước + 2 servo): web điều khiển, camera, predict, chu trình tự động, gửi kết quả lên web |
| [stepper2_servo1_cam.py](stepper2_servo1_cam.py) | Bản cũ 2 động cơ bước + 1 servo. **Không dùng nữa**, giữ để tham khảo |
| [API.md](API.md) | API cho backend web gọi Pi (bắt đầu / dừng mẻ, trạng thái) và cách Pi gửi kết quả lên web |
| [templates/index.html](templates/index.html) | Giao diện web (HTML, CSS, JavaScript) |
| [config.py](config.py) và [config/](config/) | Đọc / ghi 3 file cấu hình (phần cứng, camera, luồng xử lý) |
| [HUONG_DAN_LAP_MACH_SERVO2.md](HUONG_DAN_LAP_MACH_SERVO2.md) | Nối dây bản đang dùng (động cơ bước 1, servo 1, servo 2) và `config.txt` cho 2 kênh PWM |
| [HUONG_DAN_LAP_MACH_STEPPER.md](HUONG_DAN_LAP_MACH_STEPPER.md) | Linh kiện, camera, nguồn ngoài, xử lý sự cố (phần nối dây động cơ 2 là của bản cũ) |
| [test_stepper_pins.py](test_stepper_pins.py) | Kiểm tra dây IN1–IN4 của từng động cơ bước |
| [test_camera_record.py](test_camera_record.py) | Kiểm tra camera và quay video |
| [color_track.py](color_track.py), [test_color_track.py](test_color_track.py) | Tự bù màu khi ánh sáng đổi (sau khi khoá bằng giấy trắng) và kiểm thử của nó |

## Cài đặt (một lần)

```bash
cd hardware-pi4

# 1. Thư viện hệ thống
sudo apt install -y python3-picamera2 python3-gpiozero python3-opencv python3-flask \
                    python3-numpy python3-pil ffmpeg git-lfs
git lfs install

# 2. Môi trường Python có ncnn
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt

# 3. Gói model từ Hugging Face (chỉ lấy thư mục pill-ai-pi4-ncnn)
GIT_LFS_SKIP_SMUDGE=1 git clone --no-checkout \
    https://huggingface.co/quinha10/pi4-pill-counting-captured5 hf-pill
cd hf-pill
git sparse-checkout set pill-ai-pi4-ncnn
GIT_LFS_SKIP_SMUDGE=1 git checkout main
git lfs pull --include="pill-ai-pi4-ncnn/*"
cd ..

# 4. Khoá bí mật (không commit): điền WEB_API_KEY (key web cấp cho tài khoản vai trò machine)
#    và WEB_SERVER_URL (địa chỉ backend, cổng 8000, không có / ở cuối) vào .env
cp .env.example .env && chmod 600 .env
```

**Thư mục `hf-pill/pill-ai-pi4-ncnn` luôn cần có**: chương trình lấy code suy luận ở đó (`infer.py`, `infer_ncnn.py`, `camera.py`). Thư mục `bundle/` trong đó là model dự phòng, dùng khi Pi chưa có bản OTA hoặc bản OTA không nạp được; lấy bản mới bằng tay: `git -C hf-pill pull && git -C hf-pill lfs pull --include="pill-ai-pi4-ncnn/*"`.

**Model tự cập nhật qua OTA.** Sau khi chạy `bash device/install_pi.sh` (xem [`device/README.md`](../device/README.md)), chương trình nạp model từ `/opt/pill-counter/models/current`. Admin bấm Xuất bản trên web → web gọi `POST /api/update_model`:
- Pi rảnh: trả 202, chạy OTA ở nền (tải, kiểm tra rồi đổi model), lần predict tới dùng bản mới. Trong lúc OTA chạy, Pi từ chối bắt đầu mẻ.
- Pi đang chạy mẻ: trả 409 (`reason: batch`), không tự đợi; web gọi lại khi mẻ kết thúc. Đang cập nhật dở: 409 (`reason: updating`).
- Tiến trình và kết quả xem ở trường `model` của `GET /api/status`.

## Chạy

```bash
python3 stepper1_servo2_cam.py
```

Mở trình duyệt tới `http://<ip-pi>:5000`. Không chạy cùng lúc với bản cũ `stepper2_servo1_cam.py` (cùng chân GPIO, cùng cổng 5000). Nếu Python hệ thống không có `ncnn`, chương trình tự chạy lại bằng `.venv/bin/python`.

## Chu trình tự động

1. Servo 1 về góc bình thường (mặc định 45°), servo 2 về khay 1 (góc nhỏ nhất `servo2_min_angle`, mặc định 8°). Động cơ bước lắc thuận/ngược ±`swing` (mặc định 480°) quanh vị trí hiện tại. Trong lúc lắc chỉ đếm nhanh bằng YOLO.
2. Khi **đã lắc ≥ Lắc tối thiểu** (mặc định 60 s) và **khay yên ≥ Khay 1 yên** (mặc định 20 s), động cơ bước dừng. Chờ khay yên `settle` (mặc định 3 s), rồi predict đủ 3 model. Khay thay đổi hoặc ánh sáng đổi màu trong lúc predict thì predict lại (tối đa `max_repredict` = 3 lần). Sau đó gửi kết quả khay 1.
3. Servo 2 quay tới góc khay 2 (`servo2_tray2_angle`, mặc định 180°), nghỉ `pause` (mặc định 1 s), rồi servo 1 nghiêng (mặc định 155°) để đổ thuốc còn lại xuống khay 2.
4. Khi khay 2 yên ≥ **Khay 2 yên** (mặc định 5 s), predict, gửi kết quả khay 2, rồi servo 1 về góc bình thường.

Bấm Dừng / web huỷ mẻ, hoặc chu trình gặp lỗi: động cơ bước dừng ngay, servo giữ nguyên góc lúc đó (không tự về góc bình thường).

Thời gian và góc servo 1 nằm trong `config/process.json`, chỉnh trên web có hiệu lực từ mẻ sau. Góc servo 2, chân GPIO, tốc độ nằm trong `config/hardware.json`: chỉ đọc lúc khởi động, sửa xong phải chạy lại chương trình. Khoá nào chưa có trong file thì dùng mặc định trong `config.py`.

## Cấu hình

Mọi thông số nằm trong 3 file ở thư mục `config/`: `hardware.json` (chân GPIO, động cơ, servo), `camera.json` (khung hình, chỉnh ảnh, stream) và `process.json` (chu trình tự động, model). Khi chỉnh camera hoặc thông số chu trình trên web, giá trị được ghi lại vào file tương ứng. Ý nghĩa từng khoá xem [config/README.md](config/README.md).

Web gọi Pi (chi tiết: [API.md](API.md)):
- `POST /api/start {"batch_id"}`: chạy mẻ. `batch_id` sai trả 400; đang chạy mẻ, hoặc đang cập nhật model, trả 409.
- `POST /api/stop {"batch_id"}`: dừng, chỉ khi đúng mẻ đang chạy (khác mẻ: 409).
- `GET /api/status`: bước chu trình, kết quả gửi từng khay, trạng thái model.
- Ngoài ra: `GET/PUT /api/config`, `GET /api/camera/preview.jpg`, `POST /api/update_model`, `POST /api/retry_image`.

Pi gửi kết quả từng khay lên web. Chu trình chạy hết và số lượng của cả 2 khay đã lên web (ảnh gửi lỗi vẫn tính) thì Pi gọi `POST /api/batches/{id}/finish` để web chuyển mẻ sang "Xong". Khay nào gửi số lượng lỗi, hoặc chu trình bị huỷ / lỗi, thì Pi không tự kết thúc: người vận hành kiểm tra rồi bấm Kết thúc trên web. Bấm "Bắt đầu" ngay trên web của Pi là chạy thử: không gửi web. Mọi kết quả đều có bản dự phòng trong `results/`: `trayN_<giờ>.json` và ảnh đã vẽ khung `trayN_<giờ>.jpg`.

Pi gửi kèm **danh sách từng viên** (nhãn, độ tin cậy, lỗi, khung tỉ lệ 0-1) và gửi web **ảnh gốc sạch** của khay (web tự vẽ khung, cắt ảnh từng viên); ảnh gốc này cũng lưu ở `results/trayN_<giờ>_raw.jpg` để nút "Gửi lại ảnh" trên web gửi lại đúng ảnh đó. Không tạo được ảnh gốc thì Pi gửi ảnh đã vẽ khung và bỏ khung (`bbox`) của từng viên, để web không vẽ lệch. Đúng thuốc / sai thuốc / viên bể do **web** đối chiếu với mẫu của mẻ, Pi chỉ gửi nhãn.
