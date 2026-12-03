# Cập nhật Model AI từ xa (OTA) cho Raspberry Pi

Tài liệu này hướng dẫn quy trình **đóng gói → xuất bản trên Web → Raspberry Pi tự tải và chuyển đổi model không cần SSH**, kèm cơ chế an toàn **A/B symlink** và **tự động rollback** khi bản mới gặp lỗi.

## 1. Phân bổ thư mục khi triển khai

| Thư mục | Nơi chạy | Vai trò |
|---|---|---|
| `web/` | Server / Laptop | Chạy giao diện quản lý (nhà thuốc mở qua trình duyệt) + API OTA + lưu gói `.tar.gz`. |
| `model/` | Máy Train GPU | Chứa code train, đánh giá và script đóng gói `package_model_bundle.py`. |
| `data/` | Server / Máy Train | Dữ liệu train và ảnh mẫu nhà thuốc tải lên. |
| `device/` | **Raspberry Pi** *(chép 1 lần)* | Chứa `ota_updater.py`, `self_test.py`, `systemd` và `install_pi.sh`. |

## 2. Cấu trúc trên Raspberry Pi

```text
/opt/pill-counter/
├── device/                  # Mã nguồn từ thư mục device/ của repo
└── models/
    ├── releases/
    │   ├── v1.0.0/          # Bản cũ (dự phòng rollback)
    │   └── v1.1.0/          # Bản mới
    ├── staging/             # Tải tạm, xóa ngay sau khi xong
    ├── current -> releases/v1.1.0   # Symlink trỏ bản đang chạy
    └── previous -> releases/v1.0.0  # Symlink bản trước đó
```

> Dịch vụ AI chính (`pill-ai.service`) chỉ cần luôn đọc model từ đường dẫn cố định `/opt/pill-counter/models/current/`.

## 3. Bước 1 — Đóng gói model (trên Máy Train)

Đóng gói từ thư mục chứa trọng số (khuyến nghị xuất sang `.onnx`) và `config.json`:

```bash
python model/scripts/package_model_bundle.py \
  --version 1.0.0 \
  --input-dir model/runs/export_v1 \
  --targets MC-064,MC-091 \
  --notes "Cập nhật mẫu thuốc mới"
```

Nếu muốn tạo nhanh gói mẫu (demo) để kiểm thử luồng OTA trước khi có trọng số thật:

```bash
python model/scripts/package_model_bundle.py --version 1.0.0 --demo
```

Tệp đầu ra mặc định nằm tại `model/runs/bundles/pill-model-v1.0.0.tar.gz` kèm `manifest.json` và mã `SHA-256` cho từng tệp.

## 4. Bước 2 — Tải lên & Xuất bản trên Web (Admin)

1. Đăng nhập Web bằng tài khoản `admin`, vào mục **Phiên bản AI** (`/model-releases`).
2. Chọn tệp `.tar.gz` vừa đóng gói, nhập ghi chú rồi bấm **Tải lên gói model** (backend tự kiểm tra cấu trúc gói và `SHA-256` từng tệp, lưu ở trạng thái *Bản nháp*).
3. Bấm **Xuất bản** để chuyển thành bản đang phát hành. Nếu cần hạ cấp toàn bộ máy Pi về bản cũ, chỉ cần bấm **Quay lại bản này** ở phiên bản cũ hơn.
4. Vào mục **Tài khoản**, tạo riêng **2 tài khoản dùng `X-API-Key`** để giới hạn quyền tối thiểu:
   - Vai trò `Thiết bị (Pi)` (`machine`) cho Raspberry Pi (chỉ ghi sự kiện đếm & tải OTA).
   - Vai trò `Máy train GPU` (`trainer`) cho máy chạy `train_worker.py` (chỉ nhận job train, tải dataset & nộp gói `.tar.gz`).

## 5. Bước 3 — Cài đặt 1 lần lên Raspberry Pi

Chép thư mục `device/` sang Raspberry Pi và chạy 1 lần duy nhất:

```bash
bash device/install_pi.sh
sudo nano /etc/pill-counter/device.env
```

Script tự cài thêm `/etc/tmpfiles.d/pill-counter.conf` để thư mục `/run/pill-counter` (trên `tmpfs`) luôn được tạo lại sau mỗi lần reboot Pi.

Điền địa chỉ Web Backend và API key vào `/etc/pill-counter/device.env`:

```env
# http:// chỉ dùng thử trong LAN; ra khỏi LAN/Internet BẮT BUỘC dùng https://
OTA_SERVER_URL=http://192.168.1.10:8000
OTA_MACHINE_API_KEY=<API key của tài khoản vai trò machine>
OTA_MODELS_DIR=/opt/pill-counter/models
OTA_BATCH_LOCK_FILE=/run/pill-counter/batch.running
OTA_AI_SERVICE=pill-ai.service
```

Kiểm tra nhật ký cập nhật:

```bash
journalctl -u pill-ota.service -f
```

Từ lúc này trở đi, `pill-ota.timer` tự chạy mỗi 2 phút:
1. Hỏi `GET /api/device/model/latest` bằng `X-API-Key`.
2. Nếu có bản mới hơn → tải vào `staging/`, kiểm `SHA-256`, giải nén vào `releases/v<version>/`.
3. Chạy `self_test.py` (kiểm tra đủ tệp, `SHA-256`, đọc thử `config.json` / `.onnx`). Lỗi thì hủy và báo `failed`.
4. Kiểm tra tệp khóa `OTA_BATCH_LOCK_FILE`: nếu máy đang chạy mẻ đếm thì **hoãn** đến khi mẻ kết thúc.
5. Đổi symlink `current` nguyên tử → `systemctl restart pill-ai.service` → chờ kiểm tra sống.
6. Nếu dịch vụ lỗi → **tự động rollback** về `previous` và báo `rolled_back` kèm lỗi lên Web Admin.

## 6. Chạy thử mô phỏng OTA ngay trên máy tính Windows (chưa cần Pi thật)

1. Chạy Web Backend ở `http://127.0.0.1:8000`, tải lên và **Xuất bản** gói demo `v1.0.0`.
2. Tạo tài khoản `machine` lấy `API_KEY`.
3. Chạy 1 chu kỳ giả lập trên máy tính (tắt `systemd`):

```bash
python device/ota_updater.py \
  --server-url http://127.0.0.1:8000 \
  --api-key "<API_KEY>" \
  --models-dir ./tmp-pi-models \
  --no-systemd --once
```

Kiểm tra trang **Phiên bản AI** trên Web — bảng *Trạng thái thiết bị Raspberry Pi* sẽ hiện ngay `v1.0.0` ở trạng thái **Đã áp dụng**.

## 7. Kết nối máy GPU huấn luyện tự động (mạng LAN hoặc test trên 1 máy)

Khi Web đặt trên một máy (ví dụ `192.168.1.20:8000` chạy với `--host 0.0.0.0 --port 8000`) và máy có GPU (RTX 3060) chạy `train_worker.py`:

1. Trên Web, đăng nhập `admin` → vào **Mẫu chuẩn**, thêm mẫu thuốc kèm **từ 2 ảnh trở lên**.
2. Ở mục **Gửi yêu cầu Train cho máy GPU**, nhập phiên bản mới (vd `1.1.0`) rồi bấm **Gửi lệnh Train**.
3. Trên máy GPU (hoặc trên chính máy bạn khi test với `127.0.0.1`), chạy `train_worker.py` với `API_KEY` của tài khoản vai trò **`Máy train GPU` (`trainer`)**:

```bash
# Test nhanh toàn bộ luồng (chế độ --demo):
python model/scripts/train_worker.py \
  --server-url http://127.0.0.1:8000 \
  --api-key "<TRAINER_API_KEY>" \
  --demo --once

# Chạy liên tục trên máy GPU qua mạng LAN (dùng script cầu nối thật):
python model/scripts/train_worker.py \
  --server-url http://192.168.1.20:8000 \
  --api-key "<TRAINER_API_KEY>" \
  --train-cmd "python model/scripts/run_train_and_export.py --weights-dir model/runs/exported_onnx"
```

4. Worker tự tải `dataset.zip`, huấn luyện, đóng gói `.tar.gz` và đẩy ngược về trang **Phiên bản AI** (trạng thái *Bản nháp*).
5. Admin mở **Phiên bản AI**, bấm **Xuất bản** → Raspberry Pi tự động tải về và áp dụng.

## 8. Giao ước tích hợp nhanh với nhánh Phần cứng (GPIO / Cảm biến / Động cơ)

Hai nhánh **AI + OTA** và **Phần cứng** tách biệt hoàn toàn — bên AI không can thiệp chân GPIO, bên phần cứng không cần sửa code OTA. Chỉ cần khớp đúng **3 điểm**:

1. **Đường dẫn đọc model cố định:** Dịch vụ chạy chính trên Pi đặt tên là `pill-ai.service` (`systemd`) và luôn nạp model từ `/opt/pill-counter/models/current/`. Khi có bản mới, `ota_updater.py` tự đổi symlink và `systemctl restart pill-ai.service`.
2. **Tệp khóa chống ngắt ngang mẻ đếm:**
   - Khi bắt đầu chạy mẻ (bật động cơ): tạo tệp rỗng `/run/pill-counter/batch.running`.
   - Khi tạm dừng hoặc kết thúc mẻ: xóa tệp `/run/pill-counter/batch.running`.
3. **Bảng hành động theo 5 nhãn AI & báo cáo về Web (`X-API-Key`):**

| Nhãn AI trả về | `release_allowed` | Hành động của Phần cứng (GPIO) | Gọi Web API |
|---|:--:|---|---|
| `ACCEPTED` | `true` | Gạt/mở cửa sang **ô thuốc Đạt** | `POST /api/batches/{id}/events` → khi cảm biến rơi kích hoạt, gọi `PATCH /api/batches/{id}/events/{event_id}/drop` (`{"drop_confirmed": true}`) |
| `DEFECTIVE` | `true` | Gạt sang **ô Loại (sứt/vỡ)** | Như trên (xác nhận đã rơi vào ô loại, không cộng vào số viên đạt) |
| `WRONG_DRUG` | `false` | **Không thả**, dừng động cơ + báo lỗi | `POST /api/batches/{id}/events` *(không gọi `/drop`)* |
| `MULTIPLE_PILLS` | `false` | **Không thả**, dừng động cơ + báo lỗi | `POST /api/batches/{id}/events` *(không gọi `/drop`)* |
| `EMPTY_FRAME` | `false` | Bỏ qua, chạy tiếp | Có thể bỏ qua hoặc gửi `POST /api/batches/{id}/events` |
