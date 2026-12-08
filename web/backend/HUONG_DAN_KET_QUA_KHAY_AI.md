# Kết quả AI theo khay (máy 2 khay)

Tài liệu này mô tả cách nâng cấp cơ sở dữ liệu và cách máy đếm (Pi, `hardware-pi4/stepper1_servo2_cam.py`)
gửi kết quả đếm theo từng khay. Máy có **2 khay**. API nhận nhãn AI cùng số lượng (kèm danh sách từng
viên nếu có); **backend** đối chiếu với mẫu thuốc đã chọn trong mẻ để phân loại **Đúng thuốc**,
**Sai thuốc** và **Viên bể**, rồi **lưu** kết luận vào DB (cột `correct` / `wrong` / `broken` của
`tray_results`, `verdict` của từng viên). Trang mẻ, thống kê, CSV và ThingsBoard chỉ đọc lại con số đã lưu.

## 1. Chạy migration

Từ thư mục `web/backend`, với môi trường ảo đã được tạo:

```powershell
.venv\Scripts\python.exe migrations\003_create_tray_results.py
```

Migration này tạo bảng `tray_results`. Mỗi mẻ có tối đa một snapshot mới nhất
cho mỗi khay 1 và 2. Có thể chạy lại lệnh an toàn vì bảng được tạo với
`CREATE TABLE IF NOT EXISTS`.

Các cột thêm sau (`objects_json`, `correct`, `wrong`, `broken`) **backend tự thêm lúc khởi động**
(`app/schema_upgrade.py`) và tính bù kết luận cho các khay đã có; không cần chạy lệnh tay
(`migrations/008_add_tray_result_objects.py` làm cùng việc nếu muốn chạy riêng).

Khởi động hoặc kiểm tra lại backend sau migration:

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## 2. Quy ước nhãn AI

Pipeline AI trả về số lượng theo từng nhãn nhận dạng. Nhãn thuốc đúng nên bằng
`recognition_label` của mẫu chuẩn trong mẻ; backend cũng chấp nhận trùng `code` hoặc `name`
của mẫu (so sánh bỏ dấu, không phân biệt hoa thường — `app/services/tray_verdict.py`).
Pi gộp viên model báo lỗi (`DEFECTIVE`) vào nhãn `broken`.

Các nhãn được backend hiểu là viên bể/lỗi gồm:

- `broken`
- `defective`
- `cracked`
- `vien be`
- `sut vo`
- `be vo`

Mọi nhãn còn lại không khớp mẫu chuẩn đều được hiển thị là **Sai thuốc**.
Nên cấu hình pipeline dùng cố định `broken` cho viên bể để tránh sai khác tên
nhãn giữa các phiên bản model.

Ví dụ, nếu mẫu chuẩn có `recognition_label = "drug_a"`, kết quả dưới đây có
2 viên đúng, 3 viên sai thuốc và 4 viên bể:

```json
[
  { "label": "drug_a", "count": 2 },
  { "label": "drug_b", "count": 3 },
  { "label": "broken", "count": 4 }
]
```

## 3. API cho pipeline AI

### Địa chỉ backend và API key cho Pi

Backend phải chạy với `--host 0.0.0.0` để nhận kết nối từ Pi cùng mạng.
Từ thư mục `web/backend`, chạy trên Linux:

```bash
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Trên Windows dùng `.venv/Scripts/python` thay cho `.venv/bin/python`.
Khi chạy thật, không thêm `--reload`. Xem thêm phần mạng LAN trong
[README của web](../README.md#cho-raspberry-pi-kết-nối-qua-mạng-lan).

Trên Pi, thay `http://localhost:8000` trong các ví dụ bên dưới bằng
`http://<IP-LAN-may-backend>:8000`, ví dụ `http://192.168.1.95:8000`.
`localhost` trên Pi trỏ về chính Pi; không dùng `0.0.0.0` làm địa chỉ gọi API.
Có thể kiểm tra kết nối bằng cách mở `/docs` ở địa chỉ backend từ Pi.

Để lấy `machine_api_key`, đăng nhập web bằng admin → **Tài khoản** → tạo tài
khoản với vai trò **Thiết bị — dùng API key**. Sao chép key hiện một lần và
lưu trong cấu hình riêng của chương trình AI trên Pi, không commit lên Git.
Gửi key trong header `X-API-Key` của mỗi request ghi kết quả. Nếu mất key,
admin chọn **Phát key mới**; key cũ hết hiệu lực.

### Ghi hoặc thay thế kết quả của một khay

```http
PUT /api/batches/{batch_id}/tray-results/{tray_number}
X-API-Key: <machine_api_key>
Content-Type: application/json
```

`tray_number` phải là `1` hoặc `2` (khác -> 422). Mẻ phải ở trạng thái `running`.
Tài khoản gọi API phải là `machine` (qua `X-API-Key`) hoặc `operator` (qua
access token). Gửi lại kết quả cho cùng một khay sẽ **thay thế** snapshot cũ,
không cộng dồn số lượng; điều này giúp AI retry request an toàn.

Body mẫu:

```json
{
  "counts": [
    { "label": "drug_a", "count": 2 },
    { "label": "drug_b", "count": 3 },
    { "label": "broken", "count": 4 }
  ],
  "image_path": "/images/batch-18/tray-1.jpg"
}
```

- `counts`: bắt buộc, là mảng gồm `{ "label": string, "count": integer > 0 }`. Mảng rỗng `[]` nghĩa là máy đã đếm và khay không có viên nào.
- `image_path`: tùy chọn; web dùng ảnh này ở phần ảnh theo khay.
- `objects`: tùy chọn, **danh sách từng viên** cho mục "Từng viên" và khung vẽ trên ảnh khay:
  `{ "id": int >= 1, "label": string|null, "confidence": 0-1|null, "defect": string|null, "p_defect": 0-1|null,
  "bbox": [x, y, rộng, cao]|null }`, `bbox` theo tỉ lệ 0-1 của ảnh chốt khay. Tối đa 500 viên.
  Viên có `bbox` sai thì web bỏ `bbox`, viên sai hẳn thì bỏ viên đó; **không** từ chối cả khay (số lượng vẫn lưu).
  Không gửi `objects` thì khay không có danh sách từng viên (gửi lại cũng thay luôn danh sách cũ).
  Trường `verdict` của từng viên do backend tự tính khi lưu (máy có gửi cũng bị tính lại).

Response (và mỗi phần tử của `GET`) có thêm `correct`, `wrong`, `broken`: số viên đúng thuốc / sai
thuốc / viên bể của khay, backend tính một lần khi nhận rồi lưu.

Ví dụ PowerShell:

```powershell
$headers = @{ "X-API-Key" = "<machine_api_key>" }
$body = @{
  counts = @(
    @{ label = "drug_a"; count = 2 },
    @{ label = "drug_b"; count = 3 },
    @{ label = "broken"; count = 4 }
  )
  image_path = "/images/batch-18/tray-1.jpg"
} | ConvertTo-Json -Depth 4

Invoke-RestMethod `
  -Method Put `
  -Uri "http://localhost:8000/api/batches/18/tray-results/1" `
  -Headers $headers `
  -ContentType "application/json" `
  -Body $body
```

### Đọc kết quả các khay

```http
GET /api/batches/{batch_id}/tray-results
Authorization: Bearer <access_token>
```

Response là danh sách snapshot đã có, sắp theo số khay, mỗi khay kèm `correct` / `wrong` / `broken`
đã lưu và `objects` (có `verdict`). Tổng cả mẻ có sẵn ở `GET /api/batches/{batch_id}` (trường `totals`).

## 4. Lệnh Git để tự commit

Từ thư mục gốc repository, kiểm tra thay đổi trước:

```powershell
git status
```

Các file mới có thể stage trực tiếp:

```powershell
git add web/backend/app/api/tray_results.py web/backend/app/models/tray_result.py web/backend/app/schemas/tray_result.py web/backend/migrations/003_create_tray_results.py web/backend/tests/test_tray_results.py web/backend/HUONG_DAN_KET_QUA_KHAY_AI.md
```

Các file dưới đây đang có thể chứa thay đổi khác chưa commit. Dùng chế độ chọn
từng hunk để chỉ stage phần kết quả AI theo khay:

```powershell
git add -p web/backend/app/api/__init__.py web/backend/app/models/__init__.py web/backend/app/models/batch.py web/frontend/src/lib/api.ts web/frontend/src/pages/BatchDetailPage.tsx web/frontend/src/styles/components.css
```

Xem lại phần đã stage rồi tự commit:

```powershell
git diff --cached
git commit -m "feat: show AI tray count summaries"
```

## 5. Ảnh mẫu và yêu cầu train lại toàn bộ dữ liệu

Khi thêm mẫu chuẩn từ giao diện, quản trị viên phải đính kèm ít nhất hai ảnh
JPG, PNG hoặc WebP (tối đa 10 MB mỗi ảnh). Ảnh được lưu ở
`data/target-images/<target_id>` và metadata nằm trong bảng `target_images`.

Với cơ sở dữ liệu đang có, chạy migration bổ sung:

```powershell
.venv\Scripts\python.exe migrations\004_create_target_images.py
```

Nút **Yêu cầu train lại toàn bộ dữ liệu** ở đầu trang Mẫu chuẩn không train
ngay trên web. Nó gửi email để người quản lý chủ động kiểm tra và chạy
pipeline train với toàn bộ ảnh mẫu đang lưu. Cấu hình SMTP trong `web/.env`:

```dotenv
WEB_SMTP_HOST=smtp.example.com
WEB_SMTP_PORT=587
WEB_SMTP_USERNAME=bot@example.com
WEB_SMTP_PASSWORD=<smtp-password>
WEB_SMTP_FROM=bot@example.com
WEB_SMTP_USE_TLS=true
```

Email người nhận lấy từ các tài khoản quản trị đang hoạt động. Mỗi quản trị
viên tự thêm email trong menu tài khoản ở góc phải trên. Nếu thiếu SMTP host,
địa chỉ gửi hoặc chưa có email quản trị, API trả lỗi cấu hình thay vì báo gửi
email thành công.


## Ảnh chốt kết quả khay

Sau khi gửi số lượng một khay, máy gửi ảnh nó đã dùng để đếm khay đó. `stepper1_servo2_cam.py`
gửi **ảnh gốc sạch** (thu nhỏ rộng 960 px, không vẽ khung); web tự vẽ khung từng viên từ `objects`.

```http
PUT /api/batches/{batch_id}/tray-results/{tray_number}/image
X-API-Key: <machine_api_key>
Content-Type: image/jpeg

<bytes của file JPEG>
```

- Body là file ảnh thô (JPEG hoặc PNG, tối đa 5 MB, đổi bằng `WEB_MAX_TRAY_IMAGE_BYTES`). Nội dung phải đúng định dạng khai báo.
- Phải gửi số lượng của khay trước (chưa có kết quả khay -> 404). Mẻ phải đang `running` hoặc đã `done`
  (gửi bổ sung ảnh bị lỗi lúc chạy, nút "Gửi lại ảnh"); mẻ chờ chạy / tạm dừng / huỷ -> 409.
- Gửi lại thì ảnh mới thay ảnh cũ. Gửi lại số lượng không kèm `image_path` thì ảnh vẫn giữ.
- Web lưu ảnh ở `data/tray-images/{batch_id}/` (không commit) và đặt `image_path` = `/api/batches/{batch_id}/tray-results/{tray_number}/image`.
- Xem ảnh: `GET` cùng đường dẫn, cần đăng nhập (admin, operator, viewer). Tài khoản máy chỉ gửi, không xem.

Mã lỗi: 401 sai key, 404 khay chưa có kết quả, 409 mẻ không chạy / không xong, 413 ảnh quá lớn, 415 không phải JPG/PNG, 422 nội dung không đúng định dạng hoặc số khay sai.
