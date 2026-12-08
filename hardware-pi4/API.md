# API của máy đếm (Raspberry Pi)

Tài liệu cho backend web (`web/backend/app`): cách ra lệnh cho máy đếm chạy một mẻ, và máy gửi kết quả lên như thế nào.

## Tổng quan

```
1. Người vận hành tạo mẻ trên web (chọn thuốc đúng), bấm Start  -> mẻ chuyển sang running
2. Backend gọi Pi:   POST http://<pi>:5000/api/start   {"batch_id": 18}
3. Pi chạy chu trình (lắc, chốt khay 1, đổi khay, đổ thuốc, chốt khay 2)
4. Khay nào chốt xong gửi ngay khay đó (luồng nền, máy chạy tiếp):
                     PUT  <web>/api/batches/18/tray-results/1          số lượng
                     PUT  <web>/api/batches/18/tray-results/1/image    ảnh chốt khay 1
                     ... rồi tương tự khay 2
5. Pi gửi xong cả 2 khay, không khay nào lỗi -> POST <web>/api/batches/18/finish  (web chuyển mẻ sang done)
6. Kết thúc / Huỷ mẻ trên web -> backend gọi Pi: POST http://<pi>:5000/api/stop {"batch_id": 18}
   (Máy chưa tạm dừng giữa chu trình được: web có nối máy thì không có nút Tạm dừng.)
```

- Địa chỉ Pi: `http://10.45.254.195:5000` (IP ZeroTier của Pi; trong cùng Wi-Fi có thể dùng IP LAN).
- Không cần khoá hay đăng nhập. Các API chỉ dùng được trong mạng ZeroTier riêng (máy mới phải được duyệt).
- Body và response đều là JSON. Mọi response có `ok` (true/false); lỗi có thêm `error` (tiếng Việt).
- Mẻ phải đang **running** trên web **trước** khi gọi `/api/start`: Pi gửi kết quả vào mẻ, web từ chối nếu mẻ không chạy.

## POST /api/start — chạy một mẻ

```http
POST /api/start
Content-Type: application/json

{ "batch_id": 18 }
```

| Mã | Khi nào | Body |
|---|---|---|
| `200` | Đã bắt đầu | `{"ok": true, "batch_id": 18, "status": {...}}` |
| `400` | Thiếu `batch_id` hoặc không phải số nguyên dương | `{"ok": false, "error": "..."}` |
| `409` | Máy đang chạy một mẻ khác (hoặc đang chạy thử) | `{"ok": false, "error": "Máy đang chạy mẻ 17", "status": {...}}` |

`200` chỉ có nghĩa là máy **đã nhận lệnh và bắt đầu chạy**. Một chu trình mất vài phút. Kết quả về web qua API tray-results (bên dưới), không qua response này.

## POST /api/stop — dừng mẻ

```http
POST /api/stop
Content-Type: application/json

{ "batch_id": 18 }
```

| Mã | Khi nào | Body |
|---|---|---|
| `200` | Đã dừng | `{"ok": true, "stopped": true, "batch_id": 18, "status": {...}}` |
| `200` | Máy không chạy mẻ nào (đã xong hoặc chưa chạy). Gọi lại nhiều lần vẫn an toàn | `{"ok": true, "stopped": false, "message": "...", "status": {...}}` |
| `400` | Thiếu hoặc sai `batch_id` | `{"ok": false, "error": "..."}` |
| `409` | Máy đang chạy **mẻ khác** -> không dừng (tránh lệnh của mẻ cũ dừng nhầm mẻ mới) | `{"ok": false, "error": "...", "status": {...}}` |

Khi dừng, động cơ lắc dừng ngay. Khay nào đã chốt trước đó thì kết quả đã được gửi; khay chưa chốt thì không gửi.

## POST /api/retry_image — gửi lại ảnh khay

Nút "Thử lại" trên trang mẻ (web gọi qua `POST /api/machine/retry-image`). Dùng khi ảnh khay gửi lỗi
cả 3 lần lúc chạy. Pi lấy ảnh trong bản dự phòng `results/` (vẫn còn sau khi Pi chạy lại chương trình)
và gửi lên web **1 lần**, trả lời ngay.

```http
POST /api/retry_image
Content-Type: application/json

{ "batch_id": 18, "tray": 1 }
```

| Mã | Khi nào |
|---|---|
| `200` | Đã gửi lại: `{"ok": true, "message": "đã gửi ảnh (115 KB)"}` |
| `400` | Thiếu / sai `batch_id`, hoặc `tray` không phải 1, 2 |
| `404` | Pi không còn ảnh khay đó của mẻ đó |
| `502` | Pi gửi lên web vẫn lỗi; lý do trong `error` |

Web nhận ảnh cho mẻ đang chạy **và mẻ đã xong** (mẻ thường đã tự kết thúc khi bấm thử lại), không nhận mẻ đã huỷ.

## POST /api/update_model — cập nhật model AI

Web gọi ngay sau khi admin xuất bản (hoặc quay lại) một bản model, gọi lại khi mẻ kết thúc nếu lúc xuất bản máy đang chạy mẻ, và tự gọi lại vài phút nếu máy đang cập nhật bản trước hoặc chưa kết nối được.

| Mã | Khi nào | Body |
|---|---|---|
| `202` | Đã bắt đầu cập nhật (chạy nền) | `{"ok": true, "message": "...", "status": {...}}` |
| `409` | Máy đang chạy mẻ (`reason: "batch"`), hoặc đang cập nhật (`reason: "updating"`) | `{"ok": false, "error": "Máy đang chạy mẻ 18", "reason": "batch", "status": {...}}` |

Pi chạy `sudo -n systemctl start pill-ota.service` (tải gói đang phát hành, kiểm SHA-256, self-test, đổi `/opt/pill-counter/models/current`), rồi nạp lại model. Trong lúc cập nhật, `/api/start` trả `409`. Kết quả xem ở trường `model` của `/api/status`:
`{"version": "2.1.0", "loaded_version": "2.1.0", "loaded": true, "updating": false, "last_ok": true, "last_msg": "Đã chuyển sang model v2.1.0 và nạp lại", "last_at": "10:02:11 08/12"}`.

`version` là bản `current` trên đĩa, `loaded_version` là bản chương trình đang nạp thật (`null`: chưa nạp hoặc đang dùng bundle chép tay), `loaded` cho biết đã nạp model vào bộ nhớ chưa (phân biệt hai trường hợp đó). Hai giá trị khác nhau chỉ trong lúc chờ lần predict tới nạp bản mới. Lần cập nhật bị hoãn vì có tệp khoá mẻ (mẻ khác, khoá cũ còn sót) có `last_ok: false` và `last_msg` bắt đầu bằng "Hoãn cập nhật". Nếu OTA quá thời gian chờ (`PILL_OTA_TIMEOUT_SECONDS`, mặc định 900), `updating` vẫn là `true` tới khi `pill-ota.service` dừng hẳn. OTA chậm nhưng đã đổi bản xong thì vẫn báo `last_ok: true`. Bản OTA không nạp được thì chương trình dùng bundle chép tay trong `hf-pill` (`loaded_version: null`) và không thử lại bản đó cho tới khi có bản mới.

## GET /api/status — trạng thái máy

```http
GET /api/status
```

```json
{
  "running": true,
  "batch_id": 18,
  "phase": "tray2",
  "step": "Khay 2: đợi khay yên 5s",
  "finish": null, "finish_msg": "",
  "progress": { "shake_s": 75, "tmin": 60, "still_s": 2.1, "need_still": 5, "temp_count": 4 },
  "error": null,
  "results": [
    { "tray": 1, "count": 12, "defective": 1,
      "counts": [ {"label": "modom's", "count": 11}, {"label": "broken", "count": 1} ],
      "web": "ok", "web_msg": "đã gửi" }
  ],
  "server": { "url": "http://10.45.254.19:8000", "has_key": true, "online": true,
              "error": null, "checked_at": "17:57:42" }
}
```

| Trường | Ý nghĩa |
|---|---|
| `running` | Máy đang chạy chu trình |
| `batch_id` | Mẻ đang (hoặc vừa) chạy. `null` = chạy thử từ giao diện của Pi, không gửi web |
| `phase` | Giai đoạn: `idle`, `prepare`, `tray1`, `move`, `tray2`, `finishing`, `done`, `aborted`, `error` |
| `step` | Bước hiện tại (để hiện cho người vận hành) |
| `progress` | Đã lắc / cần lắc tối thiểu, khay yên / cần yên (giây), số đếm tạm |
| `finish` | Báo web kết thúc mẻ: `null` chưa tới, `pending`, `ok`, `error`, `skip` (có khay gửi lỗi -> người vận hành tự bấm Kết thúc); lý do ở `finish_msg` |
| `error` | Lỗi làm chu trình dừng, nếu có |
| `results[].web` | Trạng thái gửi khay đó lên web: `pending` đang gửi, `ok` đã gửi, `error` gửi lỗi (xem `web_msg`), `skip` không gửi (chạy thử) |
| `server` | Pi có kết nối được backend không (Pi tự kiểm tra `/api/health` mỗi 30 giây) |

## GET /api/config, PUT /api/config/<nhóm> — cấu hình cho trang «Cấu hình máy»

Web quản lý (chỉ admin) đọc và sửa `hardware.json`, `process.json`, `camera.json` qua hai API này.

```http
GET /api/config
```

Trả `sections`: mỗi nhóm (`hardware`, `process`, `camera`) có `values` (đang lưu trong file), `defaults`, và
`fields` — mô tả từng ô nhập (`key`, `label`, `kind`, `min`, `max`, `step`, `unit`, `group`,
`nullable`, `hint`; ô kiểu `choice` có thêm `options`). Web vẽ form theo `fields`, nên nhãn và giới hạn chỉ có một bản, ở
[config.py](config.py). `restart_required: true` nghĩa là `hardware.json` đã lưu khác với cấu hình
chương trình đang dùng.

```http
PUT /api/config/hardware
Content-Type: application/json

{ "values": { "servo_pin": 12, "max_rpm": 14 } }     hoặc     { "reset": true }
```

| Mã | Khi nào | Body |
|---|---|---|
| `200` | Đã lưu | như `GET /api/config` |
| `400` | Có giá trị sai. **Không ghi gì cả**, và không tự kéo giá trị về giới hạn | `{"ok": false, "error": "Nhãn: lý do; ...", "errors": {"servo_pin": "phải từ 2 đến 27"}}` |
| `404` | Nhóm không phải `hardware` / `process` / `camera` | `{"ok": false, "error": "..."}` |
| `409` | Chu trình đang chạy, hoặc camera không nhận giá trị (vd đang quay video) | `{"ok": false, "error": "..."}` |

- Chỉ cần gửi các khoá muốn đổi. Ràng buộc giữa các khoá (chân servo không trùng chân động cơ bước,
  `default_rpm` ≤ `max_rpm`, xung 0° < xung 180°) được kiểm tra trên cấu hình sau khi gộp.
- `process`: có hiệu lực ngay cho chu trình kế tiếp. `hardware`: chỉ ghi file, **phải chạy lại
  chương trình** (chân GPIO và PWM được cấp lúc khởi động).
- Nhóm `hardware` tuỳ bản chương trình. Bản `stepper1_servo2_cam.py` (1 động cơ bước + 2 servo, bản máy
  đang dùng) mô tả bằng `config.SERVO2_HARDWARE_FIELDS`: chân động cơ 1 (`servo2_stepper1_pins`, gửi dạng
  `{"1": [4 chân]}`, ô `pins` có `motors: ["1"]`), chân / góc / tốc độ servo 2; không có `stepper_pins`.
  Bản `stepper2_servo1_cam.py` dùng `config.HARDWARE_FIELDS`.
- `camera`: có hiệu lực ngay (đổi khung / zoom / tương phản / độ đậm màu thì Pi bỏ ảnh mốc màu, cần khoá
  lại bằng giấy trắng thì mới tự bù màu được).
- Như các API khác của Pi, hai API này không có khoá: chỉ dùng trong mạng ZeroTier riêng.

## GET /api/camera/preview.jpg — ảnh xem trước camera

Ảnh JPEG khung hình mới nhất, thu nhỏ còn rộng 720 px. Pi **chỉ nén ảnh khi được hỏi**, không tự gửi đi
đâu. Web hỏi qua `GET /api/machine/camera-preview` (admin, người vận hành), và chỉ hỏi khi có người đang
nhìn ảnh: trang Cấu hình máy (nhóm Camera) và nút «Xem camera» ở trang mẻ.

| Tham số | Ý nghĩa |
|---|---|
| `overlay=1` | Vẽ thêm khung / nhãn của lần predict gần nhất và dòng trạng thái (chữ không dấu). Không chạy model thêm. Khi chu trình đang chạy: vẽ kết quả của khay đang đếm, lúc chuẩn bị / chuyển khay thì không vẽ khung |

| Mã | Khi nào |
|---|---|
| `200` | `image/jpeg`, `Cache-Control: no-store` |
| `503` | Camera chưa có ảnh |

## Kết quả Pi gửi lên web

Pi gọi API sẵn có của web (xem `web/backend/HUONG_DAN_KET_QUA_KHAY_AI.md`), với `X-API-Key` của tài khoản máy:

```http
PUT /api/batches/{batch_id}/tray-results/{tray}
X-API-Key: <machine_api_key>

{ "counts": [ {"label": "0.pracetam800", "count": 12},
              {"label": "modom's", "count": 1},
              {"label": "broken", "count": 2} ] }
```

- Máy có **2 khay**: khay 1 (viên lọt qua khi lắc) và khay 2 (phần thuốc còn lại đổ xuống). Khay 3 không dùng.
- Mỗi nhãn là tên loại thuốc model nhận diện. `recognition_label` của thuốc mẫu trên web phải **ghi đúng y hệt**:
  `0.pracetam800`, `1.haxium40`, `2.betahistin24at`, `3.neuropyl800`, `modom's`.
- Viên model đánh giá là lỗi được gộp vào nhãn **`broken`** (không tính vào nhãn thuốc).
- Chỉ gửi nhãn có số lượng > 0. Khay không có viên nào vẫn gửi, với `"counts": []` (web hiện khay 0 viên).
- Kèm theo `objects`: **danh sách từng viên** (mục "Từng viên" trên trang mẻ), chỉ `stepper1_servo2_cam.py` gửi:
  ```json
  "objects": [ {"id": 1, "label": "0.pracetam800", "confidence": 0.99, "defect": "NORMAL",
                "p_defect": 0.01, "bbox": [0.34, 0.33, 0.34, 0.45]} ]
  ```
  `bbox` = `[x, y, rộng, cao]` theo **tỉ lệ 0-1 của ảnh chốt khay gửi lên** (= ảnh gốc thu nhỏ, cùng tỉ lệ),
  để web tự vẽ khung và cắt đúng từng viên.
  Thiếu thì `null`. Viên / khung không hợp lệ thì web bỏ viên / bỏ khung, **không** từ chối cả khay (số lượng vẫn lưu).
  Bản Pi cũ không gửi `objects` vẫn chạy bình thường.
- Gửi số lượng thành công thì gửi tiếp **ảnh chốt khay**. `stepper1_servo2_cam.py` gửi **ảnh gốc sạch**
  (thu nhỏ rộng 960 px, không vẽ gì; web tự vẽ khung từ `objects`), lưu thêm `results/<tên>_raw.jpg` cho nút "Thử lại".
  Ảnh đã vẽ khung vẫn lưu `results/<tên>.jpg` và hiện trên trang của Pi. Không có ảnh gốc thì gửi ảnh đã vẽ như cũ:
  `PUT /api/batches/{batch_id}/tray-results/{tray}/image`, body là file JPEG thô, `Content-Type: image/jpeg`,
  cùng `X-API-Key`. Web lưu ảnh và đặt `image_path` của khay. Ảnh lỗi không ảnh hưởng số lượng đã gửi.
  Trạng thái gửi ảnh: `results[].image` (`pending`, `ok`, `error`, `skip`) và `results[].image_msg`.
- Bản dự phòng (JSON + ảnh) vẫn luôn lưu trên Pi trong `results/`.
- Lỗi mạng hoặc server lỗi 5xx: Pi thử lại 3 lần (sau 2, 5, 10 giây). Gửi lại an toàn vì web thay thế kết quả cũ.
- Lỗi 401 / 404 / 409 từ web: Pi không thử lại, ghi lỗi vào `results[].web_msg`.
- Xong chu trình: Pi đợi gửi xong các khay. Không khay nào lỗi thì gọi `POST /api/batches/{batch_id}/finish`
  (cùng `X-API-Key`). Web chỉ kết thúc mẻ đang running; người vận hành đã Kết thúc / Huỷ trước thì web trả 409.

## Ví dụ gọi từ backend (Python, httpx)

```python
import httpx

PI_URL = "http://10.45.254.195:5000"   # nên để trong web/.env

def start_machine(batch_id: int) -> None:
    r = httpx.post(f"{PI_URL}/api/start", json={"batch_id": batch_id}, timeout=5)
    if r.status_code != 200:
        raise RuntimeError(r.json().get("error", r.text))

def stop_machine(batch_id: int) -> None:
    httpx.post(f"{PI_URL}/api/stop", json={"batch_id": batch_id}, timeout=5)
```

Thử bằng curl:

```bash
curl http://10.45.254.195:5000/api/status
curl -X POST -H 'Content-Type: application/json' -d '{"batch_id": 18}' http://10.45.254.195:5000/api/start
curl -X POST -H 'Content-Type: application/json' -d '{"batch_id": 18}' http://10.45.254.195:5000/api/stop
```
