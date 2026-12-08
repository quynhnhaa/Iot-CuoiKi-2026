# Cập nhật model AI từ xa (OTA) cho Raspberry Pi

Thư mục `device/` chạy trên Raspberry Pi: tải gói model đang phát hành từ web, kiểm tra rồi đổi model
cho chương trình máy đếm (`hardware-pi4/stepper1_servo2_cam.py`) mà không cần SSH.

| File | Việc |
|---|---|
| [`ota_updater.py`](ota_updater.py) | Một lần cập nhật (`--once`): hỏi bản đang phát hành, tải, kiểm SHA-256, giải nén, self-test, đổi symlink `current`, báo trạng thái về web |
| [`self_test.py`](self_test.py) | Kiểm thử gói trước khi dùng: đủ tệp, SHA-256 từng tệp, nạp được model (NCNN / ONNX), smoke test suy luận |
| [`install_pi.sh`](install_pi.sh) | Cài một lần: chép mã, tạo `device.env`, unit systemd, thư mục khoá mẻ, quyền `sudo` cho đúng một lệnh |
| [`systemd/pill-ota.service`](systemd/pill-ota.service), [`pill-ota.timer`](systemd/pill-ota.timer) | Chạy `ota_updater.py --once`; timer chạy một lần 90 s sau khi Pi khởi động |
| [`device.env.example`](device.env.example) | Mẫu `/etc/pill-counter/device.env` |

**An toàn khi đổi model** (đúng như code hiện tại):

- Bản mới chỉ được dùng khi **qua self-test** (thư mục riêng `releases/v<version>/`, chưa đụng tới bản đang chạy).
- Đổi model là **đổi symlink `current` một bước** (bản cũ giữ ở `previous`), không ghi đè tệp đang dùng.
- **Không đổi model giữa mẻ**: chương trình máy đếm giữ tệp khoá mẻ; OTA thấy khoá thì hoãn.
- Sau khi đổi, nếu chương trình máy đếm **không nạp được** bản mới, nó dùng bundle chép tay trong
  `hardware-pi4/hf-pill/pill-ai-pi4-ncnn/` và không thử lại bản đó (xem `model` trong `/api/status` của Pi).
- `ota_updater.py` có tự **rollback** về `previous` khi khởi động lại service AI thất bại, nhưng chỉ khi có
  `OTA_AI_SERVICE`. `install_pi.sh` để trống biến này (chương trình máy đếm tự nạp lại model, không có service
  AI riêng), nên ở cách cài hiện tại **không có rollback tự động**; quay lại bản cũ bằng nút
  **Quay lại bản này** trên web (xuất bản lại bản lưu trữ).
- **Lưu ý khi chạy tay:** thiếu hẳn biến `OTA_AI_SERVICE` (vd chạy `ota_updater.py --once` không qua
  `pill-ota.service`, không nạp `device.env`) thì mặc định là `pill-ai.service`. Service này đã bị `install_pi.sh` gỡ,
  nên restart lỗi → bản mới bị rollback và cách ly. Chạy tay thì thêm `--service-name ''` hoặc `--no-systemd`.

## 1. Phân bổ thư mục khi triển khai

| Thư mục | Nơi chạy | Vai trò |
|---|---|---|
| `web/` | Server / Laptop | Giao diện quản lý + API OTA + lưu gói `.tar.gz`; gọi Pi khi xuất bản. |
| `model/` | Máy Train GPU | Code train, đánh giá, đóng gói (`train_worker.py`, `package_model_bundle.py`). |
| `data/` | Server / Máy Train | Dữ liệu train và ảnh mẫu tải lên. |
| `device/` | **Raspberry Pi** | Cập nhật model (tài liệu này). |
| `hardware-pi4/` | **Raspberry Pi** | Chương trình máy đếm `stepper1_servo2_cam.py` (động cơ, camera, predict, gửi kết quả). |

## 2. Cấu trúc trên Raspberry Pi

```text
/opt/pill-counter/
├── device/                          # mã nguồn chép từ device/ của repo
└── models/
    ├── releases/
    │   ├── v1.0.0/                  # bản cũ (giữ tối đa 3 bản, --keep-releases)
    │   └── v1.1.0/                  # bản mới; tệp trùng SHA-256 với bản cũ là hard link
    ├── current -> releases/v1.1.0   # bản đang dùng (chương trình máy đếm đọc ở đây)
    ├── previous -> releases/v1.0.0  # bản trước đó
    ├── current.txt                  # số phiên bản đang dùng (dự phòng khi symlink hỏng)
    ├── previous.txt                 # bản trước, chỉ ghi khi không có symlink current (vd Windows)
    ├── last-ota.json                # kết quả lần chạy gần nhất (vd "deferred" khi hoãn vì đang chạy mẻ)
    ├── .ota.lock                    # khoá: mỗi lúc chỉ một lần OTA
    └── staging/                     # tải tạm + tệp đánh dấu theo phiên bản:
                                     #   v<ver>.extracted / .verified  (đã giải nén / đã qua self-test)
                                     #   v<ver>.sha_failures / .selftest_failures  (đếm lỗi liên tiếp)
                                     #   v<ver>.failed  (đã cách ly: bỏ qua đúng SHA-256 này)
/run/pill-counter/batch.running      # khoá mẻ do chương trình máy đếm ghi khi đang chạy mẻ
/etc/pill-counter/device.env         # địa chỉ web, API key (chmod 600)
```

Chương trình máy đếm đọc model từ `/opt/pill-counter/models/current/`; chưa có bản OTA nào thì dùng bundle
chép tay trong `hardware-pi4/hf-pill/pill-ai-pi4-ncnn/`.

Mỗi bản là một thư mục đầy đủ trong `releases/`, nhưng tệp có cùng SHA-256 với bản cũ (detector, defect) được
**dùng chung bằng hard link**: thêm một bản chỉ tốn phần nhận diện (~20 MB) thay vì cả gói (~60 MB). Chỉ liên kết
khi SHA-256 của cả tệp cũ lẫn tệp mới được tính lại và khớp. Xoá bản cũ không ảnh hưởng bản khác: giữ
`--keep-releases` (mặc định 3) bản mới nhất theo thời điểm sửa, luôn giữ bản đang dùng và `previous` (nên có thể
còn hơn 3 bản).

## 3. Bước 1 — Đánh giá & Đóng gói model (trên Máy Train)

Sau khi train lại mô hình **Recognition (FGVC-PIM)** trên tập thuốc cũ + thuốc mới (giữ cố định trọng số **Detector** và **Defect** trong cùng thư mục xuất), đảm bảo `config.json` trong thư mục xuất khai báo tường minh giao ước các tệp trọng số, thứ tự nhãn đầu ra `recognition.class_names` (khớp đúng chỉ số `0..N-1`) và `recognition.input_size` (khi dùng `run_train_and_export.py`, script sẽ tự ghi khối này qua các cờ `--recognition-file`, `--detector-file`, `--defect-file`, `--class-order`, `--input-size`):

```json
{
  "schema_version": 1,
  "version": "1.0.0",
  "bundle_kind": "production",
  "recognition": {
    "file": "recognition.onnx",
    "class_names": ["64", "91"],
    "input_size": [320, 320]
  },
  "detector": { "file": "detector.onnx" },
  "defect": { "file": "defect.onnx" }
}
```

Sau đó chạy bước đánh giá để sinh `evaluation.json`, sinh `smoke_tests.json` (có đối chiếu nhãn thật) rồi đóng gói `.tar.gz`:

```bash
# 1. Đánh giá mô hình Recognition trên tập kiểm thử CỐ ĐỊNH (tách khỏi tập train, gồm thuốc cũ + mới)
#    và kiểm tra SHA-256 / tương thích Detector, Defect (và Verifier nếu có):
python model/scripts/evaluate_recognition_bundle.py \
  --export-dir model/runs/export_v1 \
  --predictions model/runs/export_v1/eval_predictions.csv \
  --eval-dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv \
  --dataset-id vaipe_golden_val \
  --targets 64,91

# 2. Tự động sinh smoke/*.npy và smoke_tests.json từ model ONNX + ảnh mẫu thật
#    (đọc recognition.file, recognition.class_names, recognition.input_size từ config.json;
#    bước sinh sẽ fail ngay nếu model dự đoán lệch nhãn thật):
python model/scripts/generate_onnx_smoke_tests.py \
  --export-dir model/runs/export_v1 \
  --dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv \
  --num-samples 2

# 3. Đóng gói kèm evaluation.json và smoke_tests.json (tự động nhúng vào manifest.json):
python model/scripts/package_model_bundle.py \
  --version 1.0.0 \
  --input-dir model/runs/export_v1 \
  --eval-report model/runs/export_v1/evaluation.json \
  --smoke-tests model/runs/export_v1/smoke_tests.json \
  --targets 64,91 \
  --notes "Cập nhật mẫu thuốc mới"
```

Cấu trúc chuẩn của tệp `smoke_tests.json` (do `generate_onnx_smoke_tests.py` tự sinh, hoặc có thể tự biên soạn):

```json
[
  {
    "model": "recognition.onnx",
    "input": "smoke/recognition_sample_0.npy",
    "expected_shape": [1, 7],
    "expected_class_index": 0,
    "expected_label": "64"
  }
]
```

Trong đó `model` bắt buộc là tệp `.onnx` nằm trong gói, `input` là tệp tensor `.npy` (`float32`, shape `[1, 3, H, W]`, tiền xử lý dùng chung từ `model/src/recognition/preprocess.py`), `expected_shape` là kích thước tensor đầu ra chính và `expected_class_index` là chỉ số lớp tương ứng với **nhãn thật** (`expected_label`, đã được xác minh khớp dự đoán của model lúc đóng gói và sẽ được `device/self_test.py` kiểm lại trên Raspberry Pi trước khi đổi symlink).

Nếu muốn tạo nhanh gói mẫu (`--demo`) để kiểm thử đường truyền OTA trong mạng LAN cô lập trước khi có trọng số thật:

```bash
python model/scripts/package_model_bundle.py --version 1.0.0 --demo
```

> **Lưu ý về Publish Quality Gate cho gói Demo:** Mặc định backend chặn xuất bản gói `demo` (`WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=false`). Chỉ khi test luồng LAN cô lập mới đặt `WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true` trong `web/.env` và khởi động lại backend.

Tệp đầu ra mặc định nằm tại `model/runs/bundles/pill-model-v1.0.0.tar.gz` kèm `manifest.json` (`bundle_kind`, `evaluation`, và mã `SHA-256` từng tệp).

## 4. Bước 2 — Tải lên & Xuất bản trên Web (Admin)

1. Đăng nhập Web bằng tài khoản `admin`, vào mục **Phiên bản AI** (`/model-releases`).
2. Bấm **Mở tải lên thủ công** ở khung *Tải lên gói .tar.gz thủ công* (gói do máy GPU train tự gửi về thì bỏ qua bước này), chọn tệp `.tar.gz` vừa đóng gói, nhập ghi chú rồi bấm tải lên (backend tự kiểm tra cấu trúc gói, `SHA-256` từng tệp và định dạng `manifest.evaluation`, lưu ở trạng thái *Bản nháp*).
3. Kiểm tra cột **Cổng chất lượng (Publish Quality Gate)** — nút **Xuất bản** chỉ mở khi gói đạt đủ điều kiện (có thể cấu hình ngưỡng qua `web/.env`):
   - Không phải gói `demo` (trừ khi bật `WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true` để test LAN cô lập).
   - Có báo cáo đánh giá Recognition trên cả lớp thuốc cũ & mới: chỉ **chặn** khi `Accuracy < 0.80` (model hỏng). Dưới mức khuyến nghị (`Accuracy 0.95`, `Macro F1 0.93`, `F1 mỗi lớp 0.75`) hoặc tập đánh giá < 30 mẫu thì chỉ **cảnh báo** trên trang Phát hành model; admin xem metric rồi tự quyết định Publish.
   - Khi so sánh trên cùng tập kiểm thử cố định (`dataset_fingerprint`, tính từ `--eval-dataset-manifest` tách riêng khỏi tập train) với bản đang chạy: `Macro F1` không tụt quá `0.5` điểm phần trăm (`WEB_QUALITY_GATE_MAX_MACRO_F1_DROP=0.005`); nếu khác tập kiểm thử sẽ hiện cảnh báo và không tính delta trực tiếp.
   - Có ít nhất 1 ca `smoke_tests` hợp lệ (`model` đuôi `.onnx` + `input` đuôi `.npy` có trong gói, cấu hình `WEB_QUALITY_GATE_REQUIRE_SMOKE_TESTS=true`) để `self_test.py` trên Raspberry Pi xác minh suy luận trước khi đổi symlink.
   - Mô hình cố định Detector/Defect khớp `SHA-256` & tương thích; nếu có Verifier thì phải khớp `SHA-256` với Recognition mới, khớp số lớp và có kết quả đánh giá sau cập nhật.
   - **Giới hạn tin cậy hiện tại:** các chỉ số trong `manifest.evaluation` do máy GPU worker (`trainer`) tự khai báo — cổng hiện tại chặn hiệu quả sai sót trung thực và lỗi tương thích; việc đối chiếu/đánh giá độc lập phía server (chống số liệu bị giả mạo) là bước nâng cấp tiếp theo.
   - Bấm **Xuất bản** (phục vụ thử nghiệm đồ án — cơ chế khóa cấp phát thuốc thực tế trong `decision_simulator.py` vẫn giữ nguyên). Khi cần hạ cấp khẩn cấp về bản đã từng xuất bản (`archived`), bấm **Quay lại bản này** — cổng chất lượng chỉ chặn đường đi lên (`draft → published`), không chặn rollback về bản `archived` (chỉ kiểm tra toàn vẹn tệp & `SHA-256`).
4. Vào mục **Tài khoản**, tạo riêng **2 tài khoản dùng `X-API-Key`** để giới hạn quyền tối thiểu:
   - Vai trò `Thiết bị (Pi)` (`machine`) cho Raspberry Pi (gửi kết quả khay, báo xong mẻ, tải OTA và báo trạng thái OTA). Dùng cùng một key cho `hardware-pi4/.env` (`WEB_API_KEY`) và `device.env` (`OTA_MACHINE_API_KEY`).
   - Vai trò `Máy train GPU` (`trainer`) cho máy chạy `train_worker.py` (chỉ nhận job train, tải dataset & nộp gói `.tar.gz`).

## 5. Bước 3 — Cài đặt 1 lần lên Raspberry Pi

Cài chương trình máy đếm trước (venv `hardware-pi4/.venv` có `ncnn`, xem [`hardware-pi4/README.md`](../hardware-pi4/README.md)),
rồi chạy **bằng user chạy chương trình máy đếm** (không phải root):

```bash
bash device/install_pi.sh
sudo nano /etc/pill-counter/device.env
```

`install_pi.sh` làm:

1. Chép `device/` vào `/opt/pill-counter/device/`, tạo `/opt/pill-counter/models/releases/`.
2. Tạo `/etc/pill-counter/device.env` từ mẫu (nếu chưa có), `chmod 600`.
3. Cài `pill-ota.service` + `pill-ota.timer` và bật timer (OTA một lần 90 s sau khi khởi động, để bắt kịp bản
   xuất bản lúc Pi tắt).
4. Tạo `/etc/tmpfiles.d/pill-counter.conf` để `/run/pill-counter` (tmpfs) có lại sau mỗi lần khởi động, cho
   nhóm của user ghi được tệp khoá mẻ.
5. Cho user đó `sudo` **đúng một lệnh** `systemctl start pill-ota.service` (`/etc/sudoers.d/pill-counter-ota`),
   để chương trình máy đếm gọi OTA khi web yêu cầu.
6. Đặt `OTA_AI_SERVICE=` (trống); gỡ `pill-ai.service` cũ nếu còn. Thêm `OTA_SELF_TEST_PYTHON=<repo>/hardware-pi4/.venv/bin/python`
   (python có `ncnn` để self-test) **chỉ khi** venv đó đã có và `device.env` chưa có dòng này; chưa có venv thì chỉ in
   cảnh báo — phải tự đặt sau, nếu không self-test chạy bằng `/usr/bin/python3` (thiếu `ncnn`), lỗi môi trường và sau
   3 lần thì bản đó bị cách ly.

`pill-ota.service` chạy bằng root, `TimeoutStartSec=600`, chỉ ghi được `/opt/pill-counter/models` và `/run/pill-counter`
(`ProtectHome=read-only`: python self-test trong `/home` chỉ cần đọc). Chương trình máy đếm chờ lệnh OTA tối đa
`PILL_OTA_TIMEOUT_SECONDS` (mặc định 900 s).

Điền địa chỉ web và API key vào `/etc/pill-counter/device.env`:

```env
# http:// chỉ dùng thử trong LAN; ra khỏi LAN/Internet BẮT BUỘC dùng https://
OTA_SERVER_URL=http://192.168.1.10:8000
OTA_MACHINE_API_KEY=<API key của tài khoản vai trò machine>
OTA_MODELS_DIR=/opt/pill-counter/models
OTA_BATCH_LOCK_FILE=/run/pill-counter/batch.running
OTA_AI_SERVICE=
OTA_SELF_TEST_PYTHON=/home/pi/CuoiKi-IoT/hardware-pi4/.venv/bin/python
```

Xem nhật ký: `journalctl -u pill-ota.service -f`. Chạy chương trình máy đếm: `cd hardware-pi4 && python3 stepper1_servo2_cam.py`
(chương trình riêng, không phải service của `install_pi.sh`).

### Luồng một lần cập nhật

**Web chủ động báo Pi**, Pi không hỏi server định kỳ. Web chỉ gọi Pi khi `WEB_MACHINE_URL=http://<ip-pi>:5000`
được đặt trong `web/.env`; để trống thì Xuất bản không đẩy xuống Pi (chỉ còn lần OTA lúc Pi khởi động).

1. Admin bấm **Xuất bản** / **Quay lại bản này** (hoặc **Cập nhật lại máy**) → web gọi
   `POST http://<pi>:5000/api/update_model`. Pi bận (đang chạy mẻ `reason: batch` hoặc đang cập nhật `reason: updating`)
   hoặc không kết nối được → web tự gọi lại ở nền mỗi 15 s, tối đa ~10 phút. Ngoài ra khi mẻ chuyển Xong / Huỷ mà
   máy chưa chạy bản đang phát hành, web gọi thêm (6 lần × 10 s). Pi đã nhận lệnh (`202`) thì web không gọi lại nữa,
   kể cả khi OTA sau đó lỗi.
2. Pi rảnh → trả `202`, chạy nền `sudo -n systemctl start pill-ota.service` (lệnh trong `PILL_OTA_COMMAND` của
   chương trình máy đếm). Trong lúc này Pi từ chối bắt đầu mẻ mới.
3. `ota_updater.py --once` (giữ `.ota.lock`):

| Bước | Việc | Báo web (`POST /api/device/model/report`) |
|---|---|---|
| a | `GET /api/device/model/latest`. Server trả 404 (chưa có bản xuất bản) → thoát. Trùng bản đang dùng → thoát. Lỗi mạng / HTTP khác → thoát mã ≠ 0, không báo được web. | `applied` (khi trùng) |
| b | SHA-256 của bản này đã bị cách ly (`.failed`) → bỏ qua (thoát mã 0, máy đếm sẽ báo "Không có bản mới"). | — |
| c | Đang có khoá mẻ → hoãn, ghi `last-ota.json` = `deferred`. | `idle` |
| d | Tải gói vào `staging/`, so SHA-256 với server (sai → thử lại chu kỳ sau; sai 3 lần liên tiếp → cách ly). Thư mục `releases/v<ver>/` đã giải nén và kiểm SHA ở chu kỳ trước thì dùng lại, không tải lại. | `downloading` → `verifying` (dùng lại: chỉ `verifying`) |
| e | Giải nén an toàn vào `releases/v<ver>/`, hard link tệp trùng với bản cũ, chạy `self_test.py` (python `OTA_SELF_TEST_PYTHON`). | `verifying` |
| f | Kiểm lại khoá mẻ, rồi giữ flock `<khoá mẻ>.ota-gate` (máy đếm giữ flock này suốt mẻ) và kiểm thêm lần nữa ngay trước khi đổi; có mẻ thì hoãn như bước c. Máy đếm bắt đầu mẻ đúng lúc này thì phải chờ OTA đổi xong. | `idle` |
| g | Đổi `current` → bản mới, `previous` → bản cũ, ghi `current.txt`. Có `OTA_AI_SERVICE` thì restart + kiểm tra service; lỗi thì rollback về `previous`, cách ly bản mới (`.failed`) và xoá thư mục của nó; bản cài đầu tiên (chưa có bản cũ) thì xoá `current`. | `rolled_back` / `failed` nếu lỗi |
| h | Xoá **toàn bộ** `staging/` (kể cả tệp cách ly `.failed` và bộ đếm lỗi của các bản khác), xoá bản cũ quá `--keep-releases`. | `applied` |

   Lỗi ở d–e: báo `failed` kèm lý do. Gói hỏng xác định (tar / manifest sai, self-test mã thoát `10`) → cách ly
   ngay vào `staging/v<ver>.failed`. Lỗi tạm thời ở self-test (quá 120 s khi Pi bận, hoặc thoát mã khác 0 và khác 10, vd mã 1 = thiếu thư viện) → giữ thư mục đã giải nén để
   chu kỳ sau chỉ chạy lại self-test; lỗi 3 chu kỳ liên tiếp → cách ly. Lỗi mạng / đĩa trước khi giải nén không
   cách ly.

4. Chương trình máy đếm (`hardware-pi4/model_update.py`) chờ OTA chạy xong rồi so `current` trước/sau:
   đổi → nạp lại model (lần predict tới dùng bản mới); không đổi → "Không có bản mới"; khoá mẻ làm hoãn → "Hoãn
   cập nhật"; OTA thoát mã ≠ 0 → "OTA lỗi (mã …)" kèm dòng log cuối. Bản đã bị cách ly cũng hiện "Không có bản
   mới": xem `journalctl -u pill-ota.service`, chạy `--clear-failed` nếu cần. Kết quả nằm ở `model` trong
   `GET <pi>:5000/api/status` (`version`, `updating`, `loaded`, `loaded_version`, `last_ok`, `last_msg`, `last_at`);
   web hiện ở khung **Máy đếm báo trực tiếp** trang Phiên bản AI.
5. Trước mỗi lần predict và lúc bắt đầu mẻ, chương trình máy đếm cũng so model đang nạp với `current`, nên bản
   do OTA lúc khởi động (timer) đổi cũng được nạp.
6. Pi tắt hoặc mất mạng lâu hơn ~10 phút sau khi xuất bản → bấm **Cập nhật lại máy** trên web, hoặc khởi động
   lại Pi (timer tự lấy bản đang phát hành).

Muốn thử lại đúng gói đã bị cách ly (vd vừa cài thêm thư viện cho self-test):

```bash
sudo python3 /opt/pill-counter/device/ota_updater.py --models-dir /opt/pill-counter/models --clear-failed
```

## 6. Chạy thử mô phỏng OTA ngay trên máy tính Windows (chưa cần Pi thật)

1. Nếu dùng gói `--demo` để test đường truyền cục bộ, thêm `WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true` vào `web/.env` (nhớ tắt lại về `false` sau khi test). Chạy Web Backend ở `http://127.0.0.1:8000`, tải lên gói `v1.0.0` và bấm **Xuất bản**.
2. Tạo tài khoản `machine` lấy `API_KEY`.
3. Chạy 1 chu kỳ giả lập trên máy tính (tắt `systemd`):

```bash
python device/ota_updater.py \
  --server-url http://127.0.0.1:8000 \
  --api-key "<API_KEY>" \
  --models-dir ./tmp-pi-models \
  --no-systemd --once
```

Kiểm tra trang **Phiên bản AI** trên Web — bảng *Trạng thái cập nhật của Raspberry Pi* sẽ hiện `v1.0.0` ở trạng thái **Đã áp dụng**.

## 7. Kết nối máy GPU huấn luyện tự động (mạng LAN hoặc test trên 1 máy)

Khi Web đặt trên một máy (ví dụ `192.168.1.20:8000` chạy với `--host 0.0.0.0 --port 8000`) và máy có GPU (RTX 3060) chạy `train_worker.py`:

1. Trên Web, đăng nhập `admin` → vào **Mẫu chuẩn**, thêm mẫu thuốc kèm **từ 2 ảnh trở lên**.
2. Ở mục **Gửi yêu cầu Train cho máy GPU**, nhập phiên bản mới (vd `1.1.0`) rồi bấm **Gửi lệnh Train**.
3. Trên máy GPU (hoặc trên chính máy bạn khi test với `127.0.0.1`), chạy `train_worker.py` với `API_KEY` của tài khoản vai trò **`Máy train GPU` (`trainer`)**:

```bash
# 1. Test nhanh đường truyền trong mạng LAN cô lập (chế độ --demo):
#    Lưu ý: mặc định Publish Quality Gate chặn gói Demo. Muốn bấm Xuất bản gói demo
#    khi test LAN, đặt WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true trong web/.env.
python model/scripts/train_worker.py \
  --server-url http://127.0.0.1:8000 \
  --api-key "<TRAINER_API_KEY>" \
  --demo --once

# 2. Chạy trên máy GPU qua mạng LAN (train Recognition + tự động evaluate + tự sinh smoke_tests):
#    Bắt buộc truyền rõ tệp trọng số / thứ tự lớp / kích thước ảnh (để chốt giao ước config.json),
#    cờ --eval-* (--eval-predictions / --eval-metrics-json / --eval-cmd),
#    --eval-dataset-manifest (tập test cố định) và --auto-smoke-tests (hoặc --smoke-tests);
#    nếu thiếu evaluation.json, thiếu smoke_tests.json hoặc model đoán lệch nhãn thật thì job fail rõ ràng ngay.
#    QUAN TRỌNG: Giá trị --class-order bên dưới chỉ là ví dụ cho 7 lớp ban đầu. Mỗi khi thêm mẫu thuốc mới
#    trên Web (vd recognition_label=120), BẮT BUỘC cập nhật lại --class-order theo đúng thứ tự đầu ra 0..N-1
#    của model mới (hoặc để script --trainer-cmd tự ghi recognition.class_names vào $EXPORT_DIR/config.json
#    và bỏ --class-order truyền tay). Cả worker lẫn Web Server đều kiểm tra gói model phải phủ đủ mọi nhãn
#    của job; nếu thiếu lớp mới, job sẽ bị đánh FAILED / từ chối 422 ngay lập tức.
python model/scripts/train_worker.py \
  --server-url http://192.168.1.20:8000 \
  --api-key "<TRAINER_API_KEY>" \
  --train-cmd "python model/scripts/run_train_and_export.py --weights-dir model/runs/exported_onnx --recognition-file recognition.onnx --detector-file detector.onnx --defect-file defect.onnx --input-size 320 --class-order 64,91,89,99,51,46,10 --eval-predictions model/runs/exported_onnx/eval_predictions.csv --eval-dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv --eval-dataset-id vaipe_golden_val --auto-smoke-tests"
```

4. Worker tự tải `dataset.zip`, huấn luyện Recognition, chạy đánh giá (`evaluation.json`), đóng gói `.tar.gz` và đẩy ngược về trang **Phiên bản AI** (trạng thái *Bản nháp*).
5. Admin mở **Phiên bản AI**, kiểm tra kết quả **Cổng chất lượng**:
   - Nếu gói đạt cổng (**`Đạt cổng`** — hoặc gói `--demo` khi đã bật `WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true` trong môi trường test LAN cô lập), nút **Xuất bản** sẽ mở → bấm **Xuất bản** để Raspberry Pi tự động tải về và áp dụng cho thử nghiệm đồ án.
   - Nếu gói thiếu `evaluation.json` hoặc trượt ngưỡng, nút **Xuất bản** sẽ bị khóa kèm lý do cụ thể ngay trên bảng.

### 7.1. Train lại nhận diện cho gói Pi 4 NCNN (khuyến nghị)

> **Nâng cấp server Web đang có dữ liệu:** chạy một lần migration thêm cột `recognizer`, nếu không trang Train và API `/api/training-jobs` sẽ lỗi 500 (server tự tạo bảng mới nhưng không tự thêm cột vào bảng cũ). Chạy lại nhiều lần không sao.
>
> ```bash
> cd web/backend && .venv/bin/python migrations/007_add_training_job_recognizer.py
> ```

Trên trang **Mẫu chuẩn**, khi gửi lệnh Train, chọn **Model nhận diện**: DINOv2-S (mặc định), ConvNeXt-Nano hoặc ConvNeXt-Femto. Worker truyền lựa chọn này cho lệnh train qua biến `RECOGNIZER`.

```bash
.venv/bin/python model/scripts/train_worker.py \
  --server-url http://192.168.1.20:8000 \
  --api-key "<TRAINER_API_KEY>" \
  --train-cmd ".venv/bin/python model/scripts/train_pi4_recognizer.py --fixed-bundle model/runs/pi4/ncnn-spike/pill-ai-pi4-ncnn/bundle"
```

`train_pi4_recognizer.py` làm toàn bộ phần train, không cần truyền `--class-order` hay `--eval-*`:

1. Lấy nhãn lớp từ `dataset_manifest.json` (`recognition_label`, nếu trống thì mã thuốc). Mọi mẫu chuẩn đều có trong `dataset.zip` nên lớp cũ luôn được học lại.
2. Chạy **chính detector NCNN YOLO11n + ROI của gói Pi** trên từng ảnh, cắt từng viên với lề 8% và tính 6 đặc trưng hình học như lúc chạy trên Pi.
3. Giữ lại khoảng 20% số ảnh mỗi lớp để đánh giá (tách theo ảnh). Mỗi lớp cần ít nhất 3 ảnh phát hiện được viên.
4. Fine-tune từ checkpoint VAIPE11 theo đúng công thức của model đang trong gói Pi 4 (6 epoch, tăng cường lật/xoay 180°/đổi màu, lặp ảnh 12 lần, lấy mẫu cân bằng lớp).
5. Xuất NCNN bằng pnnx, đối chiếu với PyTorch (khác top-1 hoặc lệch xác suất > 1e-3 thì job fail), chấm tập giữ lại bằng model NCNN qua tiền xử lý của Pi, ghi `evaluation.json` và smoke test NCNN.
6. Chép detector `detector_yolo11n` và defect `defect_effnet_b2` (NCNN) không đổi từ `--fixed-bundle`, ghi `metadata.json` (lớp mới) và `runtime-config.json` (model nhận diện đã chọn).

Gói sinh ra là thư mục bundle của `model/deploy/pi4_ncnn`. Trên Pi, chương trình máy đếm (`hardware-pi4/stepper1_servo2_cam.py`) nạp model từ `/opt/pill-counter/models/current` (cả `runtime-config.json`), nên đổi model chỉ cần OTA. `self_test.py` cần `ncnn` và `numpy`: `install_pi.sh` đặt `OTA_SELF_TEST_PYTHON` trỏ vào `hardware-pi4/.venv`.

Máy GPU cần `ncnn==1.0.20261020`, `pnnx`, `timm`, `open_clip_torch` và các checkpoint VAIPE11 trong `model/runs/recognition/` (đường dẫn trong `RECOGNIZER_SPECS` của script).

## 8. Giao ước tích hợp nhanh với nhánh Phần cứng (GPIO / Cảm biến / Động cơ)

Hai nhánh **AI + OTA** và **Phần cứng** tách biệt hoàn toàn — bên AI không can thiệp chân GPIO, bên phần cứng không cần sửa code OTA. Chỉ cần khớp đúng **3 điểm**:

1. **Đường dẫn đọc model cố định:** chương trình máy đếm nạp model từ `/opt/pill-counter/models/current/` (`hardware-pi4/model_update.py`). Web gọi `POST <pi>:5000/api/update_model` khi xuất bản (cần `WEB_MACHINE_URL` trong `web/.env`); Pi chạy OTA rồi tự nạp lại model, không restart service nào (`OTA_AI_SERVICE=` để trống, nên cũng không có rollback tự động — xem phần đầu).
2. **Tệp khóa chống ngắt ngang mẻ đếm:** `model_update.BatchLock` ghi `/run/pill-counter/batch.running` (JSON `pid`, `started_at`, `starttime`) khi bắt đầu chu trình và xoá khi chu trình kết thúc. Tiến trình máy đếm chết giữa mẻ (PID chết hoặc PID bị tái sử dụng) thì `ota_updater.py` tự dọn tệp mồ côi để không chặn OTA vĩnh viễn.
3. **Báo kết quả về Web (`X-API-Key` của tài khoản máy) — máy 2 khay `hardware-pi4/stepper1_servo2_cam.py`:**
   chụp cả khay sau khi khay đứng yên, đếm một lần rồi gửi theo khay (chi tiết: [`hardware-pi4/API.md`](../hardware-pi4/API.md)).

| Bước | Gọi Web API |
|---|---|
| Web bấm Bắt đầu / Kết thúc / Huỷ mẻ | Web gọi Pi: `POST <pi>:5000/api/start` / `POST <pi>:5000/api/stop` (`{"batch_id": id}`) |
| Chốt khay 1, khay 2 | `PUT /api/batches/{id}/tray-results/{khay}` với `counts` (nhãn + số viên, viên lỗi gộp vào `broken`) và `objects` (từng viên: nhãn, độ tin cậy, lỗi, `bbox` tỉ lệ 0-1). Backend đối chiếu với mẫu của mẻ và **lưu** đúng thuốc / sai thuốc / viên bể. |
| Ngay sau mỗi khay | `PUT /api/batches/{id}/tray-results/{khay}/image` — ảnh gốc của khay (JPEG); web tự vẽ khung từ `objects` |
| Gửi xong cả 2 khay, không khay nào lỗi | `POST /api/batches/{id}/finish` -> mẻ "Xong" |

API sự kiện từng viên (`POST /api/batches/{id}/events`, `PATCH …/drop`) là của thiết kế máy gạt từng viên vào ba ô
ban đầu; máy 2 khay không dùng và số viên của mẻ không còn tính từ đó.
