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

> Chương trình máy đếm (`hardware-pi4/stepper1_servo2_cam.py`; bản cũ `stepper2_servo1_cam.py` không dùng nữa) đọc model từ `/opt/pill-counter/models/current/`; chưa có bản OTA nào thì dùng bundle chép tay trong `hardware-pi4/hf-pill/pill-ai-pi4-ncnn/`.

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
2. Chọn tệp `.tar.gz` vừa đóng gói, nhập ghi chú rồi bấm **Tải lên gói model** (backend tự kiểm tra cấu trúc gói, `SHA-256` từng tệp và định dạng `manifest.evaluation`, lưu ở trạng thái *Bản nháp*).
3. Kiểm tra cột **Cổng chất lượng (Publish Quality Gate)** — nút **Xuất bản** chỉ mở khi gói đạt đủ điều kiện (có thể cấu hình ngưỡng qua `web/.env`):
   - Không phải gói `demo` (trừ khi bật `WEB_QUALITY_GATE_ALLOW_DEMO_PUBLISH=true` để test LAN cô lập).
   - Có báo cáo đánh giá Recognition trên cả lớp thuốc cũ & mới: chỉ **chặn** khi `Accuracy < 0.80` (model hỏng). Dưới mức khuyến nghị (`Accuracy 0.95`, `Macro F1 0.93`, `F1 mỗi lớp 0.75`) hoặc tập đánh giá < 30 mẫu thì chỉ **cảnh báo** trên trang Phát hành model; admin xem metric rồi tự quyết định Publish.
   - Khi so sánh trên cùng tập kiểm thử cố định (`dataset_fingerprint`, tính từ `--eval-dataset-manifest` tách riêng khỏi tập train) với bản đang chạy: `Macro F1` không tụt quá `0.5` điểm phần trăm (`WEB_QUALITY_GATE_MAX_MACRO_F1_DROP=0.005`); nếu khác tập kiểm thử sẽ hiện cảnh báo và không tính delta trực tiếp.
   - Có ít nhất 1 ca `smoke_tests` hợp lệ (`model` đuôi `.onnx` + `input` đuôi `.npy` có trong gói, cấu hình `WEB_QUALITY_GATE_REQUIRE_SMOKE_TESTS=true`) để `self_test.py` trên Raspberry Pi xác minh suy luận trước khi đổi symlink.
   - Mô hình cố định Detector/Defect khớp `SHA-256` & tương thích; nếu có Verifier thì phải khớp `SHA-256` với Recognition mới, khớp số lớp và có kết quả đánh giá sau cập nhật.
   - **Giới hạn tin cậy hiện tại:** các chỉ số trong `manifest.evaluation` do máy GPU worker (`trainer`) tự khai báo — cổng hiện tại chặn hiệu quả sai sót trung thực và lỗi tương thích; việc đối chiếu/đánh giá độc lập phía server (chống số liệu bị giả mạo) là bước nâng cấp tiếp theo.
   - Bấm **Xuất bản** (phục vụ thử nghiệm đồ án — cơ chế khóa cấp phát thuốc thực tế trong `decision_simulator.py` vẫn giữ nguyên). Khi cần hạ cấp khẩn cấp về bản đã từng xuất bản (`archived`), bấm **Quay lại bản này** — cổng chất lượng chỉ chặn đường đi lên (`draft → published`), không chặn rollback về bản `archived` (chỉ kiểm tra toàn vẹn tệp & `SHA-256`).
   - Trên Pi, mỗi bản là một thư mục đầy đủ trong `models/releases/`, nhưng file có cùng SHA-256 với bản cũ (detector, defect) được **dùng chung bằng hard link**: thêm một bản chỉ tốn ~20 MB (phần nhận diện) thay vì ~60 MB. Chỉ liên kết khi SHA-256 của cả file cũ lẫn file mới được tính lại và khớp; file cũ bị hỏng sẽ không được dùng chung. Xoá bản cũ (`--keep-releases`, mặc định 3) không ảnh hưởng bản khác.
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
OTA_AI_SERVICE=
```

Kiểm tra nhật ký cập nhật:

```bash
journalctl -u pill-ota.service -f
```

Chương trình máy đếm chạy riêng (không phải service của `install_pi.sh`), xem [`hardware-pi4/README.md`](../hardware-pi4/README.md):

```bash
cd hardware-pi4 && python3 stepper1_servo2_cam.py      # web của Pi: http://<ip-pi>:5000
```

Web backend gọi Pi qua `WEB_MACHINE_URL=http://<ip-pi>:5000` trong `web/.env` (phải có `http://`).

Từ lúc này, **Web chủ động báo Pi cập nhật**, Pi không hỏi server định kỳ nữa:

1. Admin bấm **Xuất bản** (hoặc **Quay lại bản này**) → Web gọi `POST http://<pi>:5000/api/update_model` (`WEB_MACHINE_URL`).
2. Pi đang chạy mẻ → trả `409` (`reason: batch`), không làm gì. Khi mẻ kết thúc (Pi gọi `/finish`, hoặc người vận hành bấm Kết thúc / Huỷ), Web gọi lại (thử lại vài lần trong ~1 phút vì Pi còn đang dừng động cơ, gửi kết quả). Pi đang cập nhật bản trước (`reason: updating`) hoặc không kết nối được → Web tự gọi lại ở nền, 15 giây một lần trong ~10 phút (mỗi lúc chỉ một luồng gọi lại).
3. Pi rảnh → trả `202` ngay, rồi chạy nền `sudo -n systemctl start pill-ota.service` (`install_pi.sh` chỉ cho phép đúng lệnh này). Trong lúc này Pi từ chối bắt đầu mẻ mới.
4. `ota_updater.py --once`: hỏi `GET /api/device/model/latest`, tải gói, kiểm `SHA-256`, giải nén vào `releases/v<version>/`, dùng chung file trùng với bản cũ (hard link), chạy `self_test.py` (đủ tệp, `SHA-256`, smoke test NCNN), rồi đổi symlink `current`.
5. Chương trình máy đếm thấy `current` đổi → bỏ model cũ, lần predict tới nạp bản mới. Trước mỗi lần predict và lúc bắt đầu mẻ nó cũng so model đang nạp với `current`, nên bản do OTA lúc khởi động máy đổi cũng được nạp. Tiến trình xem ở `model` trong `GET /api/status` của Pi (`version` = bản `current`, `loaded_version` = bản đang nạp thật, `loaded` = đã nạp model chưa, `last_msg` = kết quả lần cập nhật gần nhất). Trang **Phiên bản AI** hiện các giá trị này ở khung "Máy đếm báo trực tiếp" và bật toast khi có kết quả mới — kể cả "không có bản mới", "hoãn vì đang chạy mẻ", nạp lỗi, là những kết quả `ota_updater.py` không báo về server.
6. Chương trình máy đếm ghi tệp khoá `/run/pill-counter/batch.running` suốt lúc chạy mẻ, nên cả lần OTA chạy lúc khởi động (`pill-ota.timer`, 90 giây sau khi bật máy, để bắt kịp bản xuất bản lúc Pi tắt) cũng không đổi model giữa mẻ.
7. Pi tắt hoặc mất mạng lâu hơn ~10 phút sau khi xuất bản → bấm **Cập nhật lại máy** trên trang Phiên bản AI, hoặc khởi động lại Pi (OTA lúc khởi động tự lấy bản đang phát hành).

> **Cơ chế cách ly bản hỏng (`staging/v<version>.failed`) và cách gỡ thủ công:**
> - Khi một gói model gặp lỗi xác định của chính gói đó (cấu trúc `.tar.gz`/`manifest.json` không hợp lệ, trượt kiểm tra toàn vẹn/smoke-test trong `self_test.py` với mã thoát `10`, sai `SHA-256` 3 chu kỳ liên tiếp, ), `ota_updater.py` ghi mã băm của gói lỗi vào `/opt/pill-counter/models/staging/v<version>.failed` để các lần OTA tiếp theo bỏ qua mã `SHA-256` đó.
> - Với lỗi tạm thời hoặc môi trường ở bước `self_test.py` (quá thời gian khi Pi bận CPU, hoặc máy chưa cài `onnxruntime`/`numpy`), gói đã qua kiểm `SHA-256` sẽ được **giữ nguyên thư mục giải nén** để chu kỳ sau chỉ chạy lại `self_test.py` mà không tải lại gói `.tar.gz`; nếu lỗi lặp lại **3 chu kỳ liên tiếp**, Pi sẽ tự cách ly vào `.failed` và báo rõ lý do lên Web. Các lỗi mạng/đĩa tạm thời trước khi giải nén (đứt kết nối thiếu `Content-Length`, `OSError` đầy đĩa, HTTP `401/403/404/5xx`) không bị ghi `.failed`.
> - Khi quản trị viên xuất bản gói mới có `SHA-256` khác trên Web, Web gọi Pi cập nhật như bình thường mà không cần can thiệp. Nếu muốn ép Pi thử lại đúng gói cũ sau khi vừa cài bổ sung `onnxruntime` chạy lệnh gỡ cách ly (tự động giữ khóa `.ota.lock` để không đua với lần OTA đang chạy):
>   ```bash
>   sudo python3 /opt/pill-counter/device/ota_updater.py --models-dir /opt/pill-counter/models --clear-failed
>   ```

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

Kiểm tra trang **Phiên bản AI** trên Web — bảng *Trạng thái thiết bị Raspberry Pi* sẽ hiện ngay `v1.0.0` ở trạng thái **Đã áp dụng**.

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

1. **Đường dẫn đọc model cố định:** chương trình máy đếm nạp model từ `/opt/pill-counter/models/current/` (`hardware-pi4/model_update.py`). Web gọi `POST <pi>:5000/api/update_model` khi xuất bản; Pi chạy OTA rồi tự nạp lại model, không restart service nào (`OTA_AI_SERVICE=` để trống).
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
