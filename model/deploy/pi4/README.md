# Chạy nhận diện thuốc trên Raspberry Pi 4

Luồng cho cơ cấu có thể giữ viên đứng yên: **chụp ảnh → phát hiện (YOLO11n + ROI mặc định, hoặc YOLOv7) → lọc bụi tùy chọn → nhận diện (DINOv2-S mặc định, hoặc MobileCLIP2-S0, DINOv2-B)/kiểm lỗi (EfficientNet-B2 mặc định, hoặc EfficientNetV2-S) từng đối tượng còn lại → cộng số theo lớp → trả JSON**. Gói mặc định dùng model 5 thuốc tự chụp. Không điều khiển motor, servo hoặc mở cổng thả thuốc.

## Tình trạng kiểm chứng

Đã xuất ONNX FP32, đối chiếu output với PyTorch trên ảnh thật trên PC CPU và kiểm thử chương trình độc lập. Chưa chạy trực tiếp trên Raspberry Pi 4; chưa có số đo tốc độ, RAM đỉnh hay độ chính xác trên camera của Pi. Không suy ra tốc độ Pi từ thời gian đo trên PC.

Bảy model FP32 trong bundle tổng cộng khoảng **725 MiB** (DINOv2-B 335, YOLOv7 142, DINOv2-S 85, EfficientNetV2-S 77, MobileCLIP2-S0 45, EfficientNet-B2 29, YOLO11n 10 MiB), nhưng mỗi lần chạy chỉ nạp detector, **một** model nhận diện (mặc định DINOv2-S) và **một** model kiểm lỗi (mặc định EfficientNet-B2). Bộ nhớ khi chạy lớn hơn kích thước file; chưa xác nhận vừa RAM cho từng phiên bản Pi 4. Runtime nạp và giải phóng lần lượt từng ONNX session, không nạp đồng thời cả ba. Với nhiều đối tượng, tái sử dụng cùng session cho tất cả crop của một tầng; mỗi crop vẫn batch 1. Mỗi lần gọi xử lý một ảnh có thêm chi phí nạp model, được báo riêng trong JSON.

## 1. Tải gói về Pi

Gói được upload lên Hugging Face dưới dạng **thư mục** `pill-ai-pi4/`, không nén nên không cần giải nén:

```bash
python3 -m venv download-venv
download-venv/bin/python -m pip install 'huggingface_hub>=0.34,<2'
download-venv/bin/hf auth login      # chỉ cần nếu repo private
download-venv/bin/hf download quinha10/pi4-pill-counting-captured5 --include "pill-ai-pi4/*" --local-dir .
cd pill-ai-pi4
```

Cập nhật sau này: chạy lại đúng lệnh `hf download`, chỉ file đã thay đổi được tải.

**Tải gọn (chỉ 3 model mặc định, khoảng 125 MiB thay vì khoảng 725 MiB):**

```bash
download-venv/bin/hf download quinha10/pi4-pill-counting-captured5 \
  --include "pill-ai-pi4/infer.py" \
  --include "pill-ai-pi4/runtime-config.json" \
  --include "pill-ai-pi4/requirements.txt" \
  --include "pill-ai-pi4/README.md" \
  --include "pill-ai-pi4/package-manifest.json" \
  --include "pill-ai-pi4/bundle/metadata.json" \
  --include "pill-ai-pi4/bundle/detector_yolo11n.onnx" \
  --include "pill-ai-pi4/bundle/recognition_dinov2_small.onnx" \
  --include "pill-ai-pi4/bundle/defect_effnet_b2.onnx" \
  --local-dir .
```

Gói tải gọn chỉ chạy được cấu hình mặc định. Khi dùng tùy chọn khác phải tải thêm đúng file model đó, cùng thư mục `--local-dir .`:

| Tùy chọn | Thêm `--include` |
|---|---|
| `--detector yolov7` | `pill-ai-pi4/bundle/detector.onnx` |
| `--recognizer mobileclip2_s0` | `pill-ai-pi4/bundle/recognition_mobileclip2_s0.onnx` |
| `--recognizer dinov2_base` | `pill-ai-pi4/bundle/recognition.onnx` |
| `--defect-model effnet_v2s` | `pill-ai-pi4/bundle/defect.onnx` |

Cấu trúc thư mục:

```text
pill-ai-pi4/
  infer.py
  runtime-config.json
  package-manifest.json      # SHA-256 từng file lúc dựng gói
  requirements.txt
  README.md
  bundle/
    detector.onnx            # YOLOv7
    detector_yolo11n.onnx    # YOLO11n (mặc định)
    recognition_dinov2_small.onnx   # nhận diện mặc định
    recognition_mobileclip2_s0.onnx
    recognition.onnx                # DINOv2-B
    defect_effnet_b2.onnx           # kiểm lỗi mặc định
    defect.onnx                     # kiểm lỗi EfficientNetV2-S
    metadata.json
    parity-report.json
```

## 2. Môi trường trên Pi

Dùng **Raspberry Pi OS 64-bit**, Python **3.11 trở lên**. Kiểm tra `uname -m` phải là `aarch64`. Không cài CUDA, PyTorch hoặc mã DINOv2 trên Pi cho bản ONNX này.

```bash
uname -m
python3 --version
sudo apt update
sudo apt install -y python3-venv
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
```

Nếu pip báo không có wheel tương thích, kiểm tra OS/Python trước. Gói cài đặt trên PC là x86_64; không chép `.venv` của PC sang Pi. Sau lần cài thành công, có thể ghi phiên bản thực tế bằng `.venv/bin/python -m pip freeze > installed-versions.txt`.

## 3. Xử lý ảnh đã chụp

Đặt ảnh từ camera tại `capture.jpg`, rồi chạy:

```bash
.venv/bin/python infer.py \
  --bundle bundle \
  --image capture.jpg \
  --output results/result.json \
  --annotated results/result.jpg \
  --threads 4
```

Chương trình đọc ảnh từ file, không tự mở camera. Cơ cấu/camera hiện tại có thể lưu ảnh rồi gọi lệnh này, hoặc gọi `predict(image, bundle_path)` từ Python với ảnh PIL RGB. Hàm chặn cho đến khi xử lý xong.

### Chỉ đếm nhiều viên và mảnh rời

```bash
.venv/bin/python infer.py --bundle bundle --image capture.jpg \
  --count-only --confidence 0.25 --nms-iou 0.45 \
  --output results/count.json --annotated results/count.jpg
```

Mỗi viên hoặc **mỗi mảnh rời = 1 đối tượng**, không gộp bbox, không loại mảnh bằng model defect và không cộng dồn qua các ảnh. Ví dụ 8 viên + 2 mảnh rời được tính 10. `--count-only` chỉ nạp detector, bỏ qua DINOv2 và EfficientNet kể cả khi có đúng một hộp.

Ngưỡng confidence mặc định **0.25** và NMS IoU **0.45**, khớp cấu hình mặc định của bộ đếm trong `dem-vien-va-manh-vo.ipynb`. Chọn ngưỡng bằng validation rồi khóa trước test; không chỉnh theo test. Detector ONNX vẫn dùng letterbox vuông cố định, nên ngưỡng giống nhau không bảo đảm mọi bbox giống bản PyTorch letterbox tự động.

Chạy bình thường không cần thêm cờ để nhận diện và đếm theo lớp: `class_counts` ví dụ `{"1.haxium40": 3, "3.neuropyl800": 2, ...}`. Cùng một lớp có thể có cả viên lành và mảnh lỗi; tất cả vẫn được đếm.

Ảnh kết quả có dòng đầu `COUNT | trạng thái | FPS (ms)` — FPS = 1000 / `timing_ms.total_ms` của ảnh đó (detector + nhận diện + kiểm lỗi, không gồm đọc/ghi file), cùng bảng tổng theo lớp, nhãn/confidence/tình trạng từng đối tượng nếu bật phân loại, tổng `COUNT` và số thứ tự `#1`, `#2`... tương ứng `object_id` trong JSON. Lỗi đọc ảnh hoặc chạy model có `count=null`, `scene_status=ERROR` và exit code khác 0; không coi là ảnh trống.

Thử `--threads 2` và `--threads 4` để đo lựa chọn tốt hơn trên máy thật. `--skip-defect` bỏ tầng kiểm lỗi để đo riêng detector + nhận diện.

JSON có:

- `count`: số đối tượng detector ước lượng sau NMS, bằng `box_count`; kể cả khi có nhiều viên/mảnh.
- `class_counts`: số đối tượng theo **lớp được model dự đoán**, gồm cả lớp có số lượng 0. Tổng bằng `classified_count`, thông thường bằng `count`. Với `--count-only`, trường này là `null`, `classified_count=0`, `unclassified_count=count`.
- `objects[*].recognition`: nhãn, confidence và xác suất các lớp của từng đối tượng; `objects[*].defect` là tình trạng lành/lỗi nếu bật kiểm lỗi. Viên/mảnh bị dự đoán defective vẫn được cộng vào lớp thuốc dự đoán.
- `objects`: từng đối tượng có `object_id` bắt đầu từ 1, `bbox=[x,y,w,h]` trong ảnh gốc sau xử lý EXIF, `score` và `category_id=0`. Thứ tự theo điểm detection, không phải ID theo dõi qua ảnh.
- `count_rule`, `validation_status`, `detector_config`, `mode`: quy tắc, trạng thái chưa nghiệm thu camera, confidence/NMS/kích thước và chế độ chạy. `detections` cũ vẫn giữ dạng `[x1,y1,x2,y2,score]`.

- `NO_DETECTION`: không tìm thấy thuốc; chưa chạy nhận diện/kiểm lỗi.
- `MULTIPLE_BOXES`: có nhiều hộp, có thể nhiều viên hoặc mảnh vỡ; **vẫn nhận diện và kiểm lỗi từng hộp** nếu không bật `--count-only`. Đây chỉ là mô tả số hộp, không phải trạng thái bỏ qua phân loại.
- `SINGLE_BOX`: có một hộp; cùng quy tắc nhận diện/kiểm lỗi từng hộp. Các trường top-level `recognition` và `defect` vẫn giữ cho phần mềm cũ xử lý ảnh một đối tượng.
- `timing_ms`: thời gian nạp và suy luận từng model, cùng tổng thời gian xử lý đã bao gồm tiền xử lý nhưng chưa bao gồm đọc/ghi ảnh.

Số đếm là ước lượng của detector; viên chạm/chồng hoặc mảnh nhỏ vẫn có thể thiếu/thừa. Chưa có nghiệm thu >=99% trên camera Pi.

Confidence nhận diện là xác suất softmax trong các lớp đã học, **không phải xác nhận thuốc hợp lệ**. Chưa có nhận diện thuốc lạ hay kiểm tra khớp với thuốc người vận hành chọn. Đếm theo lớp phụ thuộc cả detector lẫn classifier; mỗi mảnh được gán một lớp dự đoán dù không còn đủ hình dạng/chữ, nên phải đánh giá riêng mẫu mảnh vỡ. `NORMAL` không phải lệnh cho phép cơ cấu thả thuốc. Ngưỡng kiểm lỗi 0.40 kế thừa demo hiện có, cần đánh giá lại với camera và điều kiện thực tế của Pi.

## Xử lý nhiều ảnh liên tục (không nạp lại model)

Mỗi lần chạy `infer.py --image ...` hoặc gọi `predict(...)` đơn lẻ đều nạp rồi giải phóng từng model ONNX, nên mỗi ảnh tốn thêm thời gian nạp (trên PC khoảng 15–40% tổng tùy model, trên Pi dự kiến nhiều hơn). Khi chạy liên tục, dùng một trong hai cách sau để chỉ nạp **một lần**:

```bash
# Cả thư mục, một tiến trình
.venv/bin/python infer.py --input-dir anh_vao --output-dir ket_qua
# Theo dõi thư mục: camera ghi ảnh mới vào anh_vao, kết quả tự ghi vào ket_qua; Ctrl+C để dừng
.venv/bin/python infer.py --input-dir anh_vao --output-dir ket_qua --watch
```

```python
from infer import Predictor
predictor = Predictor('bundle')                 # cấu hình mặc định từ tham số, giống runtime-config.json
result = predictor.predict(image)               # ảnh PIL RGB; lần đầu nạp model, các lần sau dùng lại
result = predictor.predict(image, count_only=True)   # ghi đè tùy chọn cho từng ảnh (trừ threads)
predictor.close()                               # giải phóng RAM
```

Kết quả giống hệt chạy từng ảnh (đã kiểm tra 6/6 ảnh). `timing_ms[...]['load_ms']` bằng 0 từ ảnh thứ hai. Với model nhẹ (DINOv2-S, MobileCLIP2-S0) RAM giữ lại khoảng 150–250 MiB; với `dinov2_base` mặc định vẫn nạp và giải phóng từng tầng, bật lại bằng `--keep-loaded` nếu đủ RAM. Thời gian suy luận từng viên không đổi.

## Chọn detector: YOLO11n + ROI (mặc định) hoặc YOLOv7

Mặc định `runtime-config.json` có `"detector": "yolo11n"` và `"refine_roi": true`. Cờ dòng lệnh ghi đè cấu hình:

```bash
.venv/bin/python infer.py --bundle bundle --image capture.jpg --count-only            # YOLO11n + ROI
.venv/bin/python infer.py --bundle bundle --image capture.jpg --no-refine-roi          # YOLO11n một lượt
.venv/bin/python infer.py --bundle bundle --image capture.jpg --detector yolov7        # YOLOv7 như trước
```

Cách hoạt động của YOLO11n + ROI (cùng chính sách `model/src/common/counting_roi.py`, có test đối chiếu): chạy toàn ảnh ở 640 với ngưỡng thấp .05; các khung từ .25 là đối tượng; khung yếu .05–.25 **chỉ dùng đề xuất vùng nghi ngờ**, không tự được đếm. Với mỗi vùng (tối đa 3 mỗi ảnh) chạy lại crop ảnh gốc ở 640 và **thay khung cụm** nếu có ít nhất hai khung rõ (confidence >=.5) phủ >=50% khung cụm. Lỗi ở crop thì giữ khung ban đầu và ghi lý do. Dùng chung một ONNX session cho ảnh đầy đủ và các crop.

JSON bổ sung `detector`, `baseline_count` (số khung trước ROI) và `roi` (`events`, `roi_calls`, `proposed_regions`, `budget_exhausted`, `policy`; `null` khi không bật hoặc dùng YOLOv7). Mỗi đối tượng có `source`: `detector` hoặc `roi_refinement` (vẽ màu xanh dương nhạt trên ảnh kết quả). Thiếu file `detector_yolo11n.onnx` trong bundle sinh lỗi `ERROR`, không phải count 0.

Lưu ý: ROI là heuristic phát triển, 14 ảnh multipill chỉ là development, chưa phải kiểm chứng camera độc lập. ROI có thể gọi detector thêm tới 3 lần mỗi ảnh nên chậm hơn; **chưa đo trên Raspberry Pi 4**. Đối chiếu trên PC CPU: ONNX khớp kết quả `.pt` + ROI trên 14/14 ảnh multipill (cả hai cùng đúng số viên 14/14); detector ONNX dùng letterbox vuông cố định nên ảnh khác có thể lệch nhẹ. Chạy lại: `.venv/bin/python model/deploy/pi4/compare_with_reference.py --bundle model/runs/pi4/captured5_fp32`.

Thêm YOLO11n vào bundle đã có (không xuất lại model nhận diện):

```bash
.venv/bin/python model/deploy/pi4/export_yolo11n.py --bundle model/runs/pi4/captured5_fp32 --sample 'duong/dan/anh.jpg'
```

## Bộ lọc vụn li ti tùy chọn — mặc định tắt

```bash
.venv/bin/python infer.py --bundle bundle --image capture.jpg \
  --suppress-dust --output result.json --annotated result.jpg
```

Có thể kết hợp `--count-only --suppress-dust` nếu chỉ cần đếm. Giữ confidence **0.25**, NMS IoU **0.45**. Bộ lọc chạy **sau NMS, trước nhận diện và cộng class_counts**, không dùng model defect để loại mảnh.

Quy tắc `context_dust_v1_development`, khớp `model/src/common/counting_dust.py`: cần ít nhất **3** đối tượng có score **>=0.70**; lấy trung vị diện tích bbox của chúng làm mốc. Chỉ loại ứng viên có **diện tích <=10% mốc và score <0.50**. Mảnh nhỏ nhưng score >=0.50 được giữ. Không đủ mốc thì không loại, nhưng có thể yêu cầu review nếu có ứng viên score thấp.

JSON bổ sung:

- `raw_count`, `raw_detections`: số và bbox sau NMS trước lọc; raw_detections theo dạng `[x1,y1,x2,y2,score]`.
- `count`, `box_count`, `objects`, `detections`, `class_counts`: kết quả của các đối tượng **được giữ**; vụn bị loại không được nhận diện hoặc cộng vào lớp thuốc.
- `suppress_dust`, `dust_candidates`: có bật lọc hay không và danh sách ứng viên bị loại, với bbox xywh, score, `detection_id` (vị trí bắt đầu từ 1 trong raw_detections), relative_area và lý do.
- `needs_dust_review`: có loại ứng viên hoặc thiếu mốc trong khi còn ứng viên score thấp; không đồng nghĩa count đã được xác nhận.
- `dust_policy`: khi bật chứa tham số, diện tích mốc, số đối tượng mốc và trạng thái applied. Khi tắt là null, raw_count=count và dust_candidates rỗng.

Ảnh kết quả vẽ ứng viên bị loại **màu cam `DUST?`**, hiển thị RAW/DUST?/REVIEW; các đối tượng được giữ vẫn đánh số và ghi nhãn. Đây là heuristic phát triển, **không phải model nhận dạng bụi đã train**. Mảnh thật nhỏ/kém tin cậy có thể bị loại nhầm; cần xem lại các ứng viên. Kết quả 14/14 của notebook là development fit sau thiết kế quy tắc, không phải kiểm thử độc lập hoặc nghiệm thu camera Pi.

## Bảng tra cứu

### Tham số dòng lệnh và cấu hình

Giá trị mặc định lấy từ `runtime-config.json`; cờ dòng lệnh ghi đè cấu hình. Dùng `--config duong_dan.json` cho file cấu hình khác. Trong Python gọi `predict(image, bundle, ...)` với các tham số cùng tên.

| Tham số CLI | Khóa cấu hình | Mặc định | Ý nghĩa |
|---|---|---|---|
| `--image` | — | bắt buộc nếu không dùng `--input-dir` | Ảnh đầu vào (đọc EXIF, chuyển RGB) |
| `--input-dir` / `--output-dir` | — | không | Xử lý mọi ảnh trong thư mục bằng **một tiến trình, nạp model một lần**; ghi `<tên>.json` (và `<tên>.jpg`) vào thư mục đầu ra |
| `--watch`, `--poll-seconds` | — | tắt, 1 giây | Với `--input-dir`: chờ và xử lý ảnh mới cho đến Ctrl+C (bỏ qua file vừa ghi dưới 1 giây) |
| `--no-annotated` | — | tắt | Với `--input-dir`: không vẽ ảnh kết quả |
| `--keep-loaded` / `--no-keep-loaded` | — | giữ, trừ khi dùng `dinov2_base` | Giữ model trong RAM giữa các ảnh |
| `--bundle` | — | `bundle/` cạnh `infer.py` | Thư mục chứa model ONNX và `metadata.json` |
| `--output` | — | `result.json` | File JSON kết quả |
| `--annotated` | — | không vẽ | File ảnh kết quả có khung, nhãn, tổng số |
| `--detector {yolo11n,yolov7}` | `detector` | `yolo11n` | Model phát hiện |
| `--refine-roi` / `--no-refine-roi` | `refine_roi` | bật | Chỉ cho YOLO11n: chạy lại vùng nghi ngờ bằng crop ROI |
| `--recognizer {dinov2_small,mobileclip2_s0,dinov2_base}` | `recognizer` | `dinov2_small` | Model nhận diện thuốc |
| `--confidence` | `confidence` | 0.25 | Ngưỡng score để tính là một đối tượng, trong (0, 1] |
| `--nms-iou` | `nms_iou` | 0.45 | Ngưỡng IoU của NMS, trong (0, 1] |
| `--threads` | `threads` | 4 | Số luồng CPU của ONNX Runtime |
| `--count-only` / `--recognize` | `count_only` | tắt | Chỉ đếm (chỉ nạp detector) / nhận diện và đếm theo lớp |
| `--defect-model {effnet_b2,effnet_v2s}` | `defect_model` | `effnet_b2` | Model kiểm lỗi |
| `--defect-crop-mode {margin,mask_others,tight}` | `defect_crop_mode` | `margin` | Vùng đưa vào kiểm lỗi (xem dưới) |
| `--skip-defect` / `--enable-defect` | `defect` | bật kiểm lỗi | Bỏ / bật tầng kiểm lỗi |
| `--suppress-dust` / `--no-suppress-dust` | `suppress_dust` | tắt | Lọc vụn li ti (heuristic phát triển) |

### Model trong gói

| File | Vai trò | Đầu vào | Ghi chú |
|---|---|---|---|
| `detector_yolo11n.onnx` | Phát hiện (mặc định) | `images` `[1,3,640,640]` | ~10 MiB, đầu ra `[1,5,8400]` (tâm x, y, rộng, cao, score) |
| `detector.onnx` | Phát hiện YOLOv7 | `image` `[1,3,640,640]` | ~142 MiB, đầu ra `[1,N,6]` |
| `recognition_dinov2_small.onnx` | Nhận diện **mặc định** (DINOv2-S + hình học) | `image` `[1,3,336,336]` (đệm vuông, bicubic, chuẩn hóa ImageNet), `geometry` `[1,6]` | ~85 MiB, 22,35M tham số, 5 lớp: `0.pracetam800`, `1.haxium40`, `2.betahistin24at`, `3.neuropyl800`, `modom's` |
| `recognition_mobileclip2_s0.onnx` | Nhận diện nhẹ nhất (MobileCLIP2-S0 + hình học) | `image` `[1,3,256,256]` (đệm vuông, bilinear, RGB 0–1 không chuẩn hóa), `geometry` `[1,6]` | ~45 MiB, 11,68M tham số, cùng 5 lớp |
| `recognition.onnx` | Nhận diện DINOv2-B (+ hình học) | `image` `[1,3,336,336]` (như DINOv2-S), `geometry` `[1,6]` | ~335 MiB, 87,77M tham số, cùng 5 lớp |
| `defect_effnet_b2.onnx` | Kiểm lỗi mặc định (EfficientNet-B2, `effb2_aug_nb25_s2_20261125`) | `image` `[1,3,256,256]` (resize thẳng, bilinear, chuẩn hóa ImageNet) | ~29 MiB, 7,7M tham số, 2 lớp normal/defective, ngưỡng lỗi 0.40 |
| `defect.onnx` | Kiểm lỗi cũ (EfficientNetV2-S, `--defect-model effnet_v2s`) | `image` `[1,3,224,224]` | ~77 MiB, 2 lớp normal/defective, ngưỡng lỗi 0.40 |
| `metadata.json` | Lớp, thống kê hình học, ngưỡng lỗi, SHA-256 | — | `parity-report.json` là kết quả đối chiếu PyTorch/ONNX |

### Tham số của YOLO11n + ROI (cố định trong mã)

| Tham số | Giá trị | Ý nghĩa |
|---|---|---|
| Ngưỡng ứng viên yếu | 0.05 | Khung từ 0.05 đến dưới 0.25 chỉ dùng để đề xuất vùng ROI, không tự được đếm |
| Số crop tối đa mỗi ảnh | 3 | Vượt ngân sách thì `budget_exhausted=true` |
| Padding crop | 0.35 × cạnh dài khung cụm | |
| Điều kiện đề xuất | ứng viên nằm >=80% trong khung cụm, diện tích 15–75% khung, lệch tâm >=12% | |
| Ngưỡng khung trong crop | 0.25 khi chạy, giữ khung >=0.5 | |
| Điều kiện thay khung cụm | 2–4 khung rõ, phủ >=50% khung cụm, không trùng viên lân cận | Không đạt thì giữ khung cũ |

### Tham số lọc vụn (chỉ khi `--suppress-dust`)

| Tham số | Giá trị |
|---|---|
| Số đối tượng mốc tối thiểu | 3 đối tượng có score >=0.70 |
| Loại khi | diện tích <=10% trung vị mốc **và** score <0.50 |

### Trường kết quả JSON

| Trường | Ý nghĩa |
|---|---|
| `count`, `box_count` | Số đối tượng cuối cùng (sau ROI và lọc bụi nếu bật) |
| `baseline_count` | Số khung từ toàn ảnh trước ROI |
| `raw_count`, `raw_detections` | Số và khung trước lọc bụi, dạng `[x1,y1,x2,y2,score]` |
| `scene_status` | `NO_DETECTION`, `SINGLE_BOX`, `MULTIPLE_BOXES` hoặc `ERROR` |
| `class_counts` | Số đối tượng theo lớp dự đoán (`null` khi `--count-only`) |
| `classified_count`, `unclassified_count` | Số đã/chưa được phân loại |
| `objects[*].object_id` | Số thứ tự từ 1, trùng số trên ảnh kết quả |
| `objects[*].bbox` | `[x, y, w, h]` trong ảnh gốc sau xử lý EXIF |
| `objects[*].score` | Điểm của detector |
| `objects[*].source` | `detector` hoặc `roi_refinement` (khung do ROI thay) |
| `objects[*].recognition` | `label`, `confidence`, `probabilities` của từng lớp |
| `objects[*].defect` | `status` (`NORMAL`/`DEFECTIVE`) và `p_defect` |
| `recognition`, `defect` (cấp cao nhất) | Chỉ có khi đúng một đối tượng, giữ cho phần mềm cũ |
| `detector`, `recognizer`, `defect_model`, `defect_crop_mode` | Detector, model nhận diện, model kiểm lỗi và vùng kiểm lỗi đã dùng |
| `roi` | `events`, `roi_calls`, `proposed_regions`, `budget_exhausted`, `policy`; `null` khi không bật ROI hoặc dùng YOLOv7 |
| `suppress_dust`, `dust_candidates`, `needs_dust_review`, `dust_policy` | Kết quả lọc vụn; ứng viên bị loại không được đếm |
| `detector_config` | Ngưỡng, kích thước 640 và `refine_roi` thực tế đã dùng |
| `timing_ms` | `detector`, `recognition`, `defect` (`load_ms`, `inference_ms`) và `total_ms` |
| `mode`, `count_rule`, `validation_status` | Chế độ chạy, quy tắc đếm, trạng thái chưa nghiệm thu camera |
| `error` | Có khi lỗi; lúc đó `count=null` và exit code khác 0, không coi là ảnh trống |

### So sánh ba model nhận diện

| Model | Tham số | Dung lượng ONNX | 30 frame lịch sử qua đường Pi (YOLO11n + ROI) | Thời gian PC CPU mỗi frame* |
|---|---:|---:|---:|---:|
| DINOv2-B (`dinov2_base`) | 87,77M | ≈335 MiB | 30/30 | ~786 ms |
| DINOv2-S (`dinov2_small`, mặc định) | 22,35M | ≈85 MiB | 30/30 | ~268 ms |
| MobileCLIP2-S0 (`mobileclip2_s0`) | 11,68M | ≈45 MiB | 30/30 | ~184 ms |

\* Đo trên PC, gồm nạp model và các tầng detector; **không đại diện cho Pi 4**. 30 frame này nằm trong dữ liệu đã dùng để fine-tune captured5 (34 ảnh normal), nên chỉ là kiểm tra hồi quy, không chứng minh chất lượng trên camera mới và không chứng minh nhận ra thuốc lạ. Chạy lại: `.venv/bin/python model/deploy/pi4/evaluate_recognizers.py --bundle model/runs/pi4/captured5_fp32`.

## 4. Xuất lại trên PC nếu thay checkpoint

Không cần xuất lại khi chỉ chép gói đã có. Trên PC, từ thư mục gốc dự án:

```bash
.venv/bin/python -m pip install -r model/deploy/pi4/requirements-export.txt
.venv/bin/python model/deploy/pi4/export.py \
  --sample 'duong/dan/anh_mot_vien.jpg' \
  --recognition captured5 \
  --output-dir model/runs/pi4/captured5_fp32_new
```

Thư mục đích phải trống. Có thể chọn `vaipe11` hoặc `vaipe50`; chỉ nhãn model captured5 là 5 tên thuốc nhóm đã dùng. Model kiểm lỗi vẫn là bản thích nghi captured, không có bảo đảm chất lượng trên VAIPE. Dùng `--dino-hub /path/to/facebookresearch_dinov2_main` nếu mã DINOv2 cache nằm chỗ khác.

Exporter dùng checkpoint `.pt` nội bộ đáng tin cậy, không nhận checkpoint tải từ nguồn lạ. Nạp trọng số strict, không train lại; backbone DINOv2 khởi tạo không tải pretrained. ONNX dùng batch 1, FP32, opset 17, kích thước cố định 640 cho detector, 336 cho nhận diện và 224 cho kiểm lỗi. Nhận diện có hai input: `image` và `geometry` `[1,6]`, chuẩn hóa bằng thống kê trong metadata.

Detector dùng letterbox vuông 640 (`auto=False`) để giữ kích thước cố định; kết quả detector có thể hơi khác notebook dùng letterbox tự động trên ảnh không vuông. Các bước crop 8%, padding, normalization và geometry giữ theo pipeline hiện có. Exporter lưu kiểm tra sai lệch trong `parity-report.json`; kiểm tra trên một ảnh chỉ xác nhận chuyển đổi bước đầu, không phải benchmark độ chính xác.

## 5. Sau khi chạy trên Pi

Gửi `result.json` và dung lượng RAM của Pi để chọn bước tối ưu tiếp. Nếu thời gian chờ quá dài, thử lượng tử hóa INT8 rồi kiểm tra cả tốc độ lẫn chất lượng; nếu vẫn chưa đạt, cần model nhận diện nhẹ hơn. Việc đổi định dạng không làm DINOv2 ViT-B/14 thành model nhỏ.

## Thử nghiệm cùng mã và đóng gói lại

Notebook `model/notebooks/thu-nghiem-goi-pi4.ipynb` nạp trực tiếp infer.py và ONNX hiện tại, không chứa bản sao thuật toán. Tham số thử được lưu vào `runtime-config.json` khi bật BUILD_PACKAGE ở cell cuối. CLI trên Pi tự đọc file này bên cạnh infer.py; cờ dòng lệnh ghi đè các giá trị đã lưu. Dùng `--config path.json` cho cấu hình khác. Các cờ `--recognize`, `--enable-defect`, `--no-suppress-dust` cho phép bật lại nhận diện/kiểm lỗi hoặc tắt lọc dù cấu hình mặc định khác.

Khi sửa thuật toán, lưu `model/deploy/pi4/infer.py` và chạy lại ô suy luận trong notebook. Khi thay model, xuất lại ONNX/metadata bằng export.py rồi chọn BUNDLE_DIR tương ứng. Chỉ đổi nội dung cell hiển thị trong notebook sẽ không sửa runtime trên Pi.

Bộ đóng gói `model/deploy/pi4/package.py` thu đúng các file triển khai và tạo `package-manifest.json` trong archive với SHA-256 của từng mã/cấu hình/model. Cell kiểm tra đồng bộ báo file thay đổi hoặc cấu hình chưa lưu; cell đóng gói chạy test trước khi tạo archive mới. Manifest là snapshot nguồn lúc build, không phải kết quả nghiệm thu camera hoặc đo tốc độ Pi.

Upload lên Hugging Face dùng notebook `model/notebooks/upload-goi-pi4-huggingface.ipynb`: nó dựng thư mục `model/runs/pi4/pill-ai-pi4/` (gọi `stage_folder` trong `package.py`), kiểm tra khớp nguồn rồi upload thư mục; chỉ file đã đổi được gửi lên. Không cần nén `.tar.gz` nữa, nhưng vẫn có thể dựng gói nén bằng CLI:

```bash
.venv/bin/python model/deploy/pi4/package.py \
  --bundle model/runs/pi4/captured5_fp32 \
  --output model/runs/pi4/pill-ai-pi4-fp32.tar.gz
```

Thêm `--check` để kiểm tra nguồn hiện tại có khớp gói nén; mã thoát 1 là cần đóng gói lại. Sửa file trên PC không tự thay file đã upload hoặc file đang ở Pi: phải chạy lại notebook upload, rồi `hf download` lại trên Pi.


## Thêm model nhận diện DINOv2-S / MobileCLIP2-S0 vào bundle

Hai model này lấy từ checkpoint `model/runs/recognition/captured5_small_encoders_20261125/<encoder>/final.pt` (đã học VAIPE11 rồi fine-tune captured5). Cùng 5 lớp và cùng thống kê hình học với bundle hiện tại, nên dùng chung `metadata.json`. Xuất vào bundle đã có (không động tới model khác):

```bash
.venv/bin/python model/deploy/pi4/export_recognizers.py \
  --bundle model/runs/pi4/captured5_fp32 \
  --samples 'anh_crop_1.jpg' 'anh_crop_2.jpg'
```

Script xuất ONNX FP32 (opset 17, batch 1), đối chiếu với PyTorch trên các ảnh crop mẫu (sai lệch tối đa cỡ 1e-5 lúc xuất, top-1 khớp), rồi ghi SHA-256 và mô tả vào `metadata.json` (`recognizers`) và `parity-report.json`. Từ chối ghi đè file đã có trừ khi dùng `--force`.

### Thêm model kiểm lỗi EfficientNet-B2

Checkpoint `model/runs/defect/effb2_aug_nb25_s2_20261125/final.pt` (huấn luyện trên PharmaVision + 450 ROI VAIPE + ảnh captured, có đổi màu mạnh, lỗi nhân tạo và ghép viên bên cạnh `neighbor_p=0.25`, seed 2). Xuất vào bundle đã có:

```bash
.venv/bin/python model/deploy/pi4/export_defect_b2.py \
  --bundle model/runs/pi4/captured5_fp32 \
  --samples 'anh_crop_1.jpg' 'anh_crop_2.jpg'
```

Script xuất ONNX FP32 (opset 17, batch 1, 256 px), đối chiếu logit và nhãn NORMAL/DEFECTIVE với PyTorch, ghi SHA-256 và mô tả vào `metadata.json` (`defect_models`) và `parity-report.json`. Từ chối ghi đè trừ khi dùng `--force`. Kiểm tra này chỉ đối chiếu ONNX với `.pt` (26 crop mẫu, 0 nhãn khác nhau, lệch xác suất tối đa khoảng 4e-6); chưa đo độ chính xác bắt lỗi trên camera Pi và chưa đo tốc độ trên Pi 4.

### Vùng đưa vào kiểm lỗi (`--defect-crop-mode`)

Logic lấy từ `nhan-dien-thuoc-anh-video-b2.ipynb`; chỉ đổi vùng ảnh, không đổi file ONNX hay ngưỡng 0,40.

| Chế độ | Vùng kiểm lỗi | Ghi chú |
|---|---|---|
| `margin` (mặc định) | Hộp + lề 8% | Như nhận diện và pipeline trước đây |
| `mask_others` | Như `margin`, nhưng tô các hộp của viên khác bằng màu nền (trung vị các điểm ngoài mọi hộp) | Giảm báo lỗi nhầm do mảnh vỡ viên bên cạnh lọt vào lề |
| `tight` | Chỉ hộp, không lề | Theo notebook, bắt sứt mép kém hơn (pillQC 86% xuống 77%) và báo nhầm nhiều hơn trên ảnh một viên |

Chưa chọn `mask_others` hoặc `tight` làm mặc định vì chưa đủ ảnh nhiều viên có nhãn để đánh giá. Nhận diện luôn dùng vùng có lề 8%, không đổi theo chế độ này.
