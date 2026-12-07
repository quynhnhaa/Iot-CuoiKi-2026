# Model nhận diện loại viên và phát hiện lỗi

## Tài liệu kiến trúc

- [Kiến trúc hệ thống AI kiểm tra viên thuốc](KIEN-TRUC-HE-THONG-AI.md)
- [Kế hoạch triển khai chặng nền dữ liệu](KE-HOACH-TRIEN-KHAI-AI.md)
- [Báo cáo tổng hợp kết quả AI](reports/BAO-CAO-TIEN-DO-AI.md)
- [Nhật ký làm việc AI](reports/NHAT-KY-LAM-VIEC-AI.md)
- [Báo cáo so sánh model gọn–nhanh Recognizer & Defect (2026-12-02)](reports/lightweight-recognizer-defect-20261202.md)
- [Báo cáo thử nghiệm Defect mới và logic kết hợp (2026-12-03)](reports/defect-models-and-hybrids-20261203.md)
- [Báo cáo thử nghiệm Recognizer mới và logic kết hợp (2026-12-04)](reports/recognizer-models-and-hybrids-20261204.md)
- [Báo cáo thử nghiệm các model và cấu hình tầng Detect (2026-12-04)](reports/detector-experiments-20261204.md)

## Bảng so sánh model Recognizer và Defect

> Số đo `PC ORT (ms)` là median 30 lượt (ONNX Runtime FP32 CPU, `threads=4`, batch 1) trên PC để xếp hạng tương đối; chưa phải tốc độ đo trên Raspberry Pi 4 thật.

### Bảng 1: Các model đã có trước phiên 2026-12-02

| Tầng | Model | Input | Tham số | ONNX | Chỉ số chất lượng chính | PC ORT (ms) | Trạng thái Pi 4 |
|---|---|---:|---:|---:|---|---:|---|
| Recognizer | `dinov2_base` | 336 | 87,77M | 335 MiB | VAIPE11 val: 98,10% acc / 96,10% F1 · Cap5 30f: 30/30 | ~247,5 *(PyTorch)* | Có trong bundle |
| Recognizer | `dinov2_small` *(mặc định Pi)* | 336 | 22,35M | 85,39 MiB | VAIPE11 val: 98,06% acc / 95,70% F1 · Cap5 30f: 30/30 | 62,86 | Mặc định hiện tại |
| Recognizer | `mobileclip2_s0` | 256 | 11,68M | 44,76 MiB | VAIPE11 val: 97,39% acc / 94,21% F1 · Cap5 30f: 30/30 | 14,11 | Có trong bundle |
| Recognizer | `mobilenetv3_large` (CE 336) | 336 | 3,97M | — | VAIPE11 val: 95,92% acc / 92,55% F1 | — | Chưa train Cap5 / chưa đóng gói |
| Recognizer | `repvit_m1_0` (baseline) | 336 | 6,88M | — | VAIPE11 val: 93,82% acc / 88,89% F1 | — | Chưa train Cap5 / chưa đóng gói |
| Defect | `effnet_b2` *(mặc định Pi)* | 256 | 7,70M | 29,36 MiB | PV test F2: 94,95% · pillQC F2: 89,86% · VAIPE FA: 1,0% · Cap 30f: 5/5 TP, 5/25 FP | 6,03–6,89 | Mặc định hiện tại |
| Defect | `effnet_v2s` | 224 | 20,18M | 77 MiB | PV test F2: 91,46% · pillQC F2: 75,24% · VAIPE FA: 0,0% · Cap 30f: 5/5 TP, 0/25 FP | 15,72 | Có trong bundle |

### Bảng 2: Các model mới chạy thử và cải tiến (phiên 2026-12-02/03)

| Tầng | Model | Input | Tham số | ONNX | Chỉ số chất lượng chính | PC ORT (ms) | Ghi chú |
|---|---|---:|---:|---:|---|---:|---|
| Recognizer | `convnext_nano` *(288 px, `lr=1e-4`, mới)* | 288 | 15,29M | 58,40 MiB | **VAIPE11 val: 97,46% acc / 95,20% F1 · Cap5 30f: 30/30 · Multipill base: 121/139** | 20,97 | Tiệm cận `dinov2_small`, nhanh hơn ~3,0× |
| Recognizer | `dinov2_small_224` *(224 px, mới)* | 224 | 22,35M | 84,90 MiB | VAIPE11 val: 97,46% acc / 94,60% F1 · Cap5 30f: 30/30 | 31,67 | Nhanh hơn ~2,0× `dinov2_small` 336 px |
| Recognizer | `convnext_femto` *(336 px, `lr=1e-4`, mới)* | 336 | **5,04M** | **19,29 MiB** | VAIPE11 val: 96,91% acc / 94,42% F1 · Cap5 30f: 30/30 | **9,94** | Tốt hơn `mobileclip2_s0`, nhanh hơn ~6,3× `dinov2_small` |
| Recognizer | `convnext_femto` *(288 px, `lr=1e-4`, cải tiến)* | 288 | **5,04M** | **19,29 MiB** | VAIPE11 val: 97,23% acc / 94,17% F1 · Cap5 30f: 30/30 | **6,92** | Nhanh hơn ~9,1× `dinov2_small` |
| Recognizer | `convnext_femto` *(224 px, `lr=3e-5`)* | 224 | 5,04M | 19,29 MiB | VAIPE11 val: 96,95% acc / 93,73% F1 · Cap5 30f: 30/30 | 4,43 | Bản 224 px đầu tiên |
| Recognizer | `mobilenetv4_hybrid_medium` | 224 | 10,46M | 39,90 MiB | VAIPE11 val: 95,52% acc / 91,34% F1 · Cap5 30f: 30/30 | 4,49 | Kém `convnext_femto` dù nặng gấp đôi |
| Recognizer | `efficientformerv2_s1` | 224 | 5,86M | 22,35 MiB | VAIPE11 val: 93,78% acc / 89,60% F1 · Cap5 30f: 28/30 | 4,68 | Nhầm 2/8 mẫu `3.neuropyl800` |
| Defect | `effb2_224_nocap` *(`--captured none`)* | 224 | 7,70M | 29,36 MiB | PV test F2: 92,11% · pillQC F2: **94,04%** · VAIPE FA: 0,6% · Cap 30f: 4/5 TP, 7/25 FP | 6,25 | pillQC cao nhất, vẫn báo nhầm captured |
| Defect | `effb2_224_cr1` *(`cap_repeat=1`)* | 224 | 7,70M | 29,36 MiB | PV test F2: 93,75% · pillQC F2: 92,76% · VAIPE FA: 1,0% · Cap 30f: 5/5 TP, 5/25 FP | 6,25 | Vẫn bị 5 FP trên `betahistin24at` |
| Defect | `efficientnet_b0` *(256 px + teacher B2, cải tiến)* | 256 | 4,01M | 15,29 MiB | PV test F2: 92,48% · pillQC F2: 76,04% · VAIPE FA: **0,2%** · Cap 30f: 5/5 TP, 3/25 FP | 5,93 | Gần ngang tốc độ `effnet_b2` nhưng pillQC kém hơn |
| Defect | `efficientnet_b0` *(224 px)* | 224 | 4,01M | 15,29 MiB | PV test F2: 94,13% · pillQC F2: 74,77% · VAIPE FA: 1,2% · Cap 30f: 5/5 TP, 5/25 FP | **3,09–3,59** | Nhanh gấp ~2× `effnet_b2`, hụt ở pillQC |
| Defect | `convnext_nano_256` | 256 | 14,95M | 57,10 MiB | PV test F2: 92,45% · pillQC F2: 84,11% · VAIPE FA: 1,8% · Cap 30f: 4/5 TP, 4/25 FP | 14,26–16,43 | Mạnh khi ghép cùng `effnet_v2s` |
| Defect | `convnext_femto_224_cr1` | 224 | 4,83M | 18,49 MiB | PV test F2: 90,46% · pillQC F2: 80,65% · VAIPE FA: 1,2% · Cap 30f: 5/5 TP, 4/25 FP | 4,61 | Nhẹ, vẫn bị 4 FP trên `betahistin24at` |
| Defect | `resnet34d_256` | 256 | 21,30M | 81,26 MiB | PV test F2: 89,72% · pillQC F2: 79,33% · VAIPE FA: 1,4% · Cap 30f: 5/5 TP, 6/25 FP | 19,75 | Nặng và chậm hơn `effnet_b2` |
| Defect | `convnext_atto` | 224 | 3,38M | 12,93 MiB | PV test F2: 84,65% · pillQC F2: 73,81% · VAIPE FA: 4,0% · Cap 30f: **5/5 TP, 0/25 FP** | 4,01–4,17 | Sạch captured nhưng PV test FA cao (22%) |
| Defect | `mnv4_med_256` | 256 | 8,44M | 32,09 MiB | PV test F2: 72,16% · pillQC F2: 67,24% · VAIPE FA: 7,8% · Cap 30f: 5/5 TP, 11/25 FP | 5,16–5,30 | Báo nhầm cao |
| Defect | `mobilenetv4_conv_small` | 224 | **2,50M** | **9,49 MiB** | PV test F2: 62,86% · pillQC F2: 54,91% · VAIPE FA: 10,2% | **0,92** | Báo nhầm quá cao (FA 52% PV / 91% pillQC) |

### Đề xuất cho tầng Detect (chọn theo mục tiêu Pi 4)

| Model / Cấu hình | Input | ONNX (MiB) | PC ORT (ms) | VAIPE AP@0.5:0.95 | VAIPE Exact Count (`conf=0,25`) | Multipill 14 ảnh | Ghi chú |
|---|---:|---:|---:|---:|---:|---|---|
| **`yolo11n_640 + refine_roi`** *(mặc định Pi 4)* | 640 | 10,13 | **17,87 ms** *(1 lượt)* · **18,2 ms** *(median +ROI)* | 73,10% | 98,31% | **14/14 (`139/139`)** *(1 ROI call)* | **Khuyến nghị giữ mặc định**; 1 lượt được 13/14 |
| `yolo11n_800` *(fine-tune 800 px)* | 800 | 10,22 | 34,97 | **73,55%** | 98,24% *(0,50: **98,66%**)* | 12/14 (`137/139`) | Chậm gấp đôi, không tự tách cụm tốt bằng +ROI |
| `yolov8n_640` | 640 | 12,16 | 23,84 | 73,06% | **98,52%** | 11/14 (`138/139`) | Chậm hơn `yolo11n_640`, kém trên `multipill` |
| `yolo12n_640` | 640 | 10,09 | 21,17 | 73,27% | 98,31% | 7/14 (`128/139`) | Mất tổng quát trên ảnh `multipill` |
| `yolo26n_640` *(NMS-free)* | 640 | **9,36** | **14,29** | 72,56% | 93,81% | 10/14 (`134/139`) | Nhanh nhất nhưng đếm trượt nhiều |
| `yolov7_640` *(cũ trong gói Pi 4)* | 640 | 141,99 | 185,72 | **74,22%** | 96,84% | 13/14 (`140/139`) | Chậm ~10,4× `yolo11n_640` |

- **Kết luận Detect:** giữ **`yolo11n_640 + refine_roi`** (thực tế chỉ gọi ROI `1/14` ảnh trên `multipill`, nên median vẫn `18,2 ms`, max `35,6 ms`). Muốn bỏ `refine_roi` mà vẫn đếm chuẩn viên chạm nhau ở 1 lượt, cần fine-tune `yolo11n` với ảnh camera Pi 4 có gán nhãn bbox các cặp viên sát nhau.

### Đề xuất cho tầng Recognizer (chọn theo mục tiêu Pi 4)

1. **Nhanh nhất, nhẹ nhất cho model đơn lẻ:** **`convnext_femto` (288 px hoặc 336 px)** (`19,29 MiB` ONNX, **`6,92–9,94 ms`** PC ORT — **nhanh hơn ~6,3–9,1×** so với `dinov2_small` 62,86 ms), đạt `94,17–94,42%` F1 trên VAIPE11 và `30/30` trên `captured5`.
2. **Đơn lẻ cân bằng chất lượng cao:** **`convnext_nano` (288 px)** (`58,40 MiB` ONNX, `20,97 ms` PC ORT — nhanh hơn ~3,0× `dinov2_small`), đạt **97,46% acc / 95,20% F1** trên VAIPE11 và đồng thuận cao nhất với `dinov2_base` trên `multipill` (`121/139`).
3. **Cascade dùng ngay 2 file sẵn có trong gói Pi 4:** **`Cascade(mobileclip2_s0 → dinov2_small_336, p < 0,95)`** — chỉ gọi `dinov2_small` cho **2,93%** ca chưa chắc (~16 ms TB), nâng F1 VAIPE11 từ `94,21% → 95,13%`.
4. **Cascade chất lượng đỉnh vượt `dinov2_small` / `dinov2_base`:** **`Cascade(convnext_femto_336 → dinov2_small_336, p < 0,95)`** (`95,92% F1`, gọi M2 `6,58%`, ~14,1 ms TB) hoặc **`Cascade(convnext_nano_288 → dinov2_small_336, p < 0,95)`** (**`98,42% acc / 96,56% F1`**, gọi M2 `5,59%`, ~24,5 ms TB).

### Đề xuất cho tầng Defect (chọn theo mục tiêu Pi 4)

1. **Cân bằng tốt nhất tốc độ + chất lượng (dùng ngay 2 file ONNX sẵn có trong gói Pi 4):** **`Cascade(effnet_b2 → effnet_v2s)`** (`gate = 0,25`, `mean ≥ 0,45`). Viên sạch (`p1 < 0,25`, ~98,8% mẫu VAIPE) chỉ chạy mình `effnet_b2` (~6,9 ms PC ORT), ca nghi ngờ mới gọi thêm `effnet_v2s` kiểm chứng; đạt **PV F2 = 94,95%**, **pillQC F2 = 88,79%**, **VAIPE FA = 0,2% (1/500)**, **Cap 30f = 5/5 TP · 2/25 FP**. *(Lưu ý giữ thêm ~77 MiB session `effnet_v2s` nếu chạy `Predictor`.)*
2. **Đơn lẻ nhanh & mạnh nhất trên bộ chuẩn:** **`effnet_b2` (256 px)** (`29,36 MiB`, `~6,0–6,9 ms` PC ORT, **PV F2 = 94,95%**, **pillQC F2 = 89,86%**; nếu bật thêm TTA 4 góc lên **96,00% / 93,61%**). Nhược điểm: bị 5/25 FP ở `2.betahistin24at` trên 30 frame captured.
3. **Đơn lẻ sạch nhất trên ảnh tự chụp (`captured`) & VAIPE:** **`effnet_v2s` (224 px)** (`77 MiB`, `15,72 ms` PC ORT) — đạt **5/5 TP · 0/25 FP (100%)** trên Cap 30f và **0/500 FA** trên VAIPE, chấp nhận hụt hơn ở `pillQC` (`75,24%`).
4. **Chất lượng tổng hợp cao nhất (không ưu tiên tốc độ tối đa):** **`effnet_v2s + convnext_nano_256` (`mean ≥ 0,40`)** (`32,1 ms` PC ORT) — đạt **PV F2 = 96,00%**, **pillQC F2 = 80,49% (0 FP)**, **VAIPE FA = 0,6%**, **Cap 30f = 5/5 TP · 0/25 FP (100%)**; hoặc dạng Cascade để giảm số lần gọi model 2.
5. **Nếu ưu tiên tốc độ tối đa cho model đơn lẻ:** **`efficientnet_b0` (224 px)** (`15,29 MiB`, `~3,1–3,6 ms` PC ORT, **PV F2 = 94,13%**, **VAIPE FA = 1,2%**), đánh đổi `pillQC` giảm còn `74,77%`.

> **Khuyến nghị dữ liệu:** Dù chọn model nào ở trên, nguyên nhân gốc của báo nhầm trên Pi 4 vẫn là thiếu ảnh chụp trực tiếp từ camera/buồng chụp của Pi 4. Khi có ~50–100 ảnh/loại thuốc từ buồng chụp Pi 4 (cả `normal` lẫn `defective` trên cùng nền/ánh sáng), fine-tune lại `effnet_b2` (hoặc `efficientnet_b0`) trên dữ liệu đó sẽ cải thiện ổn định hơn mọi tinh chỉnh offline.

## So sánh YOLO11n và YOLO26n cho Pi 4

Mở [notebook theo dõi hai detector nano](notebooks/so-sanh-yolo11n-yolo26n.ipynb). Full suite lưu tại `model/runs/detector/nano_pill_comparison_20261125/`; mỗi model có log, results.csv, checkpoint, đánh giá count/AP và ONNX riêng. Smoke ở thư mục khác, không dùng triển khai.

Runner: `.venv/bin/python model/scripts/run_nano_pill_suite.py --epochs 30 --batch 8 --workers 4`. Đợt này đang chạy tuần tự, không khởi chạy trùng. Nếu lỗi/ngắt, đọc log rồi dùng cùng lệnh với `--resume`. Checkpoint cũ YOLOv7 không bị thay.

Tốc độ máy train không đại diện Pi 4. ONNX FP32 được kiểm tra load/forward trên host; decoder YOLO11 raw và YOLO26 NMS-free khác nhau. NCNN/INT8 và tốc độ Pi thật chưa được đo ở bước này.

## Đếm nhiều viên và mảnh rời trong ảnh

Quy tắc: mỗi viên hoặc mỗi mảnh rời tính **1**; hai mảnh rời tính **2**. Không dùng model defect để loại mảnh khỏi bộ đếm. Đây là đếm theo ảnh, không cộng dồn video.

- [Notebook đo đếm và xem ảnh lỗi](notebooks/dem-vien-va-manh-vo.ipynb).
- [Baseline VAIPE và giới hạn](reports/counting-yolov7-baseline-20261124/README.md): 98,945% exact count, 98,031% exact objects; chưa chứng minh đạt 99% trên camera.
- Đếm ảnh/thư mục: `.venv/bin/python model/scripts/count_pills_image.py --input PATH` (từ root). Lưu JSON và PNG đánh số riêng từng đối tượng trong `model/runs/counting/`.
- Nhãn camera đang ở bản nháp `data/captured/counting/annotation_draft.json`, chưa duyệt; không dùng dự đoán làm GT.

Bộ đếm này chạy độc lập, chưa thay quy tắc xử lý một viên của pipeline máy cũ. Muốn nghiệm thu cần test camera mới có nhãn từng viên/mảnh và các ca chạm nhau, mảnh nhỏ, nền trống.

### Hiệu chuẩn và bộ ảnh multipill

- [Kết quả confidence/NMS trên VAIPE](reports/counting-calibration-20261124/README.md): chọn bằng validation, so baseline/selected cùng protocol runtime. Dự đoán benchmark cũ có protocol khác.
- [Camera multipill và bộ lọc vụn phát triển](reports/counting-multipill-20261124/README.md): nhãn9/10/11 viên từ thư mục do người dùng xác nhận; không tăng confidence lên.70 vì bỏ sót nhiều hơn.
- Tùy chọn `--suppress-dust` giữ confidence mặc định.25 và gắn cờ ứng viên vụn bị loại để review. Bộ14 ảnh đã dùng thiết kế rule nên14/14 chỉ là kết quả phát triển, cần test phiên mới.

## Notebook cải tiến nhận diện 50 lớp

Mở [`notebooks/cai-tien-dinov2-50-lop.ipynb`](notebooks/cai-tien-dinov2-50-lop.ipynb) với kernel `.venv` của dự án. Notebook có audit dữ liệu, cấu hình ablation, log, đường cong và bảng chọn mô hình bằng validation. Mục 6–7 đọc trực tiếp kết quả đã lưu để theo dõi trong lúc train.

Công cụ notebook: `.venv/bin/python -m pip install -r model/requirements-notebook.txt` (chạy từ root dự án; giữ môi trường PyTorch/CUDA đang dùng). Script train: `model/scripts/dinov2_50class_ablation.py --help`. Mỗi run lưu riêng trong `model/runs/recognition/dinov2_50class_ablation_20261124/`, không ghi đè checkpoint gốc. Đây là huấn luyện tiếp từ checkpoint 50 lớp, không phải train từ đầu. Test chỉ đánh giá sau khi chốt cấu hình bằng validation.

## Chạy lại detector

YOLOv7 vẫn là nguồn ROI hiện tại: xem [hướng dẫn dựng môi trường và chọn CUDA/CPU](DETECTOR-SETUP.md). Lệnh train hỗ trợ `--device auto`, `--device cuda` và `--device cpu`; chạy `scripts/train_yolov7_detector.sh --help` để xem toàn bộ tham số, kể cả `--resume`.

Đã chạy YOLO11s làm đối chứng trên cùng split VAIPE. Xem [kết quả trong báo cáo tổng hợp](reports/BAO-CAO-TIEN-DO-AI.md) và [cách train, resume, đánh giá YOLO11s](YOLO11-SETUP.md).

## Cấu trúc

- `configs/recognition/`: cấu hình các biến thể nhận diện viên có đúng loại được chọn cho mẻ hay không.
- `configs/defect/`: cấu hình các biến thể phát hiện viên nguyên, sứt hoặc vỡ.
- `src/common/`: đọc dữ liệu, tiền xử lý và đo lường dùng chung.
- `src/recognition/`, `src/defect/`: mã của từng bài toán; các mô hình khác nhau nằm trong từng nhánh này.
- `scripts/`: lệnh chuẩn bị dữ liệu, huấn luyện, đánh giá và chạy thử khi bắt đầu viết mã.
- `runs/recognition/`, `runs/defect/`: kết quả **từng lần chạy**; mỗi lần chạy tạo một thư mục riêng gồm cấu hình đã dùng, log, chỉ số, dự đoán và trọng số. Không ghi đè lần chạy cũ.
- `reports/`: bảng so sánh các lần thử trên cùng bộ kiểm tra.

## Quy ước thử nghiệm

Đặt tên lần chạy, ví dụ `runs/recognition/2026-10-24_mobilenetv3_v1/`. Lưu bản cấu hình, phiên bản dữ liệu/split, seed, metric và checkpoint vào cùng thư mục. Đánh giá các biến thể trên **cùng tập test**; không chọn mô hình bằng kết quả test. Trọng số lớn và dữ liệu không nên commit lên Git.

Đường dữ liệu dùng chung: `../data/`. VAIPE và PharmaVision đã được tải vào `../data/external/`; dữ liệu gốc được giữ ở chế độ chỉ đọc trong quá trình chuẩn bị manifest và split.

### YOLO11n với ROI tự động để đếm viên chạm nhau

Notebook đã có kết quả: [dem-thuoc-yolo11n-roi.ipynb](notebooks/dem-thuoc-yolo11n-roi.ipynb).

```bash
.venv/bin/python model/scripts/count_pills_nano.py --refine-roi --folder-labels --device 0 --output /tmp/multipill-roi-run
```

`--folder-labels` chỉ dành cho thư mục nhãn `N-vien`; bỏ cờ này khi suy luận ảnh thông thường. Mặc định không bật ROI; dùng `--device cpu` khi không có CUDA. Kết quả 14/14 trên multipill là kết quả phát triển, chưa phải độ chính xác camera độc lập. Chưa thay pipeline Pi4. Chạy đối chứng validation bằng `model/scripts/evaluate_nano_roi_validation.py`.
