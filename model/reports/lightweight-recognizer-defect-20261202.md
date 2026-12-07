# So sánh các model gọn–nhanh cho Recognizer và Defect (2026-12-02)

**Mục tiêu:** Tìm kiến trúc thay thế nhẹ và nhanh hơn cho Raspberry Pi 4 ở cả hai tầng Recognizer (so với `dinov2_small` và `mobileclip2_s0`) và Defect (so với `effnet_b2`), chạy trên GPU theo đúng protocol hiện có của repo. **Chưa thay đổi bundle Pi 4 mặc định** (`model/runs/pi4/captured5_fp32/`).

> **Lưu ý số đo thời gian:** Toàn bộ cột `PC ORT (ms)` đo trên PC CPU (ONNX Runtime FP32, `threads=4`, batch 1, median 30 lượt sau 5 lượt warmup), dùng để xếp hạng tương đối giữa các model; **chưa đo trên Raspberry Pi 4 thật**.

---

## 1. Tầng Recognizer (VAIPE 11 lớp → Captured 5 lớp)

- **VAIPE 11 lớp:** `6.984` train / `2.524` validation ROI, 20 epoch, 4 paired views, seed `20261125`, `224×224` `pad_to_square` + 6D geometry fusion + `CosineClassifier`, chọn `best.pt` theo validation macro F1 (không mở test).
- **Captured 5 lớp:** fine-tune 6 epoch cố định trên `34` ảnh `normal`, kiểm tra hồi quy trên `30` frame lịch sử, xuất ONNX FP32.
- Run lưu tại: `model/runs/recognition/lightweight_encoders_vaipe11_20261202/` và `model/runs/recognition/captured5_lightweight_20261202/`.

| Model | Input | Tham số (cap5) | ONNX (MiB) | VAIPE11 Val Acc | VAIPE11 Val F1 | Cap5 30 frames | PC ORT (ms) | Tốc độ so với DINOv2-S |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dinov2_small` *(mốc mặc định Pi)* | 336 | 22,35M | 85,39 | 98,06% | 95,70% | 30/30 | 62,86 | 1,0× |
| `mobileclip2_s0` *(mốc nhẹ Pi)* | 256 | 11,68M | 44,76 | 97,39% | 94,21% | 30/30 | 14,11 | 4,5× |
| **`convnext_femto`** *(288 px, `lr=1e-4`, cải tiến)* | 288 | **5,04M** | **19,29** | **97,23%** | **94,17%** | **30/30** | **6,92** | **9,1×** |
| `convnext_femto` *(224 px, `lr=3e-5`)* | 224 | 5,04M | 19,29 | 96,95% | 93,73% | 30/30 | 4,43 | 14,2× |
| `mobilenetv4_hybrid_medium` *(mới)* | 224 | 10,46M | 39,90 | 95,52% | 91,34% | 30/30 | 4,49 | 14,0× |
| `efficientformerv2_s1` *(mới)* | 224 | 5,86M | 22,35 | 93,78% | 89,60% | 28/30 | 4,68 | 13,4× |

### Kết luận tầng Recognizer
- **`convnext_femto` nổi bật nhất:** chỉ **5,04M** tham số (19,29 MiB ONNX), VAIPE11 macro F1 đạt **93,73%** (tiệm cận `mobileclip2_s0` 94,21% và vượt `mobilenetv3_large` 336 px 92,55% trước đây), đạt **30/30** trên `captured5` và chạy ONNX CPU chỉ **4,43 ms/crop** (nhanh hơn **~14,2×** so với `dinov2_small` và **~3,2×** so với `mobileclip2_s0`).
- `mobilenetv4_hybrid_medium` cũng nhanh (~4,49 ms) nhưng nặng gấp đôi tham số và kém `convnext_femto` 2,39 điểm F1 trên VAIPE11.
- `efficientformerv2_s1` yếu hơn cả trên VAIPE11 (89,60%) lẫn `captured5` (28/30, nhầm 2 mẫu `3.neuropyl800` sang `2.betahistin24at`).

---

## 2. Tầng Defect (PharmaVision + VAIPE + Captured)

- **Công thức train:** đúng cấu hình `effb2_aug_nb25_s2_20261125` (`--vaipe --epochs 25 --lr 3e-4 --batch-size 16 --seed 2 --final --captured all --cap-repeat 4 --color-aug --neighbor-p 0.25 --synth-p 0.3 --crop-scale 0.8`), chỉ đổi `--size 224`.
- **Đánh giá giữ riêng (ngưỡng `0.40`, ONNX FP32):** PharmaVision test (`200`), pillQC `chip` vs `normal` (`192`), VAIPE validation `normal` (`500` mẫu đầu).
- Kết quả JSON tổng hợp: `model/runs/defect/lightweight_comparison_20261202.json`.

| Model | Input | Tham số | ONNX (MiB) | PV test Recall / FA / F2 | pillQC Recall / FA / F2 | VAIPE val FA (500) | PC ORT (ms) |
|---|---|---:|---:|---|---|---|---:|
| **`effnet_b2`** *(mốc mặc định Pi)* | 256 | 7,70M | 29,36 | **94,0% / 1,0% / 94,95%** | **90,7% / 4,0% / 89,86%** | 1,0% (5) | 6,03 |
| `efficientnet_b0` *(256 px + teacher B2, cải tiến)* | 256 | 4,01M | 15,29 | 91,0% / 1,0% / 92,48% | 76,7% / 8,0% / 76,04% | **0,2%** (1) | 5,93 |
| **`efficientnet_b0`** *(224 px)* | 224 | 4,01M | 15,29 | 93,0% / 1,0% / 94,13% | 74,4% / 6,7% / 74,77% | 1,2% (6) | **3,09** |
| `convnext_atto` *(mới)* | 224 | 3,38M | 12,93 | 86,0% / 22,0% / 84,65% | 72,1% / 4,7% / 73,81% | 4,0% (20) | 4,01 |
| `mobilenetv4_conv_small` *(mới)* | 224 | 2,50M | 9,49 | 65,0% / 52,0% / 62,86% | 88,4% / 91,3% / 54,91% | 10,2% (51) | 0,92 |

### Kết luận tầng Defect
- **`effnet_b2` vẫn giữ vị trí số 1 về chất lượng tổng thể**, đặc biệt ở khả năng chuyển miền sang `pillQC` (F2 **89,86%** so với **74,77%** của `efficientnet_b0`), và bản thân `effnet_b2` trên PC ORT chỉ mất ~6,03 ms/crop (không phải nút thắt chính như `dinov2_small` 62,86 ms).
- **`efficientnet_b0`** là phương án dự phòng hợp lý nếu Pi 4 cần tiết kiệm thêm RAM/tốc độ ở tầng Defect: nhẹ hơn ~2× (15,29 MiB), nhanh hơn ~2× (3,09 ms), gần ngang `effnet_b2` trên PharmaVision test (F2 94,13%) và VAIPE val FA (1,2%), chỉ đánh đổi khả năng tổng quát sang `pillQC`.
- `convnext_atto` và `mobilenetv4_conv_small` báo nhầm quá cao khi dùng chung lịch `lr=3e-4` / 25 epoch.

---

## 3. Đề xuất bước tiếp theo
1. **Ứng viên sáng giá nhất để đưa vào thử nghiệm trên Pi 4:** giữ `yolo11n` + `effnet_b2` (hoặc thêm `efficientnet_b0` làm tùy chọn nhẹ) và **bổ sung `convnext_femto`** vào `model/deploy/pi4/` (vừa nhẹ 19,29 MiB, nhanh hơn ~14× so với `dinov2_small`, vừa giữ 30/30 trên `captured5` và 93,73% F1 trên VAIPE11).
2. Nếu bạn đồng ý, bước tiếp theo có thể xuất `convnext_femto` (và tùy chọn `efficientnet_b0`) vào bundle Pi 4 (vẫn giữ nguyên các model cũ), chạy test `model/deploy/pi4`, rồi kiểm tra độ trễ thực tế trên Pi 4.
