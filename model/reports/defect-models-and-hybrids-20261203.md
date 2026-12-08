# Thử nghiệm các model Defect mới và Logic xử lý kết hợp (2026-12-03)

**Mục tiêu:** Tìm cách cải thiện chất lượng tầng kiểm lỗi (Defect) — đặc biệt lỗi báo nhầm trên ảnh tự chụp (`captured`) và khả năng tổng quát hóa — bằng cách thử thêm 3 kiến trúc mới (`convnext_nano`, `mobilenetv4_conv_medium`, `resnet34d`) và kết hợp các logic xử lý (`TTA 4 góc`, `pad_to_square`, `Ensemble`, `Cascade 2 bước`, `mask_others`).

---

## 1. So sánh 7 model đơn lẻ (ONNX FP32, ngưỡng `0,40`)

Đo đồng thời trên 4 tập dữ liệu:
- **PharmaVision test (`200`):** 100 normal + 100 defective
- **pillQC (`192`):** 149 normal + 43 chip (chuyển miền)
- **VAIPE val (`500`):** 500 ROI normal (đo báo nhầm trên viên có rãnh/chữ)
- **Captured video test (`30`):** 25 normal + 5 defective (từ `eval_video_test_3layers.py`)

| Model | Input | ONNX (MiB) | PC ORT (ms) | PV test F2 | pillQC F2 | VAIPE FA (500) | Captured 30f (TP / FP) |
|---|---|---:|---:|---:|---:|---:|---|
| `effnet_b2` *(mặc định Pi)* | 256 | 29,36 | 6,89 | 94,95% | **89,86%** | 5 (1,0%) | 5/5 TP · **5/25 FP** *(toàn `betahistin24at`)* |
| `effnet_v2s` *(cũ trong Pi)* | 224 | 77,0 | 15,72 | 91,46% | 75,24% | **0 (0,0%)** | **5/5 TP · 0/25 FP (100%)** |
| `convnext_nano_256` *(mới)* | 256 | 57,10 | 16,43 | 92,45% | 84,11% | 9 (1,8%) | 4/5 TP · 4/25 FP |
| `resnet34d_256` *(mới)* | 256 | 81,26 | 19,75 | 89,72% | 79,33% | 7 (1,4%) | 5/5 TP · 6/25 FP |
| `effnet_b0_224` | 224 | 15,29 | **3,59** | 94,13% | 74,77% | 6 (1,2%) | 5/5 TP · 5/25 FP |
| `convnext_atto_224` | 224 | 12,93 | 4,17 | 84,65% | 73,81% | 20 (4,0%) | **5/5 TP · 0/25 FP** |
| `mnv4_med_256` *(mới)* | 256 | 32,09 | 5,30 | 72,16% | 67,24% | 39 (7,8%) | 5/5 TP · 11/25 FP |
| `convnext_femto_224_cr1` *(mới, `cap_repeat=1`)* | 224 | 18,49 | 4,61 | 90,46% | 80,65% | 6 (1,2%) | 5/5 TP · 4/25 FP |
| `effb2_224_cr1` *(mới, `cap_repeat=1`)* | 224 | 29,36 | 6,25 | 93,75% | 92,76% | 5 (1,0%) | 5/5 TP · 5/25 FP |
| `effb2_224_nocap` *(mới, `--captured none`)* | 224 | 29,36 | 6,25 | 92,11% | **94,04%** | 3 (0,6%) | 4/5 TP · 7/25 FP |

**Phát hiện chẩn đoán quan trọng:**
- Việc bỏ `captured` (`effb2_224_nocap`) giúp `pillQC` đạt **94,04% F2**, nhưng vẫn giữ `5/5 FP` trên `2.betahistin24at` ở video captured (và phát sinh thêm 2 FP trên `3.neuropyl800`, mất 1 TP trên `0.pracetam800`). Điều này chứng minh lỗi trên `2.betahistin24at` không chỉ do background của 44 ảnh pilot, mà do bản thân `EfficientNet-B2` + synthetic/color aug nhạy quá mức với kết cấu bề mặt viên tròn nhỏ bóng này — trong khi `effnet_v2s` (không dùng synthetic/color aug) lại sạch hoàn toàn (`0/25 FP` trên captured và `0/500 FA` trên VAIPE).
- **Thử ONNX Dynamic INT8 (`QUInt8`):** giảm dung lượng ~3,7× nhưng **chậm hơn 1,6×–4,5×** trên CPU (`effnet_b2`: 8,3 → 37,3 ms; `convnext_femto_288`: 9,3 → 25,3 ms; `yolo11n`: 26,1 → 43,3 ms). Vì vậy **không dùng Dynamic INT8 ONNX**, giữ FP32.
- `effnet_b2` mạnh nhất trên `pillQC` (`89,86%`) nhưng bị **5/25 FP** trên tập video `captured` (100% ca báo nhầm nằm ở `2.betahistin24at` bình thường). Trên 14 ảnh `multipill`, `effnet_b2` cũng gắn nhãn `DEFECTIVE` tới **41/50** viên `2.betahistin24at` (`effnet_v2s` là 35/50).
- `effnet_v2s` sạch hoàn toàn trên `VAIPE val` (`0/500`) và `Captured 30f` (`0/25 FP`, `5/5 TP`), nhưng yếu hơn trên `pillQC` (`75,24%`).

---

## 2. Kết quả thử các Logic xử lý kết hợp

### A. TTA 4 góc (`orig + hflip + vflip + rot180`) & `pad_to_square`
- **`effnet_b2 + TTA4`:** nâng **PV test F2 `94,95% → 96,00%`**, **pillQC F2 `89,86% → 93,61%`** (cao nhất mọi cấu hình), VAIPE FA `5 → 4/500`. Tuy nhiên **vẫn giữ 5/25 FP** trên `2.betahistin24at` ở captured (vì model đơn lẻ bị lệch có hệ thống với loại này ở mọi góc xoay).
- **`pad_to_square`:** không cải thiện đồng đều (với `convnext_nano` làm giảm captured FP `4 → 0` nhưng giữ 4/5 TP; với `effnet_b2` làm giảm captured TP `5 → 4/5`).
- **Tái sử dụng embedding Stage-2 (`convnext_femto` 288 px) làm anomaly score:** không tách được lỗi nhỏ (`0.pracetam800 defective` có khoảng cách cosine tới mẫu bình thường chỉ `0,021–0,046`) vì bộ nhận diện học bất biến với khuyết tật.

### B. Ghép đôi 2 model khác kiến trúc (Ensemble & Cascade 2 bước)
Trong cơ chế **Cascade (`gate = 0,25`)**, Model 1 chạy trước; nếu `p1 < 0,25` thì kết luận ngay `NORMAL` (không gọi Model 2), chỉ khi `p1 ≥ 0,25` mới gọi Model 2 và lấy trung bình `(p1 + p2)/2`:

| Tổ hợp & Rule | PC ORT tối đa | Tỷ lệ gọi M2 (VAIPE / Cap) | PV test F2 (TP/FP) | pillQC F2 (TP/FP) | VAIPE FA (500) | Captured 30f (TP / FP) |
|---|---:|---|---:|---:|---:|---|
| **`effnet_v2s + convnext_nano_256` (`mean >= 0,40`)** | 32,1 ms | 100% | **96,00%** (96/4) | 80,49% (33/0) | 3 (0,6%) | **5/5 TP · 0/25 FP (100%)** |
| `Cascade(effnet_v2s → convnext_nano, mean >= 0,40)` | ~16–32 ms | 0,0% / 16,7% | 91,84% (90/0) | 76,35% (31/0) | **0 (0,0%)** | **5/5 TP · 0/25 FP (100%)** |
| `Cascade(convnext_nano → effnet_v2s, mean >= 0,40)` | ~16–32 ms | 2,6% / 30,0% | 93,56% (93/4) | 80,49% (33/0) | 3 (0,6%) | **5/5 TP · 0/25 FP (100%)** |
| **`Cascade(effnet_b2 → effnet_v2s, mean >= 0,45)`** *(có sẵn trong gói Pi)* | ~7–22 ms | **1,2% / 33,3%** | **94,95%** (94/1) | **88,79%** (38/4) | **1 (0,2%)** | **5/5 TP · 2/25 FP** |

---

## 3. Khuyến nghị thực tế cho Pi 4

1. **Có thể dùng ngay với các file ONNX sẵn có trong bundle Pi 4 (không cần tải/train thêm):**
   - Dùng **Cascade `effnet_b2 → effnet_v2s` (`gate=0,25`, `mean >= 0,45`)**: giảm VAIPE FA `5 → 1/500`, giảm Captured FP `5 → 2/25` (giữ `5/5 TP`), giữ `pillQC F2 = 88,79%` và `PV F2 = 94,95%`, trong khi phần lớn viên bình thường chỉ chạy mình `effnet_b2` (~6,9 ms PC ORT).
2. **Nếu ưu tiên độ sạch tuyệt đối trên `captured` (0 FP) và `PV test` cao nhất (96,00% F2):**
   - Dùng tổ hợp **`effnet_v2s + convnext_nano_256` (`mean >= 0,40`)** (hoặc dạng Cascade `convnext_nano → effnet_v2s`): đạt **100% (5/5 TP, 0/25 FP)** trên `Captured 30f`, **0/149 FP** trên `pillQC`, và **3/500 FA** trên `VAIPE`.
3. **Điểm giới hạn gốc vẫn nằm ở dữ liệu buồng chụp thật:** dù kết hợp model giúp sửa toàn bộ lỗi trên 30 frame video test hiện có, tổng dữ liệu `captured` hiện chỉ có `34 normal + 10 defective` ảnh điện thoại (và `betahistin24at` bị lệch nền giữa mẫu `o` và `x`). Muốn chất lượng Defect ổn định bền vững trên Pi 4, vẫn cần thêm ảnh chụp trực tiếp từ camera/buồng chụp của Pi 4.
