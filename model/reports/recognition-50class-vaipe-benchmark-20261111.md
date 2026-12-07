# Báo Cáo Thực Nghiệm: Nhận Diện Mở Rộng 50 Lớp Thuốc VAIPE (Đa Dạng Hình Thái & Cụm Dễ Nhầm Lẫn)

**Ngày thực nghiệm:** 11/11/2026  
**Phần cứng thực thi:** NVIDIA GeForce RTX 5060 Ti 16GB (CUDA, `torch.bfloat16`)  
**Dữ liệu tách riêng:** [`data/processed/vaipe/recognition/yolov7_50class/`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/processed/vaipe/recognition/yolov7_50class/export-report.json) *(tổng **20.697 ảnh crop ROI** từ detector YOLOv7: 11.860 train / 4.360 validation / 4.477 held-out test)*  
**Model chính (50 lớp):** [`model/runs/recognition/dinov2_scale_aware_50class/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/dinov2_scale_aware_50class/best.pt) *(335 MB, Epoch 12/12)*  
**Model đối chứng (50 lớp):** [`model/runs/recognition/resnet50_50class_baseline/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/resnet50_50class_baseline/best.pt) *(91 MB, Epoch 10/10)*

---

## 1. Chiến Lược Lựa Chọn 50 Lớp Thuốc VAIPE

Trong tổng số 108 nhãn của VAIPE, trước tiên loại bỏ **Class `107`** (nhãn gom chung 8.328 mẫu "thuốc lạ/ngoài danh mục", không phải một loại thuốc đồng nhất). Trên 107 nhãn đơn thuốc còn lại sau khớp hộp YOLOv7 (`IoU ≥ 0.5`):

1. **Đảm bảo đầy đủ 3 tập đánh giá độc lập (`train / validation / test` không trùng `group_id`):**
   - Chọn toàn bộ **49 lớp** đạt điều kiện chặt trên cả 3 tập (`train ≥ 20`, `validation ≥ 5`, `test ≥ 5`).
   - Bổ sung **Class `90`** (`train=75`, `validation=7`, `test=4`) để hoàn thiện cụm "sinh ba" viên thuôn trắng có rãnh siêu giống nhau **`{89, 90, 99}`** (độ tương đồng centroid DINOv2 lên tới `0.952`), nâng tổng quy mô bài toán lên đúng **50 lớp**.
2. **Phân tích đa dạng hình thái & chủ động giữ các cụm dễ nhầm lẫn nhất:**
   - Theo thống kê hình học từ `train.csv`: **20 lớp dạng tròn** (`AR < 1.18`), **27 lớp oval/nang/thuôn** (`1.18 ≤ AR < 1.65`) và **3 lớp nang dài** (`AR ≥ 1.65`), trải đều trên toàn bộ **11 lớp cũ** (`[2, 7, 10, 43, 46, 51, 64, 70, 89, 91, 99]`) cùng **39 lớp mới**.
   - **6 nhóm hình thái & cặp cạnh tranh điển hình:**
     1. **Viên nang 2 màu Ấm** (`{10, 2, 8, 43, 24}`): nâu-vàng, cam-vàng, vàng-trắng (độ tương đồng `0.945–0.958`).
     2. **Viên nang Đỏ/Cam-Xám & Xanh** (`{19, 105, 34, 26, 61}`): bộ ba đỏ/cam-xám cực kỳ giống nhau `{19, 105, 34}` (`sim=0.940`), xanh lá-trắng `{26}` (`sim=0.954` với `19`) và xanh dương 2 tông `{61}`.
     3. **Viên nén thuôn trắng có rãnh / dập chữ** (`{89, 99, 90, 27, 38, 79, 1, 60}`): cụm `89 vs 99 vs 90`, `38` (*DIA 30*), `79` (*MH*), `1 vs 60` (`sim=0.931`).
     4. **Viên nén tròn trắng/kem khó nhất** (`{7, 46, 47, 70, 51, 59, 81, 80, 54, 55, 73, 74, 75}`): bao gồm cặp song sinh dập số **`5`** (`46 vs 47`, `diag 0.135 vs 0.124`), cặp dập **`F 250 / 231 / 750 / 352`** (`51, 59, 81, 80`), cặp dấu cộng `+` (`73 vs 75`, `sim=0.945`), và tam giác dễ nhầm cũ `{7, 46, 70}`.
     5. **Hình dáng đặc biệt, Viên màu & Softgel tối** (`{31, 41, 50, 6, 40, 95, 30, 84, 67, 97, 93, 64, 104}`): 2 viên **hình trái tim** (`31` vàng vs `41` hồng nhạt), 1 viên **tam giác** (`50`), cặp tròn cam (`6 vs 40`), 2 softgel oval nâu đen (`67 vs 97`), softgel tím (`93`), đen tròn (`64`), nâu dài (`104`).
     6. **Nhóm đặc trưng riêng biệt khác** (`{29, 37, 87, 91, 92, 106}`).

### Danh mục trực quan toàn bộ 50 lớp VAIPE đã chọn
![Danh mục 50 lớp VAIPE](figures-step-results/vaipe_50class_catalog.png)

---

## 2. Kiến Trúc Huấn Luyện & Thiết Lập Đối Chứng

Cả hai mô hình đều được huấn luyện và đánh giá trên cùng bộ `train / validation / test` của [`yolov7_50class/`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/processed/vaipe/recognition/yolov7_50class/export-report.json) bằng script [`model/scripts/train_recognition_50class.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/train_recognition_50class.py) (chọn checkpoint tốt nhất theo **Validation Macro F1**, **không chạm vào tập Test** trong lúc huấn luyện):

| Thành phần | ResNet-50 Baseline (Đối chứng) | **Scale-Aware DINOv2 ViT-B/14 (Model Chính)** |
| :--- | :--- | :--- |
| **Backbone & Trọng số** | `ResNet-50` (`IMAGENET1K_V2`, full fine-tune) | `DINOv2 ViT-B/14` (`unfreeze_blocks=6`, `[CLS + Mean + Max]` Pooling = 2.304 chiều) |
| **Xử lý hình học** | `Resize(352×352)` -> Crop `320×320` *(mất tỷ lệ & kích thước)* | **Letterbox Square Padding** + Resize `336×336` *(bảo toàn hình dạng 100%)* |
| **Siêu dữ liệu kích thước** | Không có | **Physical Scale Encoder** (6 thông số `w_rel, h_rel, rel_diag, rel_area, AR, log_px_diag` chuẩn hóa Z-score -> 64 chiều) |
| **Bộ phân loại & Cân bằng** | Linear Head `2048 -> 50` + Standard Cross-Entropy | **Cosine Classifier** (`576 -> 50`) + Balanced Sampler (`p=0.45`) + Mild Class Weights (`p=0.30`) + Label Smoothing `0.05` |
| **Số epoch & Thời gian GPU** | 10 epochs (`~60s/ep`, tổng **10.10 phút**) | 12 epochs (`~115s/ep`, tổng **22.96 phút**) |

---

## 3. Kết Quả Thực Nghiệm Tổng Thể (50 Lớp)

Đánh giá bằng Horizontal-Flip TTA trên toàn bộ **4.360 ảnh Validation** và **4.477 ảnh Held-out Test**:

| Mô Hình | Validation Top-1 Acc | Validation Macro F1 | Validation Top-5 Acc | **Test Top-1 Acc** | **Test Macro F1** | Test Top-5 Acc | Tổng Số Lỗi (Test) | Số Lớp F1 ≥ 99% (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50 Baseline** *(ep=10)* | 93.51% | 88.27% | 99.20% | 91.62% | 84.60% | **98.93%** | 375 / 4.477 | 9 / 50 *(7 lớp 100%)* |
| **Scale-Aware DINOv2** *(ep=12)* | **96.28%** | **93.91%** | **99.24%** | **94.17%** | **89.60%** | 98.46% | **261 / 4.477** | **22 / 50** *(14 lớp 100%)* |
| **Chênh lệch cải thiện** | **+2.77%** | **+5.64%** | +0.04% | **+2.55%** | **+5.00%** | -0.47% | **Giảm 30.4% lỗi Test** *(42.8% lỗi Val)* | **+13 lớp** *(tăng gấp 2.4 lần)* |

### Tiến trình hội tụ của Scale-Aware DINOv2 qua 12 Epochs (Validation không TTA)
- Epoch 1 khởi điểm đạt ngay **94.22% Acc / 90.74% Macro F1** (vượt qua cả mức đỉnh epoch 10 của ResNet-50 là 93.33% Acc / 87.57% Macro F1).
- Tiếp tục tăng ổn định lên **96.12% Acc / 93.55% F1** ở Epoch 7 và đạt đỉnh **96.22% Acc / 93.84% F1** ở Epoch 12 (sau TTA đạt **96.28% Acc / 93.91% F1**).

---

## 4. Phân Tích Chuyên Sâu Theo Nhóm Hình Thái & Cặp Giống Nhau

### A. So sánh Mean F1-Score theo 6 nhóm hình thái trên tập Test (4.477 mẫu)

| Nhóm Thuốc (50 Lớp) | Thành phần Class ID | ResNet-50 Mean F1 | **Scale-Aware DINOv2 Mean F1** | Cải Thiện | Nhận Xét Chính |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **1. Nang 2 màu Ấm** | `10, 2, 8, 43, 24` | **96.78%** | 96.06% | -0.71% | Các lớp chính `10, 2` đạt **100%**, `8` đạt **99.43%**, `43` đạt **97.56%**; `24` (N_test=20) bị lấn bởi mẫu nhầm từ `105` |
| **2. Nang Đỏ/Cam-Xám & Xanh** | `19, 105, 34, 26, 61` | **98.02%** | 94.53% | -3.48% | `19, 34, 26, 61` đạt **99.15%–99.66%**; riêng `105` (chỉ 25 train) mất 8/20 sang `24` |
| **3. Thuôn trắng rãnh / dập chữ** | `89, 99, 90, 27, 38, 79, 1, 60` | 77.64% | **86.09%** | **+8.45%** | `27, 38, 79` đạt **100%**; `89` **96.50%**, `99` **95.36%**, `90` tăng vọt **53.33% → 88.89%** |
| **4. Tròn trắng/kem dễ nhầm** | `7, 46, 47, 70, 51, 59, 81, 80, 54, 55, 73, 74, 75` | 78.22% | **81.25%** | **+3.04%** | `51, 54, 55, 81` đạt **100%**; cặp song sinh số `5` (`46 vs 47`) và `70 vs 7` vẫn là điểm nghẽn lớn nhất |
| **5. Hình đặc biệt & Softgel/Màu** | `31, 41, 50, 6, 40, 95, 30, 84, 67, 97, 93, 64, 104` | 81.86% | **91.55%** | **+9.68%** | **`67` nhảy +94.74%** (`0% → 94.74%`), **`50` +32.39%** (`67.61% → 100%`), **`95` +16.35%**, **`41` +9.52%** |
| **6. Nhóm đặc trưng khác** | `29, 37, 87, 91, 92, 106` | 92.32% | **98.68%** | **+6.36%** | `37, 87, 106` đạt **100%**; `91` **99.24%**, `29` **99.24%** (+10.83%), `92` **93.62%** (+23.62%) |

### B. Các cặp nhầm lẫn tiêu biểu & ranh giới vật lý ảnh chụp VAIPE

![So sánh F1-Score 50 lớp](figures-step-results/vaipe_50class_f1_comparison.png)

1. **Bước nhảy lớn nhất nhờ Letterbox + Physical Scale Fusion:**
   - **Class `67` (Softgel oval nâu tối — `N_test=40`):** ResNet-50 `Resize` ép hình vuông khiến toàn bộ **40/40 viên `67` bị đoán nhầm thành `64` (tròn đen) → F1 = 0.00%**. Scale-Aware DINOv2 giữ đúng tỷ lệ oval (`AR = 1.35` so với `1.03` của `64`) nên vọt lên **94.74% F1** (100% Precision, 90% Recall).
   - **Class `50` (Viên tam giác kem — `N_train=20, N_test=47`):** Dù chỉ có 20 ảnh train, DINOv2 nâng F1 từ **67.61% lên 100.00%** (47/47 đúng).
   - **Class `90` (Viên thuôn trắng có rãnh — `N_test=4`):** Tăng từ **53.33% lên 88.89%** (+35.56%).
   - **Class `92`, `29`, `41`, `6`, `95`:** Đồng loạt tăng từ **+6.9% đến +23.6% F1**.
2. **Những cặp siêu giống nhau còn lại trên tập Test (xem hình đối chiếu bên dưới):**
   - **Cặp song sinh `ID 47` vs `ID 46` (`21/30` viên `47` → `46`):** Cả hai cùng là viên nén tròn nhỏ màu trắng/kem có chữ **`5`** dập nổi và đường kính tương đối gần như trùng khớp (`diag 0.124` vs `0.135`), nên cả ResNet-50 (`4.76%` F1) lẫn DINOv2 (`11.76%` F1) đều nhầm lẫn lẫn nhau khi ảnh chụp điện thoại bị lóa/mất tương phản dập cạnh răng cưa.
   - **Cụm viên tròn trắng/kem `{70, 46, 7}` (`38/100` viên `70` → `7`; `22/79` viên `46` → `7`):** Hiện tượng lặp lại quy mô 50 lớp đúng như trên 11 lớp khi ảnh chụp từ VAIPE thiếu ánh sáng góc xiên, làm mất dấu gờ nổi của `70` hoặc chữ `5` của `46`.
   - **Cặp `ID 89` vs `ID 99` (`23/395` viên `89` → `99`):** Dù F1 đều cao (`96.50%` và `95.36%`), 23 mẫu úp mặt không thấy chữ *PANADOL* / *TATANOL* vẫn giao thoa.
   - **Cặp `ID 60` vs `ID 1` (`10/18` viên `60` → `1`):** Hai viên thuôn kem cùng dập nổi nhẹ (F1 `48.48%` vs `59.46%`), chịu ảnh hưởng bởi số lượng val của `60` rất ít (`7` mẫu).

![Ma trận nhầm lẫn 50 lớp](figures-step-results/vaipe_50class_confusion_matrix.png)

![Top 6 cặp nhầm lẫn lớn nhất trên Test](figures-step-results/vaipe_50class_top_confused_pairs.png)

---

## 5. Bảng Hiệu Năng Chi Tiết Toàn Bộ 50 Lớp Trên Tập Held-Out Test (4.477 Mẫu)

| Class ID | Train / Val / Test | Median AR | Median Rel-Diag | ResNet-50 F1 (%) | **DINOv2-SA F1 (%)** | DINOv2 Precision (%) | DINOv2 Recall (%) | Chênh Lệch F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 88 / 37 / 16 | 1.43 | 0.293 | 58.54 | **59.46** | 52.38 | 68.75 | +0.92 |
| **2** | 319 / 124 / 110 | 1.55 | 0.291 | 99.55 | **100.00** | 100.00 | 100.00 | +0.45 |
| **6** | 30 / 13 / 17 | 1.02 | 0.237 | 87.50 | **94.44** | 89.47 | 100.00 | +6.94 |
| **7** | 259 / 108 / 144 | 1.03 | 0.152 | 73.63 | **78.57** | 65.00 | 99.31 | +4.94 |
| **8** | 423 / 41 / 87 | 1.53 | 0.221 | 97.21 | **99.43** | 98.86 | 100.00 | +2.22 |
| **10** | 1012 / 313 / 328 | 1.60 | 0.314 | 99.85 | **100.00** | 100.00 | 100.00 | +0.15 |
| **19** | 188 / 176 / 114 | 1.55 | 0.327 | 98.67 | **99.56** | 99.13 | 100.00 | +0.90 |
| **24** | 88 / 94 / 20 | 1.55 | 0.328 | **88.89** | 83.33 | 71.43 | 100.00 | -5.56 |
| **26** | 404 / 116 / 117 | 1.67 | 0.326 | 98.73 | **99.15** | 98.32 | 100.00 | +0.42 |
| **27** | 96 / 26 / 46 | 1.24 | 0.254 | **100.00** | **100.00** | 100.00 | 100.00 | +0.00 |
| **29** | 128 / 43 / 65 | 1.50 | 0.183 | 88.41 | **99.24** | 98.48 | 100.00 | **+10.83** |
| **30** | 108 / 49 / 39 | 1.02 | 0.155 | **100.00** | 90.70 | 82.98 | 100.00 | -9.30 |
| **31** | 93 / 5 / 29 | 1.08 | 0.153 | 92.59 | **98.31** | 96.67 | 100.00 | +5.71 |
| **34** | 40 / 48 / 72 | 1.65 | 0.277 | **100.00** | 99.30 | 100.00 | 98.61 | -0.70 |
| **37** | 220 / 20 / 31 | 1.45 | 0.167 | 96.77 | **100.00** | 100.00 | 100.00 | +3.23 |
| **38** | 93 / 32 / 25 | 1.40 | 0.243 | **100.00** | **100.00** | 100.00 | 100.00 | +0.00 |
| **40** | 99 / 23 / 21 | 1.03 | 0.185 | **91.30** | 67.74 | 51.22 | 100.00 | -23.56 |
| **41** | 94 / 6 / 15 | 1.04 | 0.160 | 83.33 | **92.86** | 100.00 | 86.67 | +9.52 |
| **43** | 531 / 261 / 220 | 1.55 | 0.342 | **98.41** | 97.56 | 95.24 | 100.00 | -0.84 |
| **46** | 373 / 51 / 79 | 1.03 | 0.135 | 52.76 | **65.36** | 67.57 | 63.29 | **+12.60** |
| **47** | 56 / 20 / 30 | 1.03 | 0.124 | 4.76 | **11.76** | 50.00 | 6.67 | +7.00 |
| **50** | 20 / 21 / 47 | 1.02 | 0.190 | 67.61 | **100.00** | 100.00 | 100.00 | **+32.39** |
| **51** | 597 / 230 / 181 | 1.02 | 0.203 | 98.03 | **100.00** | 100.00 | 100.00 | +1.97 |
| **54** | 327 / 30 / 41 | 1.02 | 0.264 | 94.25 | **100.00** | 100.00 | 100.00 | +5.75 |
| **55** | 43 / 42 / 84 | 1.02 | 0.274 | 98.18 | **100.00** | 100.00 | 100.00 | +1.82 |
| **59** | 197 / 185 / 212 | 1.03 | 0.169 | 92.27 | **92.74** | 92.09 | 93.40 | +0.47 |
| **60** | 94 / 7 / 18 | 1.47 | 0.293 | 29.63 | **48.48** | 53.33 | 44.44 | **+18.86** |
| **61** | 300 / 144 / 146 | 1.66 | 0.333 | 97.96 | **99.66** | 100.00 | 99.32 | +1.70 |
| **64** | 1828 / 350 / 413 | 1.03 | 0.199 | 95.38 | **99.52** | 99.04 | 100.00 | +4.14 |
| **67** | 52 / 25 / 40 | 1.35 | 0.217 | 0.00 | **94.74** | 100.00 | 90.00 | **+94.74** |
| **70** | 93 / 88 / 100 | 1.02 | 0.186 | 53.06 | **58.67** | 88.00 | 44.00 | +5.61 |
| **73** | 146 / 84 / 95 | 1.22 | 0.180 | 88.65 | **91.30** | 94.38 | 88.42 | +2.66 |
| **74** | 106 / 104 / 72 | 1.20 | 0.147 | 91.61 | **92.90** | 86.75 | 100.00 | +1.29 |
| **75** | 46 / 30 / 30 | 1.25 | 0.195 | 86.79 | **89.29** | 96.15 | 83.33 | +2.49 |
| **79** | 134 / 14 / 10 | 1.46 | 0.228 | 90.91 | **100.00** | 100.00 | 100.00 | +9.09 |
| **80** | 50 / 20 / 22 | 1.02 | 0.249 | **84.21** | 75.68 | 93.33 | 63.64 | -8.53 |
| **81** | 44 / 16 / 36 | 1.02 | 0.201 | 98.59 | **100.00** | 100.00 | 100.00 | +1.41 |
| **84** | 91 / 20 / 79 | 1.02 | 0.132 | **97.47** | 96.05 | 100.00 | 92.41 | -1.42 |
| **87** | 121 / 25 / 22 | 1.61 | 0.260 | **100.00** | **100.00** | 100.00 | 100.00 | +0.00 |
| **89** | 842 / 374 / 395 | 1.48 | 0.287 | 95.92 | **96.50** | 98.94 | 94.18 | +0.58 |
| **90** | 75 / 7 / 4 | 1.37 | 0.328 | 53.33 | **88.89** | 80.00 | 100.00 | **+35.56** |
| **91** | 763 / 382 / 199 | 1.44 | 0.289 | 98.73 | **99.24** | 100.00 | 98.49 | +0.51 |
| **92** | 142 / 23 / 25 | 1.41 | 0.323 | 70.00 | **93.62** | 100.00 | 88.00 | **+23.62** |
| **93** | 22 / 21 / 47 | 1.54 | 0.319 | **96.70** | 86.75 | 100.00 | 76.60 | -9.96 |
| **95** | 64 / 55 / 24 | 1.03 | 0.204 | 62.34 | **78.69** | 64.86 | 100.00 | **+16.35** |
| **97** | 125 / 54 / 32 | 1.33 | 0.244 | **100.00** | **100.00** | 100.00 | 100.00 | +0.00 |
| **99** | 367 / 243 / 270 | 1.44 | 0.269 | 92.78 | **95.36** | 92.07 | 98.89 | +2.58 |
| **104** | 300 / 116 / 164 | 1.62 | 0.357 | 90.00 | **90.30** | 100.00 | 82.32 | +0.30 |
| **105** | 25 / 20 / 20 | 1.42 | 0.342 | **94.74** | 75.00 | 100.00 | 60.00 | -19.74 |
| **106** | 104 / 24 / 24 | 1.03 | 0.560 | **100.00** | **100.00** | 100.00 | 100.00 | +0.00 |

---

## 6. Kết Luận & Tài Nguyên Lưu Trữ Độc Lập

1. **Khả năng mở rộng mạnh của Scale-Aware DINOv2:** Khi tăng số lớp gấp 4.5 lần (từ 11 lớp lên **50 lớp** chứa dày đặc các cặp thuốc song sinh và giống hệt về màu sắc/hình dạng), mô hình vẫn đạt **96.28% Acc / 93.91% Macro F1 trên Validation** và **94.17% Acc / 89.60% Macro F1 / 98.46% Top-5 trên Held-out Test** — giảm **30.4%** số lỗi trên Test và tăng **+5.00% Macro F1** so với ResNet-50 chuẩn.
2. **Bảo toàn 100% các checkpoint trước đó:** Dữ liệu, script và weights 50 lớp được tách biệt hoàn toàn:
   - Tập ROI 50 lớp: [`data/processed/vaipe/recognition/yolov7_50class/`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/processed/vaipe/recognition/yolov7_50class/export-report.json)
   - Checkpoint Scale-Aware DINOv2 50 lớp: [`model/runs/recognition/dinov2_scale_aware_50class/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/dinov2_scale_aware_50class/best.pt)
   - Checkpoint ResNet-50 Baseline 50 lớp: [`model/runs/recognition/resnet50_50class_baseline/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/resnet50_50class_baseline/best.pt)
   - Dữ liệu JSON toàn bộ kết quả: [`benchmark_50class.json`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/dinov2_scale_aware_50class/benchmark_50class.json)
   - Script tái lập: [`export_vaipe_50class_rois.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/export_vaipe_50class_rois.py), [`train_recognition_50class.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/train_recognition_50class.py), [`plot_recognition_50class.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/plot_recognition_50class.py).
