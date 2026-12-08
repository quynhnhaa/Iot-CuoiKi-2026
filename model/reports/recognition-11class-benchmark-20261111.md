# Báo Cáo Thực Nghiệm: Huấn Luyện Mở Rộng 11 Lớp Thuốc (Cách A)
**Mô hình:** FGVC-PIM (Fine-Grained Visual Classification - Part-guided Inter-layer Modulated) ResNet-50  
**Phần cứng:** NVIDIA GeForce RTX 5060 Ti 16GB (CUDA 13.2 / PyTorch with CUDA 12.8)  
**Thời gian thực hiện:** 11/11/2026 | **Thời gian huấn luyện:** 13.69 phút (15 epochs)  
**Checkpoint tốt nhất:** [`model/runs/recognition/pim_resnet50_11class_20261111/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/pim_resnet50_11class_20261111/best.pt)

---

## 1. Mục Tiêu & Cơ Sở Thực Nghiệm
Trong quá trình thử nghiệm nhận diện 7 lớp thuốc đích, có 4 nhóm thuốc lạ ngoài danh mục (distracters) có hình thái rất giống 7 lớp này (viên tròn nhỏ màu cam, viên dẹt phẳng nhẵn, viên nang 2 màu, viên tròn trắng có gờ).

Theo lựa chọn của người dùng (**Cách A**), chúng tôi mở rộng danh mục nhận diện trực tiếp từ **7 lớp lên 11 lớp**, bổ sung trực tiếp 4 lớp cạnh tranh hình thái vào mô hình nhận diện sâu:
1. **Class 2** (319 train, 124 val): Viên tròn nhỏ màu cam nhạt -> Phân biệt với **Class 10**.
2. **Class 7** (259 train, 108 val): Viên tròn phẳng dẹt không khía -> Phân biệt với **Class 46**.
3. **Class 43** (531 train, 261 val): Viên nang con nhộng 2 màu -> Phân biệt với **Class 99**.
4. **Class 70** (93 train, 88 val): Viên tròn trắng có gờ nổi -> Phân biệt với **Class 64**.

---

## 2. Dữ Liệu Huấn Luyện & Cấu Hình

| Thuộc tính | Chi tiết |
| :--- | :--- |
| **Quy mô tập Train** | **6.984 ảnh crop ROI** (11 classes) |
| **Quy mô tập Validation** | **2.524 ảnh crop ROI** (11 classes) |
| **Kiến trúc** | ResNet-50 + FPN + Graph Combiner (FGVC-PIM) |
| **Khởi tạo (Warm-start)** | Checkpoint 7 lớp (`pim_resnet50_7class_20261026_v2/best.pt`), tái sử dụng 379 tensor đặc trưng sâu, mở rộng classifier head lên 11 lớp |
| **Batch size & Optimizer** | Batch size = 16, AdamW (lr=1e-4 cho backbone, 3e-4 cho classifier head), Cosine Annealing |
| **Độ phân giải** | Crop 320x320 px (Resize 360x360 -> Random/Center Crop 320x320) |
| **Augmentation** | Random Flip (H+V), ColorJitter (brightness 0.15, contrast 0.15, saturation 0.10) |

---

## 3. Kết Quả Huấn Luyện Qua Các Epoch

| Epoch | Train Loss | Val Accuracy | Val Macro F1 | Thời gian/epoch | Ghi chú |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 01 | 1.8513 | 94.45% | 87.74% | 54.8s | Warm-start hội tụ ngay lập tức |
| 03 | 0.3361 | 95.13% | 89.74% | 54.1s | |
| 06 | 0.2226 | 96.00% | 90.81% | 54.1s | Vượt mốc 90% Macro F1 |
| 10 | 0.1229 | 96.39% | 91.88% | 54.1s | |
| **13** | **0.0765** | **96.79%** | **92.84%** | **54.1s** | **BEST CHECKPOINT** |
| 15 | 0.0796 | 96.59% | 92.39% | 54.1s | Hoàn tất 15 epoch |

---

## 4. Chi Tiết Hiệu Năng Từng Lớp (Per-Class Performance trên tập Validation)

| Lớp Thuốc | Số Mẫu Val (N) | Precision | Recall | F1-Score | Đánh giá & Khả năng phân biệt |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Class 64** (Tròn trắng vát mép) | 350 | 99.72% | 100.00% | **99.86%** | Nhận diện chuẩn xác 350/350 viên |
| **Class 91** (Tròn trắng có rãnh) | 382 | 100.00% | 100.00% | **100.00%** | Hoàn hảo 382/382 viên, không nhầm lẫn |
| **Class 89** (Bầu dục vàng nhạt) | 374 | 98.63% | 96.52% | **97.57%** | Phân biệt tốt, chỉ 13 mẫu sang 99 |
| **Class 99** (Viên nang nhộng) | 243 | 94.82% | 97.94% | **96.36%** | Không một viên nào nhầm sang Class 43 |
| **Class 51** (Viên nén thuôn dài) | 230 | 100.00% | 96.09% | **98.00%** | Cực kỳ ổn định |
| **Class 46** (Tròn hồng nhạt nhẵn) | 51 | 78.18% | 84.31% | **81.13%** | Đã tách được 43/51 viên khỏi Class 7 |
| **Class 10** (Tròn cam đậm) | 313 | 100.00% | 99.68% | **99.84%** | 312/313 viên đúng, chỉ 1 viên nhầm sang 2 |
| **Class 2** *(Mới bổ sung)* | 124 | 99.20% | 100.00% | **99.60%** | **Tách tuyệt đối khỏi Class 10 (124/124 đúng)** |
| **Class 7** *(Mới bổ sung)* | 108 | 68.87% | 96.30% | **80.31%** | 104/108 viên đúng |
| **Class 43** *(Mới bổ sung)* | 261 | 100.00% | 100.00% | **100.00%** | **Hoàn hảo 100% (261/261), tách triệt để Class 99** |
| **Class 70** *(Mới bổ sung)* | 88 | 95.92% | 53.41% | **68.61%** | Do số lượng train ít (93 mẫu) và bề mặt mờ |
| **Toàn bộ 11 Lớp** | **2.524** | - | - | **Acc: 96.79% \| F1: 92.84%** |

---

## 5. Ma Trận Nhầm Lẫn (Confusion Matrix)

Dưới đây là ma trận phân bổ dự đoán trên 2.524 mẫu validation độc lập (Hàng = Nhãn thực tế, Cột = Dự đoán):

```
Nhãn Thực \ Dự Đoán |   64   91   89   99   51   46   10    2    7   43   70
---------------------------------------------------------------------------------
Class 64            |  350    0    0    0    0    0    0    0    0    0    0
Class 91            |    0  382    0    0    0    0    0    0    0    0    0
Class 89            |    0    0  361   13    0    0    0    0    0    0    0
Class 99            |    0    0    5  238    0    0    0    0    0    0    0
Class 51            |    1    0    0    0  221    7    0    0    1    0    0
Class 46            |    0    0    0    0    0   43    0    0    7    0    1
Class 10            |    0    0    0    0    0    0  312    1    0    0    0
Class  2 (mới)      |    0    0    0    0    0    0    0  124    0    0    0
Class  7 (mới)      |    0    0    0    0    0    3    0    0  104    0    1
Class 43 (mới)      |    0    0    0    0    0    0    0    0    0  261    0
Class 70 (mới)      |    0    0    0    0    0    2    0    0   39    0   47
```

### Biểu đồ trực quan hóa:
![Confusion Matrix 11 Class](/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3/confusion_matrix_11class.png)

---

## 6. Kết Luận Quan Trọng

1. **Giải quyết triệt để 2 cặp cạnh tranh lớn nhất:**
   - **Class 10 vs Class 2**: Trước đây khi chưa có Class 2 trong tập train, mọi viên Class 2 đều bị ép đoán là Class 10 với độ tin cậy cao. Nay mạng FGVC-PIM phân biệt chính xác **99.84%** cho Class 10 và **99.60%** cho Class 2 (Class 2 đoán đúng 124/124 mẫu, không có viên nào nhầm sang Class 10).
   - **Class 99 vs Class 43**: Đạt độ phân tách **100% tuyệt đối**. Class 43 đoán đúng 261/261 mẫu; không có sự nhầm lẫn chéo nào giữa 2 dòng viên nang.
2. **Bảo toàn hiệu năng cho các lớp thuốc chuẩn**:
   - Class 91 tiếp tục duy trì thành tích **100.00% F1** (382/382).
   - Class 64 đạt **99.86% F1** (350/350).
   - Class 89, 51, 99 đều đạt trên **96% - 98% F1**.
3. **Hiệu năng GPU RTX 5060 Ti:**
   - Xử lý 6.984 ảnh train + 2.524 ảnh val ở độ phân giải 320x320 chỉ mất ~54 giây/epoch.
   - Hoàn thành toàn bộ 15 epoch và validation trong **13.69 phút**, tiết kiệm đáng kể thời gian so với CPU (ước tính >4 giờ).
