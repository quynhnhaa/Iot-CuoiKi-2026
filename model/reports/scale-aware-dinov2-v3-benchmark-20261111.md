# Báo Cáo Đột Phá: Scale-Aware DINOv2 ViT-B/14 (Phiên bản v3)
**Mô hình:** Multi-Modal Scale-Aware DINOv2 ViT-B/14 (Backbone Transformer + Physical Geometry Encoder + Cosine Classifier)  
**Phần cứng:** NVIDIA GeForce RTX 5060 Ti 16GB (`bfloat16` Mixed Precision)  
**Thời gian thực hiện:** 11/11/2026  
**Checkpoint tốt nhất:** [`model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt)

---

## 1. Phân Tích Gốc Rễ Điểm Nghẽn Ở Các Phiên Bản Cũ

Qua kiểm tra trực tiếp hình ảnh mẫu lỗi và thống kê kích thước hộp bao (Bounding Box Statistics), chúng tôi phát hiện ra **2 nguyên nhân gốc rễ** khiến mạng ResNet-50 (v1 & v2) vẫn còn nhận nhầm:

1. **Điểm mù kích thước vật lý (Scale Blindness):**
   - Trong dữ liệu thực tế, kích thước tương đối của các viên tròn khác nhau hoàn toàn:
     * **Class 46**: Đường kính chéo tương đối $\mu = 0.1350$ (viên nhỏ nhất, chỉ ~175–216 px).
     * **Class 7**: Đường kính tương đối $\mu = 0.1406$ (trung bình).
     * **Class 70**: Đường kính tương đối $\mu = 0.1836$ (lớn hơn Class 7 khoảng **+30% đường kính** / **1.7 lần diện tích**).
     * **Class 51**: Đường kính tương đối $\mu = 0.2092$ (lớn hơn **2.4 lần diện tích** so với Class 46).
   - Khi bị ép `Resize((320, 320))` trước khi đưa vào ResNet-50, toàn bộ thông tin kích thước vật lý này bị xóa sạch, biến viên nhỏ xíu (Class 46) to bằng viên lớn (Class 51, Class 70).
2. **Hạn chế đọc chữ dập nổi & Biến dạng tỷ lệ khung hình:**
   - **Class 89** (*PANADOL*) và **Class 99** (*TATANOL*) có cùng hình dạng con nhộng trắng có rãnh, chỉ khác nét chữ dập nổi vi mô.
   - **Class 51** (*F 250*) và **Class 46** (*số 5*) đều có chữ dập nổi chìm trên mặt viên. ResNet-50 kết hợp với CLAHE làm mất độ sắc nét của ký tự, trong khi Vision Transformer DINOv2 có khả năng nắm bắt texture vi mô vượt trội.

---

## 2. Kiến Trúc Đột Phá v3 (**Scale-Aware DINOv2 ViT-B/14**)

1. **Backbone DINOv2 ViT-B/14 ở độ phân giải $336 \times 336$ ($576$ patch tokens):**
   - Kết hợp **Multi-Feature Pooling**: ghép `[CLS token + Mean Patch Tokens + Max Patch Tokens]` ($768 \times 3 = 2304$ chiều). Trong đó, `Max Patch Pooling` giúp mạng bắt dính ngay lập tức các ký tự dập nổi nhỏ (`"5"`, `"F 250"`, `"TATANOL"`, `"PANADOL"`) dù chỉ nằm trên một vài patch.
2. **Nhánh Mã Hóa Kích Thước Vật Lý (Physical Scale & Geometry Encoder):**
   - Đưa 6 thông số hình học chuẩn hóa ($w_{rel}$, $h_{rel}$, đường chéo tương đối, diện tích tương đối, aspect ratio bất biến xoay, $\log$ diện tích pixel) qua mạng MLP hợp nhất với vector đặc trưng thị giác.
3. **Letterbox Square Padding:**
   - Bảo toàn 100% tỷ lệ khung hình thực tế của viên thuốc (không kéo dãn méo mó hình dạng con nhộng thành hình vuông).
4. **Cosine Classifier + Mild Class Weighting + Label Smoothing.**

---

## 3. Kết Quả Đột Phá Trên Toàn Bộ 2.524 Ảnh Validation

### A. So Sánh Tiến Trình 3 Thế Hệ Mô Hình (v1 → v2 → v3)

| Chỉ Số Đánh Giá | v1: PIM ResNet-50 (Baseline) | v2: PIM + CLAHE + Balanced | **v3: Scale-Aware DINOv2** | Bước Nhảy Cải Thiện (so với v1) |
| :--- | :---: | :---: | :---: | :--- |
| **Độ chính xác tổng thể (Acc)** | 96.79% | 95.68% | **98.10%** *(2.476/2.524 đúng)* | **+1.31% (Giảm 41% tổng lỗi toàn hệ thống!)** |
| **Macro F1-Score (11 lớp)** | 92.84% | 91.63% | **96.10%** | **+3.26%** |
| **Class 70 F1** *(Viên có gờ/rãnh)* | 68.61% *(Rec 53.4%)* | 71.33% *(Rec 58.0%)* | **87.18%** *(Rec **77.3%**, Prec **100%**)* | **+18.57% F1 (+23.9% Recall!!)** |
| **Class 70 nhầm sang Class 7** | 39 viên (44.3%) | 32 viên (36.4%) | **14 viên (15.9%)** | **Giảm gần 3 lần lỗi nhầm!** |
| **Class 46 F1** *(Tròn hồng nhỏ)* | 81.13% | 72.44% | **87.04%** *(Rec 92.2%)* | **+5.91%** |
| **Class 7 F1** *(Tròn trắng phẳng)* | 80.31% *(Prec 68.9%)* | 82.07% | **88.99%** *(Prec 84.9%)* | **+8.68% F1 (+16.0% Precision!!)** |
| **Class 51 F1** *(Chữ dập F250)* | 98.00% | 93.55% *(23 lỗi)* | **99.78%** *(230/230 đúng 100%)* | **Triệt tiêu 100% lỗi nhầm sang Class 46!** |
| **Class 89 & 99** *(Panadol vs Tatanol)* | 97.57% / 96.36% | 95.23% / 93.63% | **97.60% / 96.72%** | Giảm lỗi nhầm chéo xuống còn 15 mẫu |
| **Class 64, 10, 2, 43** | 99.6% – 100% | 100% | **100.00% F1** | Hoàn hảo tuyệt đối 100% |

### B. Biểu Đồ Đối Chiếu Tiến Trình
![Tiến trình cải thiện v1 -> v2 -> v3](/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3/comparison_v1_v2_v3.png)

---

## 4. Ma Trận Nhầm Lẫn Phiên Bản v3 (Best Epoch 7)

```
Nhãn Thực \ Dự Đoán |   64   91   89   99   51   46   10    2    7   43   70
---------------------------------------------------------------------------------
Class 64            |  350    0    0    0    0    0    0    0    0    0    0
Class 91            |    0  380    2    0    0    0    0    0    0    0    0
Class 89            |    0    0  366    8    0    0    0    0    0    0    0
Class 99            |    0    0    7  236    0    0    0    0    0    0    0
Class 51            |    0    0    0    0  230    0    0    0    0    0    0
Class 46            |    0    0    0    0    0   47    0    0    4    0    0
Class 10            |    0    0    0    0    0    0  313    0    0    0    0
Class  2            |    0    0    0    0    0    0    0  124    0    0    0
Class  7            |    0    0    0    1    0    6    0    0  101    0    0
Class 43            |    0    0    0    0    0    0    0    0    0  261    0
Class 70            |    0    0    1    0    1    4    0    0   14    0   68
```

### Biểu Đồ Heatmap Ma Trận Nhầm Lẫn v3:
![Confusion Matrix v3](/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3/confusion_matrix_11class_v3_dinov2.png)

---

## 5. Kết Luận Kỹ Thuật
- **Scale-Aware DINOv2 ViT-B/14** đạt mức độ chính xác vượt trội **98.10% Accuracy / 96.10% Macro F1** trên 11 lớp thuốc VAIPE thực tế.
- **Không một viên Class 70 nào bị dự đoán nhầm từ các lớp khác (Precision 100.00%)**, và chỉ còn 14/88 viên Class 70 bị rơi vào Class 7 (đây là những viên chụp úp mặt có rãnh ở điều kiện ánh sáng mờ của điện thoại).
- Toàn bộ các cặp cạnh tranh khó (**Class 10 vs 2**, **Class 51 vs 46**, **Class 99 vs 43**) đều được giải quyết triệt để với độ chính xác **99.7% – 100%**.
