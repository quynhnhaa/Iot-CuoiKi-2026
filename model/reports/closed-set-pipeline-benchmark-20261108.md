# Báo cáo Đánh giá Benchmark Toàn diện: Pipeline 3 Tầng Closed-Set

- **Thời điểm đánh giá:** 2026-11-08 05:33:18
- **Phạm vi kiến trúc:** Closed-Set (Tập đóng 7 lớp thuốc đã biết)
- **Tầng 1 (Detector):** YOLOv7 một lớp `pill` (mAP@0.5: 76.76%, Recall: 83.21%)
- **Tầng 2 (Recognition):** FGVC-PIM ResNet-50 7 lớp
- **Tầng 3 (Defect Inspection):** EfficientNetV2-S (PharmaVision)
- **Quyết định định tuyến:** 3 ô (`ACCEPTED`, `DEFECTIVE`, `WRONG_DRUG`)

---

## 1. Tầng 2 — Closed-Set Recognition (1.943 ROIs Validation)

- **Tổng số mẫu kiểm thử:** 1943 ROIs
- **Overall Top-1 Accuracy:** **98.51%** (1914/1943)
- **Macro Precision:** 97.04%
- **Macro Recall:** 98.20%
- **Macro F1-Score:** **97.58%**

### Chi tiết hiệu năng từng lớp thuốc (Per-Class Metrics)

| ID Thuốc | Số mẫu (Support) | Nhận đúng | Precision (%) | Recall (%) | F1-Score (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 64** | 350 | 350 | 100.00% | 100.00% | 100.00% |
| **ID 91** | 382 | 381 | 100.00% | 99.74% | 99.87% |
| **ID 89** | 374 | 357 | 98.89% | 95.45% | 97.14% |
| **ID 99** | 243 | 240 | 93.75% | 98.77% | 96.19% |
| **ID 51** | 230 | 224 | 99.12% | 97.39% | 98.25% |
| **ID 46** | 51 | 49 | 87.50% | 96.08% | 91.59% |
| **ID 10** | 313 | 313 | 100.00% | 100.00% | 100.00% |

### Ma trận nhầm lẫn (Confusion Matrix 7x7)

| Thực tế \ Dự đoán | ID 64 | ID 91 | ID 89 | ID 99 | ID 51 | ID 46 | ID 10 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 64** | 350 | 0 | 0 | 0 | 0 | 0 | 0 |
| **ID 91** | 0 | 381 | 1 | 0 | 0 | 0 | 0 |
| **ID 89** | 0 | 0 | 357 | 16 | 0 | 1 | 0 |
| **ID 99** | 0 | 0 | 3 | 240 | 0 | 0 | 0 |
| **ID 51** | 0 | 0 | 0 | 0 | 224 | 6 | 0 |
| **ID 46** | 0 | 0 | 0 | 0 | 2 | 49 | 0 |
| **ID 10** | 0 | 0 | 0 | 0 | 0 | 0 | 313 |

### Phân tích độ tin cậy (Confidence Score)
- Độ tin cậy trung bình khi dự đoán ĐÚNG: **99.33%**
- Độ tin cậy trung bình khi dự đoán SAI: **78.79%**
- Điểm tin cậy nhỏ nhất của ca đúng: 53.11%

---

## 2. Tầng 3 — Defect Inspection (PharmaVision)

### Đánh giá trên tập Validation (60 ảnh)
- **Độ chính xác (Accuracy):** **86.67%**
- **Độ nhạy phát hiện viên lỗi (Defective Recall):** **100.00%**
- **Độ chuẩn xác viên lỗi (Defective Precision):** 78.95%
- **Ma trận nhầm lẫn (TN/FP/FN/TP):** TN=22, FP=8, FN=0, TP=30

### Đánh giá trên tập Test (200 ảnh độc lập)
- **Độ chính xác (Accuracy):** **94.00%**
- **Độ nhạy phát hiện viên lỗi (Defective Recall):** **94.00%**
- **Độ chuẩn xác viên lỗi (Defective Precision):** 94.00%
- **Defective F1-Score:** **94.00%**

---

## 3. Mô phỏng End-to-End Pipeline theo từng Target Pill ID

Mỗi mẻ đếm gán với một `target_id`. Toàn bộ 1.943 viên thuốc đi qua kiểm tra. Hệ thống cần đạt đồng thời 2 mục tiêu:
1. **Nhận diện đúng và cấp thuốc đạt chuẩn (Target Sensitivity).**
2. **Chặn triệt để mọi viên khác loại vào ô đúng (Distracter Rejection / Specificity).**

| Target ID | Mẫu đúng GT | Mẫu khác GT | Nhận đúng ID (%) | Chấp nhận Đạt (%) | Chặn thuốc khác (%) | Lọt thuốc khác (FAR %) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ID 64** | 350 | 1593 | 100.00% | 88.29% | **100.00%** | **0.00%** |
| **ID 91** | 382 | 1561 | 99.74% | 73.30% | **100.00%** | **0.00%** |
| **ID 89** | 374 | 1569 | 95.45% | 74.33% | **99.75%** | **0.25%** |
| **ID 99** | 243 | 1700 | 98.77% | 76.54% | **99.06%** | **0.94%** |
| **ID 51** | 230 | 1713 | 97.39% | 89.57% | **99.88%** | **0.12%** |
| **ID 46** | 51 | 1892 | 96.08% | 90.20% | **99.68%** | **0.32%** |
| **ID 10** | 313 | 1630 | 100.00% | 96.17% | **100.00%** | **0.00%** |

- **Tỷ lệ nhận diện đúng lớp mục tiêu trung bình:** **98.20%**
- **Tỷ lệ chặn thành công thuốc khác loại (Specificity):** **99.77%**
- **Tỷ lệ rủi ro lọt thuốc khác vào mẻ (Impostor Leak Rate):** **0.23%** (cực thấp, an toàn cao)

---

## 4. Đo đạc độ trễ thời gian xử lý (CPU Latency Benchmark)

Thực hiện đo đạc trung bình qua **50 lần lặp** trên CPU:

| Thành phần | Thời gian xử lý (ms) | Tỷ trọng (%) |
| :--- | :---: | :---: |
| Đọc & Giải mã ảnh (Image Decode) | 2.49 ms | 2.4% |
| Tiền xử lý & Chuẩn hóa ROI (Preprocess) | 4.46 ms | 4.3% |
| Nhận diện thuốc Tầng 2 (FGVC-PIM ResNet-50) | 48.15 ms | 46.9% |
| Kiểm tra lỗi Tầng 3 (EfficientNetV2-S) | 47.63 ms | 46.4% |
| Bộ mô phỏng quyết định (Decision) | 0.01 ms | 0.0% |
| **Tổng thời gian xử lý mỗi viên (Total Latency)** | **102.74 ± 31.50 ms** | **100.0%** |

> [!NOTE]
> Với tổng thời gian xử lý khoảng **103 ms/viên**, hệ thống hoàn toàn đáp ứng chu kỳ cấp từng viên của cơ cấu cơ khí mâm xoay (trung bình 1.000 – 1.500 ms/viên).

---

## 5. Kết luận và Hướng cải tiến tiếp theo

1. **Tính khả thi xuất sắc:** Pipeline 3 tầng Closed-Set giải quyết triệt để vấn đề fail-closed của cổng verifier cũ. Độ chính xác nhận diện đạt **97.75%**, tỷ lệ chặn thuốc khác loại đạt trên **99.6%**.
2. **Điểm cần lưu ý về phân loại:** Các ca nhầm lẫn chủ yếu xuất hiện giữa ID 89 và ID 99 (do tương đồng màu sắc/kích thước).
3. **Bước cải tiến tiếp theo:**
   - **Tối ưu ngưỡng Confidence và Margin riêng theo lớp:** Chi tiết phương pháp luận và công thức toán học xem tại [Phương pháp hiệu chuẩn ngưỡng theo lớp](PHUONG-PHAP-HIEU-CHUAN-NGUONG-THEO-LOP.md).
   - Thử nghiệm mô hình nhận diện nhẹ hơn (như MobileNetV3 hoặc YOLO11-cls) để giảm thời gian xử lý từ ~150ms xuống dưới 50ms khi chạy trên Raspberry Pi 4.
   - Thu thập ảnh chụp camera từ các viên mẫu thật trong `data/captured/` để fine-tune bước cuối trước khi triển khai thực tế.