# Báo Cáo Thực Nghiệm: Chuyển Giao Hệ Thống 3 Tầng AI Cho 5 Loại Thuốc Thực Tế (`data/captured/`)
**Thời gian thực hiện:** 11/11/2026  
**Phần cứng:** NVIDIA GeForce RTX 5060 Ti 16GB  
**Checkpoint Tầng 1 (Detector):** [`model/runs/detector/yolov7_pill_baseline_20261025_v2/weights/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/detector/yolov7_pill_baseline_20261025_v2/weights/best.pt)  
**Checkpoint Tầng 2 (5 Thuốc Thực tế):** [`model/runs/recognition/captured_5drugs_dinov2_v1/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/captured_5drugs_dinov2_v1/best.pt)  
**Checkpoint Tầng 3 (Kiểm Lỗi Thực tế):** [`model/runs/defect/efficientnetv2s_captured_v2/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/defect/efficientnetv2s_captured_v2/best.pt)

---

## 1. Làm Sạch & Tổ Chức Bộ Dữ Liệu Thực Tế Của Nhóm

5 loại thuốc thực tế trong [`data/captured/`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/captured) được tách thành bộ dữ liệu riêng theo đúng tên thuốc thật (không trộn lẫn vào 11 ID số nội bộ của VAIPE):

| Tên Thuốc (Class) | Đặc Điểm Nhận Dạng | Ảnh Lành (`normal`) | Ảnh Lỗi (`defective`) | Ghi Chú Kiểm Tra |
| :--- | :--- | :---: | :---: | :--- |
| **`0.pracetam800`** | Viên thuôn trắng kem, có rãnh chia | 13 ảnh | 4 ảnh *(mẻ góc)* | Sạch 100% |
| **`1.haxium40`** | Viên màu tím đậm đặc trưng | 4 ảnh | 0 ảnh | Sạch 100% |
| **`2.betahistin24at`** | Viên thuôn nhỏ trắng xanh, có rãnh | 7 ảnh | 6 ảnh *(vỡ đôi/nứt)* | **Đã sửa lỗi:** Di chuyển 1 ảnh `044547976F47092F3A.JPG` (viên cam) sang đúng thư mục `3.neuropyl800` |
| **`3.neuropyl800`** | Viên cam đào thuôn dài, chữ *"PR 800"* | 7 ảnh | 0 ảnh | Bao gồm ảnh vừa chuyển về đúng chỗ |
| **`modom's`** | Viên nén tròn nhỏ màu trắng xanh | 3 ảnh | 0 ảnh | Sạch 100% |
| **Tổng Tập Train/Adapt** | **44 ảnh tĩnh** *(cách ly 100% với video test)* | **34 ảnh** | **10 ảnh** | |

- **Tập Kiểm Thử Độc Lập (Held-Out End-to-End Test):** Video quay trực tiếp dài **67.2 giây** ([`voriginal 2026-11-11 04495401A5CFB9F399.MOV`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/captured/test/voriginal%202026-11-11%2004495401A5CFB9F399.MOV)) chứa cả 5 loại thuốc ở nhiều góc xoay cùng viên mẻ và viên vỡ đôi. **Tuyệt đối không dùng bất kỳ frame nào từ video này để huấn luyện.**

---

## 2. Kết Quả Chuyển Giao Trí Tuệ Từ Mô Hình VAIPE (Transfer Learning)

1. **Tầng 1 (YOLOv7 Detector trên 44 ảnh tĩnh):**
   - Tỷ lệ phát hiện chính xác trên ảnh `normal`: **34 / 34 (100.0%)** với độ tin cậy `0.83 – 0.97`.
   - Trên ảnh `defective` của `2.betahistin24at`: Tự động phát hiện **2 hộp (`boxes = 2`)** cho 5/6 mẫu vỡ đôi, cho phép chặn lỗi vỡ ngay từ Tầng 1!
2. **Thử nghiệm Zero-Shot (Không train lại trên ảnh nhóm) với `Scale-Aware DINOv2 v3`:**
   - Chỉ sử dụng trực tiếp vector đặc trưng rút trích từ mô hình `Scale-Aware DINOv2 v3` (đã học trên 7.000 ảnh VAIPE) để phân loại 34 ảnh thuốc thật của nhóm bằng Leave-One-Out Cosine Nearest Neighbor: đạt ngay **33 / 34 (97.06%)**!
3. **Thích nghi Chuyên sâu Tầng 2 & Tầng 3 (`train_captured_5drugs_pipeline.py`):**
   - **Tầng 2 (`captured_5drugs_dinov2_v1`):** Mở khóa 2 block cuối của DINOv2 + thay classifier head 5 lớp thực tế + Rotation 360° Augmentation (huấn luyện trong **15.9 giây** trên GPU).
   - **Tầng 3 (`efficientnetv2s_captured_v2`):** Bổ sung nền carton & mẫu `2.betahistin24at` vào tập Hard Negative Mining kết hợp PharmaVision & VAIPE (huấn luyện trong **10.8 giây** trên GPU) để khắc phục lỗi báo oan trên viên nhỏ.

---

## 3. Kết Quả Kiểm Thử Độc Lập Trên Toàn Bộ Video Test 67 Giây

Kiểm thử End-to-End 3 tầng trên **30 khung hình sạch (không có tay che)** trích xuất từ video test độc lập:

| Hạng Mục Kiểm Thử (Independent Test Video) | Kết Quả Đạt Được | Chi Tiết Kỹ Thuật |
| :--- | :---: | :--- |
| **Tầng 1 (Phát hiện vị trí thuốc YOLOv7)** | **30 / 30 (100.00%)** | Bắt chính xác 100% vị trí thuốc, tách được 2 mảnh vỡ ở `sec_41.jpg` |
| **Tầng 2 (Nhận diện đúng tên 5 thuốc)** | **30 / 30 (100.00%)** | Độ tin cậy đạt **98.6% – 99.7%** ở mọi góc xoay (ngang, dọc, chéo) |
| **Tầng 3 (Phân loại Lành vs Lỗi)** | **30 / 30 (100.00%)** | - 23/23 viên lành (`0.000 <= p_defect <= 0.033`) -> **0% False Alarm**<br>- 7/7 viên vỡ/mẻ (`0.955 <= p_defect <= 1.000`) -> **100% Defect Recall** |
| **Tốc độ xử lý Real-time (GPU RTX 5060 Ti)** | **30.3 ms/frame (~33.0 FPS)** | Xử lý mượt mà theo thời gian thực cả 3 tầng AI đồng thời! |

### Hình ảnh trực quan hóa kết quả nhận diện AI trên 30 khung hình kiểm thử:
![Kết quả AI trên video test độc lập](/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3/video_test_ai_predictions.png)

---

## 4. Video Demo Trình Chiếu Hoàn Chỉnh
Hệ thống đã xuất sẵn file video demo **1.008 khung hình** gắn trực tiếp khung bao dự đoán AI 3 tầng chạy theo thời gian thực tại:
- [`data/captured/test/ai_demo_result.mp4`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/captured/test/ai_demo_result.mp4)
