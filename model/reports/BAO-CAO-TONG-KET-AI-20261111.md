# Báo Cáo Tổng Kết Kỹ Thuật Hệ Thống AI 3 Tầng (Cập Nhật 11/11/2026)

**Dự án:** Hệ thống Kiểm tra & Phân loại Thuốc Thông minh (IoT Pill Packaging Inspection)  
**Phần cứng thực thi:** NVIDIA GeForce RTX 5060 Ti 16GB (CUDA)  
**Tốc độ xử lý toàn Pipeline 3 Tầng:** **30.3 ms/frame (~33.0 FPS)** *(render 1.008 frames)* \| **31.4 ms/frame (~31.8 FPS)** *(đo đồng bộ `torch.cuda.synchronize` trên 110 frames)*  
**Video Demo kiểm chứng thực tế:** [`data/captured/test/ai_demo_result.mp4`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/captured/test/ai_demo_result.mp4)

---

## Kiến Trúc Tổng Thể Pipeline 3 Tầng

Hệ thống được thiết kế theo mô hình **Đa tầng Độc lập (Decoupled Modular Pipeline)**, giúp từng tầng chuyên biệt hóa sâu về nhiệm vụ và dễ dàng nâng cấp, mở rộng dữ liệu thuốc mới mà không phải huấn luyện lại toàn bộ hệ thống.

```mermaid
flowchart TD
    IN(["Ảnh / Khung hình Camera"]) --> T1["Tầng 1: Pill Detection (YOLOv7)"]
    T1 --> C1{"Số lượng hộp box?"}
    C1 -- "0 hộp" --> EMPTY(["NO_PILL / Chờ viên thuốc"])
    C1 -- "> 1 hộp (Vỡ mảnh / Đa viên)" --> DEF1["Gắn cờ BROKEN_PIECES / DEFECTIVE"]
    C1 -- "1 hộp chuẩn" --> CROP["Crop ROI + Tính Physical Scale Meta"]
    DEF1 --> CROP_U["Union Crop ROI"]
    CROP --> T2["Tầng 2: Scale-Aware DINOv2 ViT-B/14"]
    CROP_U --> T2
    T2 --> ID["Nhận diện Tên thuốc + Độ tin cậy"]
    ID --> T3["Tầng 3: Defect Inspection (EfficientNetV2-S)"]
    T3 --> C3{"Đạt chuẩn & p_defect < ngưỡng?"}
    C3 -- "Đạt" --> ACC(["ACCEPTED / NORMAL"])
    C3 -- "Lỗi / Mẻ / Nứt / Vỡ" --> REJ(["REJECTED / DEFECTIVE"])
```

---

## TẦNG 1: PHÁT HIỆN & KHOANH VÙNG VIÊN THUỐC (PILL DETECTION)

### 1. Model Chính Đang Sử Dụng
- **Kiến trúc chính:** **YOLOv7** (Single-class `pill`, kích thước đầu vào Letterbox $640 \times 640$).
- **Checkpoint chính thức:** [`model/runs/detector/yolov7_pill_baseline_20261025_v2/weights/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/detector/yolov7_pill_baseline_20261025_v2/weights/best.pt) *(Epoch 29 trên tổng 30 epochs)*.
- **Mô hình đối chứng trong nghiên cứu:** DINO/ResNet-50 và YOLO11s ([`yolo11s_pill_20261027/weights/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/detector/yolo11s_pill_20261027/weights/best.pt)).

### 2. Các Cải Tiến & Cơ Chế Đã Áp Dụng Tại Tầng 1
1. **Đánh giá chọn lọc Backbone ROI (YOLOv7 vs DINO):**
   - Thử nghiệm song song để chọn nguồn cắt ảnh (ROI) ổn định nhất cho Tầng 2 & 3. YOLOv7 được chọn vì vượt trội hơn DINO ở độ chính xác định vị chặt (`COCO AP@0.5:0.95` cao hơn +2.75 điểm phần trăm), số lượng hộp dư thừa rất ít (trung bình 4.5 hộp/ảnh sau NMS so với 300 ứng viên của DINO) và độ trễ siêu nhanh (~5.2 ms/ảnh ở batch 8 trên GPU).
2. **Cải tiến Bộ lọc Mảnh vỡ & Union Crop (11/11/2026):**
   - Trong thực tế khi kiểm thử trên thuốc thật của nhóm (`2.betahistin24at` bị gãy làm đôi), YOLOv7 bắt riêng lẻ từng nửa viên (`boxes = 2`).
   - Hệ thống bổ sung cơ chế **Multi-Box Fragment Rule**: ngay khi `num_boxes > 1`, Tầng 1 lập tức gắn cờ cảnh báo vỡ/nhiều viên (`DEFECTIVE / MULTIPLE_PILLS`), đồng thời thực hiện **Union Bounding Box (+8% margin)** để gom đủ các mảnh khi chuyển qua Tầng 2 nhận diện tên thuốc.
3. **Trích xuất Siêu dữ liệu Hình học (Physical Scale Export):**
   - Bổ sung bước ghi nhận tỷ lệ kích thước tương đối so với khung hình gốc $(w_{rel}, h_{rel})$ từ Bounding Box của Tầng 1 để truyền xuống cho Tầng 2 (Scale-Aware DINOv2).

### 3. Kết Quả Thực Nghiệm Tầng 1

| Bộ Dữ Liệu Kiểm Thử | Chỉ Số Đo Lường | Kết Quả Đạt Được |
| :--- | :--- | :--- |
| **VAIPE Held-out Test** *(1.422 ảnh / 5.810 hộp)* | COCO AP@0.5 / AP@0.5:0.95 (`pycocotools`) | **98.92% AP@0.5** \| **74.22% AP@0.5:0.95** *(DINO: 71.47%; `yolov7/test.py` mAP@0.5 = 99.7%)* |
| **VAIPE Held-out Test** *(ngưỡng cutoff 0.25)* | Precision / Recall / Median IoU | Precision **99.45%** \| Recall **99.67%** \| IoU trung vị **0.8974** |
| **Ảnh tĩnh thực tế nhóm** *(`data/captured/`, 44 ảnh)* | Tỷ lệ phát hiện đúng & Bắt vỡ | **34/34 (100%)** ảnh normal đúng 1 hộp (`score 0.83–0.97`); phát hiện **`boxes=2`** cho **5/6** mẫu `2.betahistin24at` vỡ đôi |
| **Video Test độc lập 67.2s** *(30 khung hình sạch)* | Tỷ lệ phát hiện trên video | **30 / 30 (100.00%)** |

---

## TẦNG 2: NHẬN DIỆN CHI TIẾT LOẠI THUỐC (FINE-GRAINED RECOGNITION)

### 1. Model Chính Đang Sử Dụng
- **Trên tập VAIPE mở rộng (11 lớp thuốc):** **Scale-Aware DINOv2 ViT-B/14** (Multi-Modal Transformer độ phân giải $336 \times 336$ + Physical Scale Fusion + Cosine Classifier).
  - Checkpoint: [`model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt)
- **Trên bộ 5 loại thuốc thực tế của nhóm (`data/captured/`):** **Scale-Aware DINOv2 5-Drug Adapted** (kế thừa toàn bộ trọng số đặc trưng từ mô hình 11 lớp VAIPE và tinh chỉnh đầu phân loại 5 tên thuốc thật: `0.pracetam800`, `1.haxium40`, `2.betahistin24at`, `3.neuropyl800`, `modom's`).
  - Checkpoint: [`model/runs/recognition/captured_5drugs_dinov2_v1/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/recognition/captured_5drugs_dinov2_v1/best.pt)

### 2. Lộ Trình Các Cải Tiến Đã Thực Hiện Tại Tầng 2

1. **Giai đoạn 1 (Baseline v1) — Mở rộng từ 7 lớp lên 11 lớp (Cách A):**
   - *Vấn đề:* Khi đánh giá 7 lớp cũ, các thuốc lạ hình thái tương đồng ngoài tập train dễ bị nhận nhầm sang lớp đích (ví dụ Class 2 giống Class 10, Class 43 giống Class 99).
   - *Cải tiến:* Bổ sung 1.202 ảnh train và 581 ảnh val của **4 lớp cạnh tranh `[2, 7, 43, 70]`** vào tập dữ liệu 7 lớp để huấn luyện mạng **FGVC-PIM ResNet-50** trên GPU (6.984 ảnh train, 2.524 ảnh val). Kết quả tách biệt **100%** cặp `10 vs 2` và `99 vs 43`, nhưng phát hiện lỗi nhầm chéo nặng ở tam giác viên tròn trắng/hồng `{7, 46, 70}` (Class 70 bị nhầm sang Class 7 tới 44.3%).
2. **Giai đoạn 2 (v2) — Cân bằng lớp, CLAHE tăng cường viền & Chuyên biệt hóa Phân tầng (Nhóm 1, 2, 3):**
   - *Cải tiến:* Áp dụng `WeightedRandomSampler`, Class-Weighted Loss (phạt nặng 3.3x khi sai Class 70), tiền xử lý **CLAHE** trên kênh độ sáng và huấn luyện thêm mô hình phụ **Trio-Specialist ResNet-50** ($384 \times 384$) chuyên phân định nhóm `{7, 46, 70}`.
   - *Kết quả & Hạn chế:* Kéo Recall Class 70 tăng từ 53.4% lên 58.0% trên PIM v2 (và 60.2% khi kết hợp Trio-Specialist) và Class 46 lên 90.2%, nhưng ResNet-50 vẫn còn nhầm giữa `51 vs 46` (do mất tỷ lệ kích thước) và `89 vs 99` (do CLAHE + xoay ảnh làm mờ chữ dập nổi).
3. **Giai đoạn 3 (Đột phá v3) — Scale-Aware DINOv2 ViT-B/14 (Phá vỡ Điểm mù Kích thước):**
   - *Phát hiện gốc rễ:* Thống kê BBox chỉ ra **Class 70 lớn gấp 1.7 lần diện tích Class 7**, và **Class 51 lớn gấp 2.4 lần Class 46**; việc `Resize` bóp về hình vuông làm mô hình bị **"mù kích thước vật lý"**. Đồng thời ResNet-50 yếu trong việc đọc chữ dập nổi (`PANADOL`, `TATANOL`, `F 250`, `5`).
   - *Cải tiến:* Nâng cấp lên **DINOv2 ViT-B/14** ($336 \times 336$, 576 patches) kết hợp **`[CLS + Mean + Max]` Patch Pooling** + **Letterbox Padding** giữ nguyên hình dạng + **Physical Scale Encoder** (hợp nhất 6 thông số kích thước tương đối chuẩn hóa) + Cosine Classifier.
4. **Giai đoạn 4 — Chuyển giao sang 5 thuốc thực tế của nhóm (`data/captured/`):**
   - *Làm sạch dữ liệu:* Tách riêng 5 tên thuốc thật của nhóm, di chuyển ảnh `044547976F47092F3A.JPG` bị để nhầm từ `2.betahistin24at` về đúng thư mục `3.neuropyl800`, giữ nguyên video 67s ở `test/` để kiểm thử độc lập.
   - *Huấn luyện thích nghi:* Kế thừa xương sống `Scale-Aware DINOv2 v3` (chỉ tinh chỉnh 2 block cuối + đầu phân loại 5 lớp trên 34 ảnh `normal/` trong 15.9s trên GPU với Augmentation xoay 360°).

### 3. Kết Quả Thực Nghiệm Tầng 2

#### A. Tiến trình Cải thiện trên Tập Validation Độc Lập VAIPE 11 Lớp (2.524 ảnh)

| Phiên Bản Mô Hình | Overall Accuracy | Macro F1 (11 lớp) | Class 70 F1 *(Rec / Prec)* | Class 46 F1 *(Rec)* | Class 7 F1 *(Prec)* | Class 51 F1 *(Rec)* | Class 64, 10, 2, 43 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1: PIM ResNet-50 (Baseline)** | 96.79% | 92.84% | 68.61% *(53.4% / 95.9%)* | 81.13% *(84.3%)* | 80.31% *(68.9%)* | 98.00% *(96.1%)* | 99.6% – 100% |
| **v2: PIM + Balanced + CLAHE** | 95.68% | 91.63% | 71.33% *(58.0% / 92.7%)* | 72.44% *(90.2%)* | 82.07% *(72.0%)* | 93.55% *(88.3%)* | 100% |
| **v3: Scale-Aware DINOv2** | **98.10%** *(2.476/2.524)* | **96.10%** | **87.18%** *(**77.3% / 100%**)* | **87.04%** *(**92.2%**)* | **88.99%** *(**84.9%**)* | **99.78%** *(**100%**)* | **100.00% F1** |

- *Bứt phá nổi bật của v3:* Giảm **40.7% tổng số lỗi** toàn hệ thống so với v1 (từ 81 lỗi xuống 48 lỗi trên 2.524 mẫu); triệt tiêu **100%** lỗi nhầm từ Class 51 sang Class 46 (đúng 230/230 viên); kéo F1 Class 70 tăng **+18.57%**, giảm gần 3 lần số mẫu nhầm sang Class 7 (từ 39 xuống còn 14 viên).

#### B. Kết Quả Chuyển Giao 5 Loại Thuốc Thực Tế (`data/captured/`)

| Thử Nghiệm | Phương Pháp | Kết Quả Đạt Được |
| :--- | :--- | :--- |
| **Thử nghiệm Zero-shot** *(chưa train lại trên ảnh nhóm)* | Leave-One-Out 1-NN từ feature `Scale-Aware DINOv2 v3` trên 34 ảnh `normal/` | **33 / 34 (97.06%)** |
| **Kiểm thử Độc lập trên Video Test 67.2s** | **Scale-Aware DINOv2 5-Drug Adapted** đánh giá trên 30 khung hình sạch | **30 / 30 (100.00%)** *(độ tin cậy **98.6% – 99.7%** trên 25 khung hình viên lành; **67.4% – 98.8%** trên 5 khung hình viên vỡ/mẻ)* |

---

## TẦNG 3: KIỂM TRA LỖI BỀ MẶT & PHẾ PHẨM (DEFECT INSPECTION)

### 1. Model Chính Đang Sử Dụng
- **Kiến trúc chính:** **EfficientNetV2-S** (Phân loại nhị phân `normal` vs `defective`, đầu vào $224 \times 224$, mở khóa blocks 6 & 7 + classifier).
- **Checkpoint nền tảng VAIPE:** [`model/runs/defect/efficientnetv2s_hard_negatives_20261109/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/defect/efficientnetv2s_hard_negatives_20261109/best.pt)
- **Checkpoint thích nghi 5 thuốc nhóm:** [`model/runs/defect/efficientnetv2s_captured_v2/best.pt`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/runs/defect/efficientnetv2s_captured_v2/best.pt)

### 2. Các Cải Tiến Đã Thực Hiện Tại Tầng 3

1. **Vấn đề gốc ở Baseline:**
   - Mô hình ban đầu (`efficientnetv2s_finalblocks_cpu_20261027/best.pt`) chỉ học trên bộ dữ liệu công nghiệp PharmaVision (mặt viên phẳng trơn), nên khi đưa sang ảnh thực tế VAIPE có rãnh chia liều (Class 91), chữ dập nổi (Class 89) và khớp viên nang (Class 99), mô hình báo lỗi oan (False Alarm) tới **16.11%** (riêng Class 91 bị báo oan **26.44%**).
2. **Cải tiến 1 (08/11) — Hiệu chuẩn ngưỡng theo lớp & Hình học viền (Cách 1 & Cách 2):**
   - Áp dụng **Per-Class Defect Thresholds** (`class_thresholds.json`), giảm False Alarm xuống **6.33%**. Đồng thời thử nghiệm **Dual-Zone Contour Inspector** dùng Otsu/Convexity (bắt mẻ cạnh PillQC đạt Recall 79.07% với tốc độ 2.5 ms CPU nhưng nhạy nền phức tạp).
3. **Cải tiến 2 (09/11) — Hard Negative Mining từ VAIPE:**
   - Huấn luyện lại EfficientNetV2-S bằng cách trộn dữ liệu PharmaVision (190 normal + 190 defective) với **450 mẫu normal khó của VAIPE** (150 mẫu Class 91 rãnh chia, 100 mẫu Class 89 chữ nổi, 80 mẫu Class 99 khớp nang...) và `WeightedRandomSampler` 50/50. Mô hình tự học rãnh thuốc và chữ dập là bình thường ngay ở tầng đặc trưng.
4. **Cải tiến 3 (11/11) — Thích nghi Domain Thực Tế (`data/captured/`):**
   - Khi thử checkpoint ngày 09/11 trên 44 ảnh tĩnh của nhóm: bắt đúng **10/10 (100%)** viên hỏng (`0.pracetam800` mẻ và `2.betahistin24at` vỡ), đúng 100% ảnh lành của 4 loại thuốc (`0.pracetam800`, `1.haxium40`, `3.neuropyl800`, `modom's`), nhưng bị báo oan trên `2.betahistin24at` lành do cấu trúc thuôn nhỏ vát đầu chưa từng có trong Hard Negatives.
   - Tiến hành tinh chỉnh nhẹ `efficientnetv2s_captured_v2` (10.8s GPU) kết hợp PharmaVision + VAIPE Hard Negatives + 44 ảnh tĩnh `data/captured/` (cách ly hoàn toàn video test) phối hợp cùng quy tắc bắt mảnh vỡ `num_boxes > 1` từ Tầng 1.

### 3. Kết Quả Thực Nghiệm Tầng 3

#### A. Kết Quả Triệt Tiêu Báo Lỗi Oan Trên Tập VAIPE & Chuẩn Công Nghiệp

| Tập Dữ Liệu Kiểm Thử | Baseline Cũ *(Chỉ PharmaVision)* | **Hard-Negative Retrained (09/11)** | Mức Độ Cải Thiện |
| :--- | :---: | :---: | :--- |
| **VAIPE Validation (1.943 viên lành)** | **16.11%** FA *(313 / 1.943)* | **0.10%** FA *(2 / 1.943)* | **Giảm 160 lần!** |
| **VAIPE Class 91 (Rãnh chia liều)** | **26.44%** FA *(101 / 382)* | **0.00%** FA *(0 / 382)* | **Triệt tiêu 100% báo lỗi oan!** |
| **VAIPE Class 89 (Chữ dập nổi)** | **21.93%** FA *(82 / 374)* | **0.27%** FA *(1 / 374)* | **Giảm 80 lần!** |
| **VAIPE Class 99 (Khớp viên nang)** | **22.22%** FA *(54 / 243)* | **0.00%** FA *(0 / 243)* | **Triệt tiêu hoàn toàn!** |
| **PharmaVision Test** *(100 normal / 100 defect)* | 6.00% FA / 94.0% Recall | **1.00% FA** / **84.0–91.0% Recall** | Giảm 6 lần FA, duy trì độ nhạy cao |
| **PillQC Normal** *(149 viên lành)* | 1.34% FA | **0.00%** FA *(0 / 149)* | Sạch nhiễu tuyệt đối |

#### B. Kết Quả Kiểm Thử End-to-End Trên Video Test Độc Lập 67.2s (`data/captured/test/`)

| Loại Kiểm Tra | Tổng Khung Hình Sạch | Kết Quả | Chi Tiết Xác Suất Lỗi (`p_defect`) |
| :--- | :---: | :---: | :--- |
| **Viên lành (`normal`)** *(đủ 5 loại thuốc)* | 25 khung hình | **25 / 25 NORMAL (0% FA)** | `p_defect = 0.000 – 0.033` (khắc phục hoàn toàn lỗi báo oan trên `2.betahistin24at`) |
| **Viên lỗi (`defective`)** *(vỡ đôi + mẻ góc)* | 5 khung hình | **5 / 5 DEFECTIVE (100% Recall)** | `p_defect = 0.955 – 1.000` (bắt trọn `2.betahistin24at` vỡ đôi `boxes=2` ở `sec_41`, vỡ khép sát ở `sec_47/48` và `0.pracetam800` mẻ cạnh ở `sec_56/57`) |
| **Tổng cộng trên Video Test Độc Lập** | **30 khung hình** | **30 / 30 (100.00%)** | Độ trễ 3 tầng: **30.3 ms/frame (~33.0 FPS)** khi render full 1.008 frames; **31.4 ms/frame (~31.8 FPS)** khi đồng bộ CUDA |

---

## Phụ Lục: Tài Nguyên Biểu Đồ & Mã Nguồn Liên Quan

1. **Biểu đồ & Ảnh Kết Quả Trực Quan:**
   - So sánh tiến trình 3 thế hệ Tầng 2 (`v1 → v2 → v3`): [`comparison_v1_v2_v3.png`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/reports/figures-step-results/comparison_v1_v2_v3.png)
   - Ma trận nhầm lẫn Tầng 2 v3 (98.10% Acc): [`confusion_matrix_11class_v3_dinov2.png`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/reports/figures-step-results/confusion_matrix_11class_v3_dinov2.png)
   - Lưới kiểm thử 30 khung hình Video Test 3 tầng: [`video_test_ai_predictions.png`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/reports/figures-step-results/video_test_ai_predictions.png)
   - Video Demo Real-time 1.008 frames: [`ai_demo_result.mp4`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/data/captured/test/ai_demo_result.mp4)
2. **Các Script Huấn Luyện & Đánh Giá Chính:**
   - Tầng 2 v3 (Scale-Aware DINOv2): [`model/scripts/train_recognition_dinov2_scale_v3.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/train_recognition_dinov2_scale_v3.py)
   - Thích nghi 5 thuốc nhóm (Tầng 2 & 3): [`model/scripts/train_captured_5drugs_pipeline.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/train_captured_5drugs_pipeline.py)
   - Kiểm thử Video Test & Render Demo MP4: [`model/scripts/eval_video_test_3layers.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/eval_video_test_3layers.py), [`model/scripts/render_demo_video_3layers.py`](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/scripts/render_demo_video_3layers.py)
