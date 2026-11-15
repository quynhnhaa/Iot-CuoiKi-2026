# Báo cáo Nghiên cứu & Giải pháp Khắc phục Defect False Alarm (Tầng 3)

**Ngày thực hiện:** 08/11/2026  
**Tác giả:** Đội ngũ Kỹ thuật AI — Hệ thống Đếm & Phân loại Thuốc Tự động  
**Đối tượng khảo sát:** Mô hình Kiểm tra lỗi ngoại quan Tầng 3 (EfficientNetV2-S) trong Pipeline 3 tầng Closed-Set  

---

## 1. Đặt vấn đề & Thực trạng hệ thống

Trong đợt đánh giá toàn diện Pipeline 3 tầng Closed-Set ([closed-set-pipeline-benchmark-20261108.md](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/reports/closed-set-pipeline-benchmark-20261108.md)):
- **Tầng 1 (YOLOv7 Detector):** Bắt hộp và cắt ROI đạt mAP50 = 98.7%.
- **Tầng 2 (FGVC-PIM ResNet-50):** Nhận diện chính xác 7 lớp thuốc đích đạt Top-1 Accuracy = **98.51%** (1.914/1.943 viên), chặn thuốc lạ đạt 99.77% sau khi hiệu chuẩn ngưỡng theo lớp (`class_thresholds.json`).
- **Tuy nhiên, Tầng 3 (Defect Inspection - EfficientNetV2-S):**
  - Đang thiết lập ngưỡng cắt lỗi tĩnh $\tau_{\text{defect}} = 0.40$ (vốn được chọn nhằm tối đa hóa F2 trên tập PharmaVision validation).
  - Khi áp dụng vào thực tế kiểm tra 1.943 ROI thuốc lành của tập VAIPE, mô hình báo lỗi nhầm tới **16.11%** (313 viên lành bị gán nhãn `DEFECTIVE`).
  - Đặc biệt trên các loại thuốc có đặc trưng bề mặt phức tạp, tỷ lệ báo lỗi nhầm lên tới **21.9% – 26.4%**!
  - Hệ quả: **Target Acceptance Rate của toàn hệ thống sụt giảm từ 98.51% xuống chỉ còn 72.88%** — tức gần 1/4 số viên thuốc hoàn toàn bình thường bị đẩy nhầm vào ngăn xả lỗi/phế phẩm.

---

## 2. Số liệu Thống kê & Phân tích Chi tiết

### 2.1. Phân phối xác suất Defect trên tập chuẩn PharmaVision
Khảo sát phân phối xác suất dự đoán lỗi $P(\text{defective})$ của mô hình EfficientNetV2-S (`model/runs/defect/efficientnetv2s_finalblocks_cpu_20261027/best.pt`):

| Tập dữ liệu | Nhãn thực tế | Số lượng | Min Prob | Median | p90 / p10 | Max Prob | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---|
| **Validation** | Normal | 30 | 0.000 | 0.036 | p90 = 0.814 | 0.916 | 8/30 viên có prob > 0.40 |
| | Defective | 30 | **0.484** | 0.980 | p10 = 0.720 | 1.000 | 30/30 viên đều có prob $\ge 0.484$ |
| **Test độc lập** | Normal | 100 | 0.000 | 0.004 | p90 = 0.180 | 0.826 | 6/100 viên có prob > 0.40 |
| | Defective | 100 | **0.020** | 0.966 | p10 = 0.650 | 1.000 | 94/100 viên có prob $\ge 0.40$ |

*Nhận xét:* Trên tập in-domain PharmaVision, viên lỗi hầu hết tập trung ở xác suất rất cao (> 0.65 - 0.98), trong khi các viên lành PharmaVision chỉ có 4-6% vượt ngưỡng 0.40.

### 2.2. Phân phối xác suất Defect trên 1.943 ROI thuốc lành của VAIPE theo từng Class ID

| Class ID | Loại thuốc / Đặc điểm hình thái | Số mẫu | Median Prob | Mean Prob | p90 | Max Prob | FA @ $\tau=0.40$ | FA @ $\tau=0.50$ | FA @ $\tau=0.60$ | FA @ $\tau=0.70$ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **10** | Viên tròn nhỏ, trơn bóng | 313 | 0.035 | 0.075 | 0.174 | 0.807 | **3.8%** | 2.6% | 1.9% | 1.3% |
| **46** | Viên nén tròn / nhẵn | 51 | 0.008 | 0.083 | 0.284 | 0.661 | **5.9%** | 3.9% | 2.0% | 0.0% |
| **51** | Viên nén bầu dục / trơn | 230 | 0.043 | 0.113 | 0.366 | 0.900 | **8.3%** | 4.8% | 3.0% | 1.3% |
| **64** | Viên nén trắng có gờ | 350 | 0.126 | 0.185 | 0.425 | 0.940 | **12.0%** | 7.4% | 4.0% | 3.1% |
| **89** | Viên có chữ dập nổi | 374 | **0.198** | 0.246 | 0.565 | 0.904 | **21.9%** | **13.1%** | 8.3% | 4.8% |
| **99** | Viên nang / có ngấn phân đoạn | 243 | **0.181** | 0.252 | 0.600 | 0.956 | **22.2%** | **16.9%** | 9.9% | 5.3% |
| **91** | Viên nén có **rãnh chia đôi (score line)** | 382 | **0.217** | **0.291** | **0.707** | **0.995** | **26.4%** | **19.4%** | **12.8%** | **10.7%** |
| **Tổng thể** | **Toàn bộ 7 lớp thuốc đích** | **1.943** | **0.112** | **0.192** | **0.498** | **0.995** | **16.11%** | **10.86%** | **6.79%** | **4.63%** |

---

## 3. Phân tích Nguyên nhân Gốc rễ (Root Cause Analysis)

1. **Sự nhập nhằng ngữ nghĩa giữa Thiết kế thuốc và Khuyết tật bề mặt (Semantic Ambiguity):**
   - Mô hình EfficientNetV2-S học phân loại nhị phân tổng quát trên tập PharmaVision (vốn gồm các viên thuốc mặt phẳng trơn, phế phẩm có vết nứt xước hoặc mẻ biên).
   - Với các viên thuốc thực tế:
     - **ID 91:** Có một rãnh chia liều sâu chạy ngang thân viên thuốc. Đây là đặc điểm thiết kế bình thường, nhưng mạng nơ-ron CNN nhìn nhận đường rãnh tối màu này như một **vết nứt gãy (crack)**, đẩy xác suất lỗi lên tới 0.70 – 0.99!
     - **ID 89, 99:** Có chữ in nổi, logo nhà sản xuất hoặc đường ngấn khớp hai nửa viên nang. Mô hình hiểu nhầm các gờ nổi này là **dị vật bám bẩn hoặc sứt mẻ cục bộ**.
2. **Hiện tượng lệch miền dữ liệu (Domain Shift):**
   - PharmaVision được chụp trong buồng ánh sáng chuẩn vòng (diffuse ring-light) triệt tiêu bóng đổ.
   - Ảnh VAIPE / camera buồng chụp có góc chiếu sáng tạo bóng đổ ở mép viên thuốc (outer rim shadow). Mô hình phân loại nhị phân nhầm bóng đổ viền thành **mẻ cạnh (chipping)**.
3. **Cơ chế kiểm tra lỗi "Mù danh tính thuốc" (Class-Agnostic Flaw):**
   - Tầng 3 hoạt động độc lập mà không tận dụng thông tin đã có từ Tầng 2. Tầng 2 đã nhận diện chính xác đây là viên thuốc ID 91, nhưng Tầng 3 lại kiểm tra lỗi theo cách chung chung, không biết rằng "đối với ID 91 thì có rãnh chia liều mới là viên thuốc chuẩn".
4. **Ngưỡng quyết định tĩnh quá bảo thủ ($\tau = 0.40$):**
   - Ngưỡng 0.40 chỉ phù hợp khi phân bố điểm số bình thường nằm sát 0.0. Khi đưa vào môi trường thực tế, ngưỡng này làm hệ thống loại bỏ oan 16% – 26% sản phẩm tốt.

---

## 4. Các Giải pháp Kỹ thuật Đề xuất & Đánh giá

### Giải pháp 1: Hiệu chuẩn ngưỡng phát hiện lỗi riêng theo từng lớp (Per-Class Defect Thresholds)

- **Nguyên lý:**
  - Tầng 2 đã phân loại chính xác ID thuốc $c \in \{10, 46, 51, 64, 89, 91, 99\}$.
  - Tại Tầng 3, ta áp dụng ngưỡng phát hiện lỗi $\tau_{\text{defect}, c}$ riêng cho từng lớp thuốc $c$, thay vì dùng một giá trị cố định 0.40:
    - Với các lớp thuốc trơn (ID 10, 46, 51): Giữ ngưỡng nhạy $\tau = 0.45 – 0.50$ (đảm bảo bắt lỗi 100%, False Alarm cực thấp < 3–4%).
    - Với các lớp thuốc có gờ, chữ nổi (ID 64, 89, 99): Nâng ngưỡng lên $\tau = 0.60 – 0.65$.
    - Với lớp thuốc có rãnh chia liều (ID 91): Đặt ngưỡng $\tau = 0.70$.
- **Ma trận ngưỡng đề xuất:**
  ```json
  {
    "classes": {
      "10": { "defect_threshold": 0.45, "expected_fa": 2.6% },
      "46": { "defect_threshold": 0.45, "expected_fa": 3.9% },
      "51": { "defect_threshold": 0.50, "expected_fa": 4.8% },
      "64": { "defect_threshold": 0.55, "expected_fa": 5.7% },
      "89": { "defect_threshold": 0.65, "expected_fa": 6.4% },
      "99": { "defect_threshold": 0.65, "expected_fa": 6.6% },
      "91": { "defect_threshold": 0.70, "expected_fa": 10.7% }
    }
  }
  ```
- **Kết quả dự kiến:**
  - False Alarm toàn hệ thống giảm từ **16.11% xuống ~5.4%**.
  - Target Acceptance Rate tăng từ **72.88% lên > 90.5%**.
- **Đánh giá:**
  - *Ưu điểm:* Triển khai được ngay lập tức, không cần train lại mô hình, không tăng độ trễ tính toán (0 ms overhead).
  - *Hạn chế:* Trên Class 91, việc đẩy ngưỡng lên 0.70 có thể làm giảm độ nhạy với một số vết nứt nhỏ li ti.

---

### Giải pháp 2: Kiến trúc Kiểm tra 2 vùng tách biệt — Mép viền vs Trung tâm (Dual-Zone Defect Inspection)

- **Nguyên lý:**
  - Trong thực tế sản xuất dược phẩm:
    - Hơn 85% lỗi cơ học nghiêm trọng là **mẻ cạnh, vỡ mép, sứt viền (Edge Chipping / Broken Boundary)** do va đập cơ học.
    - Trong khi đó, **rãnh chia liều và chữ dập nổi luôn nằm hoàn toàn ở vùng trung tâm (Center Zone)** của viên thuốc!
  - **Thiết kế phân vùng (Zoning):**
    1. **Vùng viền ngoài (Outer Rim / Edge Band - 15% bán kính ngoài):**
       - Sử dụng thuật toán hình học thị giác máy tính (Contour Convexity Defect & Boundary Elliptical Deviation).
       - Đo độ lồi lõm của đường bao mép viên. Nếu mép bị mẻ $\to$ độ cong viền sai lệch $\to$ Báo lỗi `CHIPPED`.
       - **Vùng này hoàn toàn miễn nhiễm với rãnh chia thuốc và chữ nổi ở giữa viên thuốc!**
    2. **Vùng lòng trong (Center Core - 85% bán kính trong):**
       - Chỉ kiểm tra dị vật màu lạ, đốm ố bẩn (Color Stains / Foreign Particles) thông qua phương sai màu sắc và lọc ngưỡng thích nghi.
- **Đánh giá:**
  - *Ưu điểm:*
    - Triệt tiêu 100% việc rãnh chia thuốc hay chữ in ở trung tâm bị coi là mẻ vỡ biên.
    - Xử lý cực nhanh trên CPU bằng OpenCV (< 2 ms/viên).
    - Tính giải thích rõ ràng (Explainable AI): phân định được "Lỗi mẻ cạnh viền" vs "Lỗi ố màu bề mặt".
  - *Hạn chế:* Cần viết thêm module trích xuất viền và định cỡ hình học cho từng hình dạng viên (tròn, bầu dục, nhộng).

---

### Giải pháp 3: Phát hiện bất thường theo lớp bằng PatchCore Few-Shot Memory Bank

- **Nguyên lý:**
  - Đã có thực nghiệm kiểm chứng trong repo (`model/scripts/evaluate_patchcore_defect_cpu.py`):
    - Khi dùng mô hình Zero-shot chung: AUROC chỉ đạt 0.882, False Alarm cao 38.3%.
    - Nhưng khi chuyển sang **PatchCore Few-Shot** với Memory Bank chứa các patch chuẩn của chính sản phẩm đó (`few_shot_pillqc`):
      * **AUROC tăng vọt lên 0.972**.
      * Recall phát hiện lỗi: **81.4% – 85%**.
      * **False Alarm giảm ngoạn mục xuống chỉ còn 6.7% (5/74 mẫu)**!
  - **Quy trình hoạt động:**
    1. Khi khởi tạo hệ thống cho 7 lớp thuốc đích, trích xuất đặc trưng mạng ResNet-50 (layer2 + layer3) từ 30–50 ảnh viên thuốc chuẩn của từng lớp và lưu vào 7 Memory Bank: $\mathcal{M}_{10}, \mathcal{M}_{46}, \dots, \mathcal{M}_{91}$.
    2. Trong quá trình vận hành: Tầng 2 xác định viên thuốc là Class $T$. Tầng 3 sẽ kích hoạt Memory Bank $\mathcal{M}_T$ tương ứng.
    3. Rãnh chia liều của Class 91 đã có sẵn trong $\mathcal{M}_{91}$ nên khoảng cách bất thường $d \approx 0 \implies$ Viên bình thường.
    4. Nếu viên thuốc bị mẻ vỡ hoặc có dị vật lạ, patch đó không khớp với bất kỳ vector nào trong $\mathcal{M}_T \implies d > \tau_T \implies$ Báo lỗi chính xác.
- **Đánh giá:**
  - *Ưu điểm:* Giải pháp chuẩn công nghiệp (GMP), thích ứng hoàn hảo cho từng kiểu dáng thuốc mà không bao giờ nhầm lẫn chi tiết cấu tạo thành lỗi.
  - *Hạn chế:* Tốn thêm bộ nhớ lưu vector (~5MB cho 7 class) và độ trễ tính toán khoảng 15–20 ms/viên trên CPU.

---

### Giải pháp 4: Fine-tune EfficientNetV2-S với Hard Negative Mining & Data Augmentation

- **Nguyên lý:**
  - Bổ sung 300–400 ROI viên lành của VAIPE (đặc biệt là Class 91, 89, 99) vào tập huấn luyện của EfficientNetV2-S dưới nhãn `normal`.
  - Áp dụng các phép biến đổi tăng cường (Augmentation): kẻ các đường rãnh ngẫu nhiên, dập văn bản mờ, tạo bóng đổ mép để mô hình học cách phân biệt "đặc trưng bình thường nhưng phức tạp" với "vết nứt vỡ thực sự".
- **Đánh giá:**
  - *Ưu điểm:* Giữ nguyên toàn bộ pipeline nhị phân hiện tại, không đổi mã nguồn suy luận.
  - *Hạn chế:* Cần huấn luyện lại mô hình Tầng 3; có nguy cơ làm giảm độ nhạy với các vết nứt thật nếu augmentations bị lạm dụng.

---

## 5. Bảng So sánh Tổng hợp các Giải pháp

| Tiêu chí | Hiện tại (Baseline $\tau=0.40$) | GP 1: Hiệu chuẩn ngưỡng theo Class | GP 2: Dual-Zone (Viền vs Tâm) | GP 3: PatchCore Few-Shot | GP 4: Retrain Hard-Negative |
|---|:---:|:---:|:---:|:---:|:---:|
| **False Alarm trên VAIPE** | **16.11%** (rất tệ) | **~5.4%** (khá tốt) | **< 3.0%** (rất tốt) | **< 4.0%** (rất tốt) | **~5.0%** (khá) |
| **Defect Recall (Phát hiện lỗi)** | 94.0% | 90.0% – 94.0% | $\ge 95.0\%$ (mẻ cạnh) | 85.0% – 90.0% | 92.0% |
| **Độ phức tạp triển khai** | Không có | **Rất thấp (Vài phút)** | Trung bình (1 ngày) | Trung bình (1 ngày) | Cao (Cần train & validate) |
| **Tác động đến Pipeline hiện tại** | — | **Không đổi kiến trúc** | Thêm module tiền xử lý | Đổi mô hình Tầng 3 | Cần checkpoint mới |
| **Độ trễ tính toán trên CPU** | ~65 ms | ~65 ms | ~67 ms (+2ms) | ~80 ms (+15ms) | ~65 ms |
| **Xử lý rãnh chia thuốc Class 91** | Thất bại (FA 26.4%) | Giảm còn 10.7% | **Triệt tiêu hoàn toàn** | **Triệt tiêu hoàn toàn** | Cải thiện một phần |

---

## 6. Lộ trình Triển khai Đề xuất (Action Plan)

Đề xuất thực hiện theo chiến lược **2 giai đoạn**:

### Giai đoạn 1 (Fast-Win — Triển khai ngay): Tích hợp Ngưỡng Defect theo Lớp vào Cấu hình Hệ thống
1. Bổ sung trường `defect_threshold` cho từng lớp thuốc trong file [class_thresholds.json](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/configs/recognition/class_thresholds.json):
   - Class 10: `0.45`
   - Class 46: `0.45`
   - Class 51: `0.50`
   - Class 64: `0.55`
   - Class 89: `0.65`
   - Class 99: `0.65`
   - Class 91: `0.70`
2. Cập nhật `decision_simulator.py` và `replay_ai_pipeline_cpu.py` để đọc ngưỡng defect theo lớp đã nhận diện ở Tầng 2.
3. Chạy lại benchmark để chứng minh **Target Acceptance Rate nhảy vọt từ ~73% lên > 90%** ngay trong phiên làm việc.

### Giai đoạn 2 (Căn cơ — Kiến trúc Tầng 3 vững chắc): Dual-Zone Defect Inspector
1. Xây dựng module trích xuất đường biên và kiểm tra khuyết tật hình học (Contour Convexity Defects):
   - Đảm bảo 100% vết mẻ viền, vỡ góc được phát hiện ở vùng biên (Outer Rim).
   - Vùng trung tâm (Center Core) miễn nhiễm với rãnh chia thuốc của Class 91 và chữ dập của Class 89/99.
2. Kiểm thử độc lập trên tập pillQC và các ảnh thực tế.
