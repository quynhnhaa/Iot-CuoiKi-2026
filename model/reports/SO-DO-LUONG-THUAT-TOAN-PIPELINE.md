# Sơ đồ Luồng Thuật toán Hoàn chỉnh — Pipeline AI 3 Tầng Closed-Set

**Ngày hoàn thiện:** 09/11/2026  
**Dự án:** Hệ thống Đếm & Phân loại Thuốc Tự động Dựa trên Thị giác Máy tính và IoT  
**Tác giả:** Đội ngũ Kỹ thuật AI  

---

## 1. Sơ đồ Đồ họa Độ phân giải cao (High-Resolution Diagram)

Hình ảnh sơ đồ luồng thuật toán chuẩn Mermaid sắc nét:
![Sơ đồ Luồng Thuật toán Pipeline](SO-DO-LUONG-THUAT-TOAN.png)

*Đường dẫn tệp gốc:* [SO-DO-LUONG-THUAT-TOAN.png](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/reports/SO-DO-LUONG-THUAT-TOAN.png)  
*Tệp HTML xem trực tiếp trên trình duyệt:* [SO-DO-LUONG-THUAT-TOAN.html](file:///home/nhantq/Documents/Mine/CuoiKi-IoT/model/reports/SO-DO-LUONG-THUAT-TOAN.html)

---

## 2. Sơ đồ Mã nguồn Tương tác (Mermaid Flowchart)

```mermaid
flowchart TD
    %% Khởi tạo
    Start(["Khung hình Camera Buồng chụp<br/>(RGB 640x640)"]):::startStyle --> CheckFrame{"Tầng 0: Kiểm tra Tính hợp lệ<br/>• Giải mã ảnh thành công?<br/>• Ánh sáng / Độ nét đạt chuẩn?"}:::decisionStyle

    %% Rẽ nhánh Tầng 0
    CheckFrame -- "Không đạt (Ảnh hỏng/Mờ)" --> ActWrong0["WRONG_DRUG<br/>• release_allowed = False<br/>• Giữ lại để kiểm tra thủ công"]:::dangerStyle
    CheckFrame -- "Đạt chuẩn" --> YOLO["Tầng 1: YOLOv7 Pill Detector<br/>• Quét & Dự đoán Bounding Box<br/>• Đếm số lượng viên thuốc (N)"]:::processStyle

    %% Rẽ nhánh Tầng 1
    YOLO --> CheckPills{"Kiểm tra Số lượng Viên (N)"}:::decisionStyle
    CheckPills -- "N = 0 (Không có viên)" --> ActEmpty["EMPTY_FRAME<br/>• release_allowed = False<br/>• Mâm tiếp tục quay, không đếm"]:::warningStyle
    CheckPills -- "N > 1 (Nhiều viên dính chùm)" --> ActMulti["MULTIPLE_PILLS<br/>• release_allowed = False<br/>• Cảnh báo kẹt thuốc, dừng máy"]:::warningStyle
    CheckPills -- "N = 1 (Chuẩn một viên)" --> CropROI["Cắt vùng quan tâm (ROI Pill)<br/>• Normalize ImageNet<br/>• Resize 224x224 & 360x360"]:::processStyle

    %% Tầng 2: Nhận diện thuốc
    CropROI --> PIM["Tầng 2: FGVC-PIM ResNet-50<br/>• Trích xuất đặc trưng hạt mịn<br/>• Phân loại 7 lớp thuốc đã biết<br/>• Tính Softmax & Confidence Margin"]:::processStyle
    
    PIM --> Gate2{"Cơ chế Khóa kép (Dual-Gated)<br/>1. c* == Target_ID?<br/>2. Conf >= min_conf (c)?<br/>3. Margin >= min_margin (c)?"}:::decisionStyle

    %% Rẽ nhánh Tầng 2
    Gate2 -- "Sai (Không khớp mục tiêu)" --> ActWrongDrug["WRONG_DRUG<br/>• release_allowed = False<br/>• Servo gạt vào Ngăn Thuốc sai"]:::dangerStyle
    Gate2 -- "Đúng (Khớp thuốc chỉ định)" --> DefectModel["Tầng 3: EfficientNetV2-S Retrained<br/>• Trọng số học Hard Negatives<br/>• Hiểu rãnh chia đôi & chữ dập là Normal<br/>• Tính xác suất lỗi P(defective)"]:::processStyle

    %% Tầng 3: Kiểm tra lỗi
    DefectModel --> Gate3{"Kiểm tra Ngưỡng Lỗi<br/>P(defective) < tau_defect?"}:::decisionStyle
    Gate3 -- "Sai (Có vết nứt/mẻ/vỡ)" --> ActDefect["DEFECTIVE<br/>• release_allowed = False<br/>• Servo gạt vào Ngăn Phế phẩm"]:::dangerStyle
    Gate3 -- "Đúng (Viên lành lặn)" --> CheckHW{"Tầng 4: Kiểm tra Sẵn sàng<br/>hardware_ready == True?"}:::decisionStyle

    %% Rẽ nhánh Tầng 4
    CheckHW -- "Chưa (Chế độ mô phỏng)" --> ActSimAccept["ACCEPTED (Simulated)<br/>• release_allowed = False<br/>• Chờ cảm biến rơi xác nhận"]:::infoStyle
    CheckHW -- "Sẵn sàng (Vận hành máy thật)" --> ActRelease["ACCEPTED (Released)<br/>• release_allowed = True<br/>• Mở cổng cơ cấu xả lọ<br/>• Bộ đếm tăng: Count = Count + 1"]:::successStyle

    %% Định dạng màu sắc
    classDef startStyle fill:#3B82F6,stroke:#1D4ED8,stroke-width:2px,color:#FFFFFF,font-weight:bold;
    classDef processStyle fill:#F3F4F6,stroke:#4B5563,stroke-width:2px,color:#111827;
    classDef decisionStyle fill:#FEF3C7,stroke:#D97706,stroke-width:2px,color:#92400E,font-weight:bold;
    classDef successStyle fill:#D1FAE5,stroke:#059669,stroke-width:2px,color:#065F46,font-weight:bold;
    classDef dangerStyle fill:#FEE2E2,stroke:#DC2626,stroke-width:2px,color:#991B1B,font-weight:bold;
    classDef warningStyle fill:#FFEDD5,stroke:#EA580C,stroke-width:2px,color:#9A3412,font-weight:bold;
    classDef infoStyle fill:#E0E7FF,stroke:#4338CA,stroke-width:2px,color:#3730A3,font-weight:bold;
```

---

## 3. Mô tả Chi tiết Các Bước trong Thuật toán

### Bước 0: Kiểm tra Tính Hợp lệ của Khung hình (Frame Validation)
* **Mục đích:** Đảm bảo ảnh từ camera không bị lỗi phần cứng (mất tín hiệu, quá tối do hỏng LED hoặc mờ nhòe do rung lắc mâm xoay).
* **Điều kiện:**
  * Giải mã ảnh thành công (kích thước chuẩn $640 \times 640 \times 3$).
  * Độ sáng trung bình nằm trong khoảng cho phép: $I_{\text{mean}} \in [30, 240]$.
  * Độ nét (Laplacian Variance): $\text{Var}(\nabla^2 I) \ge \text{Threshold}_{\text{blur}}$.
* **Phán quyết:** Nếu không đạt $\to$ trả về `WRONG_DRUG` (Fail-Safe: từ chối xả thuốc).

---

### Bước 1: Phát hiện & Đếm số lượng Viên thuốc (YOLOv7 Detector)
* **Đầu vào:** Khung hình chuẩn $640 \times 640$.
* **Mô hình:** YOLOv7 Single-Class (`pill`).
* **Quy tắc đếm:**
  * Số lượng hộp thuốc phát hiện được với ngưỡng tin cậy $c_{\text{det}} \ge 0.25$: ký hiệu là $N$.
  * Nếu $N = 0 \implies$ Định tuyến **`EMPTY_FRAME`** (Mâm tiếp tục quay, không xả).
  * Nếu $N > 1 \implies$ Định tuyến **`MULTIPLE_PILLS`** (Có từ 2 viên trở lên dính chùm hoặc rơi cùng một ô $\to$ dừng máy, kích hoạt còi cảnh báo).
  * Nếu $N = 1 \implies$ Cắt vùng ảnh chứa viên thuốc (ROI Bounding Box) $[x_{\min}, y_{\min}, x_{\max}, y_{\max}]$, mở rộng lề biên 5% và chuyển tiếp sang Tầng 2.

---

### Bước 2: Nhận diện Danh tính Thuốc với Cơ chế Khóa kép (FGVC-PIM Dual-Gated)
* **Mô hình:** FGVC-PIM ResNet-50 phân loại 7 lớp thuốc đích:
  $$\mathcal{C} = \{10, 46, 51, 64, 89, 91, 99\}$$
* **Tính toán đầu ra:**
  * Vector xác suất: $\mathbf{P} = \text{Softmax}(\mathbf{z})$.
  * Top-1 ID: $c^* = \arg\max \mathbf{P}$, với xác suất tin cậy $p_{\text{top1}} = \max \mathbf{P}$.
  * Khoảng cách biên an toàn (Confidence Margin):
    $$\text{Margin} = p_{\text{top1}} - p_{\text{top2}}$$
* **Điều kiện Khóa kép (Dual-Gated Logic):**
  Truy xuất cấu hình ngưỡng tối ưu riêng theo lớp từ file `class_thresholds.json`:
  $$\text{Target\_Matches} = \begin{cases} 
  \text{True} & \text{nếu } (c^* == \text{Target\_ID}) \;\land\; (p_{\text{top1}} \ge \tau_c) \;\land\; (\text{Margin} \ge \Delta_c) \\
  \text{False} & \text{ngược lại}
  \end{cases}$$
* **Hành động:** Nếu $\text{Target\_Matches} == \text{False} \implies$ Định tuyến **`WRONG_DRUG`** (Cơ cấu gạt thuốc sai sang ngăn thu hồi).

---

### Bước 3: Kiểm tra Khuyết tật Ngoại quan (EfficientNetV2-S Retrained)
* **Mô hình:** EfficientNetV2-S được tái huấn luyện với mẫu khó (Hard Negative Mining).
* **Đặc tính kỹ thuật:** Mô hình đã học sâu các đặc trưng:
  * Rãnh chia đôi (Score lines) của Class 91 là bình thường.
  * Chữ dập nổi / in chìm của Class 89 là bình thường.
  * Khớp ngấn nối vỏ nang của Class 99 là bình thường.
* **Xác định trạng thái lỗi:**
  $$\text{Defect\_Status} = \begin{cases}
  \text{normal} & \text{nếu } P(\text{defective}) < \tau_{\text{defect}} \\
  \text{defective} & \text{nếu } P(\text{defective}) \ge \tau_{\text{defect}}
  \end{cases}$$
  *(Ngưỡng tiêu chuẩn $\tau_{\text{defect}} = 0.30 - 0.40$ cho toàn hệ thống).*
* **Hành động:** Nếu $\text{Defect\_Status} == \text{defective} \implies$ Định tuyến **`DEFECTIVE`** (Cơ cấu gạt viên thuốc vào ngăn phế phẩm).

---

### Bước 4: Ra quyết định Vận hành Cơ cấu (Conservative Decision Routing)
Tổng hợp thông tin thành đối tượng `Decision`:

$$\text{Quyết định} = \begin{cases}
\textbf{ACCEPTED} & \text{khi: } N=1 \;\land\; \text{Target\_Matches} \;\land\; (\text{Defect\_Status} = \text{normal}) \\
\textbf{DEFECTIVE} & \text{khi: } N=1 \;\land\; \text{Target\_Matches} \;\land\; (\text{Defect\_Status} = \text{defective}) \\
\textbf{WRONG\_DRUG} & \text{khi: } N=1 \;\land\; \neg \text{Target\_Matches} \\
\textbf{MULTIPLE\_PILLS} & \text{khi: } N > 1 \\
\textbf{EMPTY\_FRAME} & \text{khi: } N = 0
\end{cases}$$

Chỉ khi phán quyết là **`ACCEPTED`** và cờ phần cứng `hardware_ready == True`, hệ thống mới phát lệnh mở van/cơ cấu gạt thả viên thuốc vào lọ và tăng biến đếm số lượng:
$$\text{Count}_{\text{accepted}} = \text{Count}_{\text{accepted}} + 1$$

---

## 4. Bảng Tham số Cấu hình Ngưỡng Tối ưu (`class_thresholds.json`)

| Class ID | Loại thuốc / Đặc điểm hình thái | Ngưỡng Tin cậy $\tau_c$ | Khóa Margin $\Delta_c$ | Ngưỡng Lỗi $\tau_{\text{defect}}$ | Độ đặc hiệu Chặn thuốc lạ |
|---:|---|:---:|:---:|:---:|:---:|
| **10** | Tròn nhỏ, trơn nhẵn | $0.50$ | $0.00$ | $0.40$ | **100.0%** (0 ca lọt) |
| **46** | Nén tròn nhẵn | $0.84$ | $0.00$ | $0.40$ | **99.95%** (1 ca lọt) |
| **51** | Nén bầu dục | $0.78$ | $0.00$ | $0.40$ | **100.0%** (0 ca lọt) |
| **64** | Nén trắng có gờ | $0.50$ | $0.00$ | $0.40$ | **100.0%** (0 ca lọt) |
| **89** | Có chữ dập nổi | $0.80$ | $0.00$ | $0.40$ | **100.0%** (0 ca lọt) |
| **91** | Có rãnh chia đôi | $0.50$ | $0.00$ | $0.40$ | **100.0%** (0 ca lọt) |
| **99** | Viên nang có khớp ngấn | $0.94$ | $0.00$ | $0.40$ | **99.76%** (4 ca lọt) |
| **Toàn hệ thống** | **Trung bình 7 lớp** | — | — | **0.40** | **99.96%** (FAR 0.04%) |
