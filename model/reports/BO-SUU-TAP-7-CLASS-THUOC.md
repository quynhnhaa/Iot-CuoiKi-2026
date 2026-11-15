# Bộ Sưu Tập Hình Ảnh Mẫu 7 Loại Thuốc Đích (VAIPE 7-Class)

Hệ thống nhận diện thị giác của đồ án được xây dựng ban đầu trên **7 lớp thuốc đích trong tập dữ liệu VAIPE** (Visual Class IDs: `10, 46, 51, 64, 89, 91, 99` trong [`selected-classes.json`](../configs/recognition/selected-classes.json)), đại diện cho 3 nhóm hình thái phổ biến trong dược phẩm: viên nang cứng 2 màu, viên nén tròn (phủ phim / dập số nhỏ), và viên nén thuôn dài caplet có rãnh chia & chữ dập chìm.

> **Lưu ý về nhận dạng hình ảnh:** Bộ sưu tập và mô tả dưới đây đã được đối chiếu trực tiếp trên toàn bộ ảnh ROI thực tế của tập validation ([`data/processed/vaipe/recognition/yolov7_rois/validation`](../../data/processed/vaipe/recognition/yolov7_rois/validation)) bằng script [`generate_7class_contact_sheet.py`](../scripts/generate_7class_contact_sheet.py). Các mô tả nhầm lẫn ở bản nháp trước (nhầm Class 10 là viên tròn, Class 51 là oval, Class 64 là viên trắng, Class 99 là viên nang) đã được đính chính khớp 100% với hình ảnh thật.

---

## 1. Tổng Hợp Toàn Bộ 7 Lớp Thuốc

Bức ảnh tổng hợp hiển thị 4 góc chụp tiêu biểu (bao gồm cả hai mặt đối với viên có chữ/logo dập chìm và rãnh chia) của từng lớp:

![Tổng hợp 7 lớp thuốc](figures-step-results/hinh-anh-7-class-thuoc-vaipe.png)

---

## 2. Chi Tiết Từng Lớp Thuốc Đích

*(Số liệu ROI được đo trực tiếp trên `1.943` ảnh crop tập validation; kết quả F1 / ma trận nhầm lẫn trích từ đánh giá Closed-Set 7 lớp tại [`closed-set-pipeline-benchmark-20261108.md`](closed-set-pipeline-benchmark-20261108.md).)*

### Class 10 — Viên nang cứng 2 màu Đỏ – Vàng (Capsule)

![Class 10](figures-step-results/class_10.png)

- **Hình thái thực tế:** Viên nang cứng (`Hard Capsule`) hai nửa màu **Đỏ – Vàng**, vỏ bóng phản quang, có ngấn khớp nối rõ ở giữa thân viên.
- **Kích thước & dữ liệu:** `1.653` box trong split (`1.012` train / `313` val / `328` test); trên `313` ROI validation có diện tích trung vị `559.580 px²`, tỷ lệ khung hình trung vị `1.55`.
- **Hiệu năng & thách thức AI:** Đạt **100,00% F1** (`313/313` đúng) trong bài toán Closed-Set 7 lớp nhờ sắc độ Đỏ–Vàng khác biệt hoàn toàn 6 lớp còn lại. Khi mở rộng lên 11 lớp (kiểm thử với thuốc lạ cùng họ nang 2 màu như **Class 2**), mô hình cần phân biệt tinh tế sắc độ cam/đỏ và tỷ lệ khớp vỏ nang.

---

### Class 46 — Viên nén tròn nhỏ, thân dày, mặt dập số `"5"`

![Class 46](figures-step-results/class_46.png)

- **Hình thái thực tế:** Viên nén tròn nhỏ, thân khá dày, vát mép nhẹ; bề mặt màu trắng / ngà / ánh hồng nhạt tùy điều kiện ánh sáng, **một mặt dập chìm số `"5"`**, mặt còn lại nhẵn trơn.
- **Kích thước & dữ liệu:** `507` box (`375` train / `52` val / `80` test); trên `51` ROI validation có diện tích trung vị **`34.040 px²`** (nhỏ nhất trong 7 lớp), tỷ lệ khung hình trung vị `1.03`.
- **Hiệu năng & thách thức AI:** Đạt **91,59% F1** (Precision `87,50%`, Recall `96,08%`, `49/51` đúng, `2` mẫu nhầm sang Class 51 và nhận `6` mẫu nhầm từ Class 51). Do phép `Resize` làm mất thông tin kích thước vật lý thực (`Class 51` có diện tích ROI trung vị lớn gấp ~7,2 lần `Class 46`), các ảnh mờ chữ `"5"` hoặc chụp mặt trơn rất dễ lẫn với nhóm viên nén tròn trắng khác (**Class 51**, và **Class 7** trong bài toán 11 lớp).

---

### Class 51 — Viên nén tròn trắng vát cạnh, mặt dập `"F 250"`

![Class 51](figures-step-results/class_51.png)

- **Hình thái thực tế:** Viên nén tròn màu trắng, có gờ vát cạnh; **một mặt dập chìm ký hiệu `"F 250"`**, mặt đối diện nhẵn phẳng không rãnh.
- **Kích thước & dữ liệu:** `1.008` box (`597` train / `230` val / `181` test); trên `230` ROI validation có diện tích trung vị `244.286 px²`, tỷ lệ khung hình trung vị `1.02`.
- **Hiệu năng & thách thức AI:** Đạt **98,25% F1** (Precision `99,12%`, Recall `97,39%`, `224/230` đúng; `6` viên bị nhầm sang **Class 46**). Khi viên nằm úp mặt trơn hoặc ánh sáng chói làm mờ nét chữ `"F 250"`, mô hình phải dựa vào tỷ lệ kích thước tương đối so với khung hình gốc và chi tiết viền vát để không nhầm với Class 46.

---

### Class 64 — Viên nén tròn bao phim màu Đen / Xanh đen đậm

![Class 64](figures-step-results/class_64.png)

- **Hình thái thực tế:** Viên nén tròn khum nhẹ, bao phim màu **Đen / Xanh đen đậm**, bề mặt nhẵn bóng dễ tạo đốm phản quang nhỏ dưới ánh sáng gắt.
- **Kích thước & dữ liệu:** `2.597` box (`1.831` train / `352` val / `414` test); trên `350` ROI validation có diện tích trung vị `251.158 px²`, tỷ lệ khung hình trung vị `1.03`.
- **Hiệu năng & thách thức AI:** Đạt **100,00% F1** (`350/350` đúng tuyệt đối, Precision & Recall `100,00%`) và `100,00%` chặn thuốc khác loại trong pipeline nhờ màu sắc tối đặc trưng hoàn toàn tách biệt khỏi các viên trắng/hồng/vàng-đỏ. Điểm cần lưu ý ở Tầng 3 là đốm lóa sáng (`specular highlight`) trên vỏ bóng có thể trông giống vết xước/đốm lỗi nếu không hiệu chuẩn ngưỡng phù hợp.

---

### Class 89 — Viên nén thuôn dài (Caplet) trắng, rãnh chia & chữ `"PANADOL EX"`

![Class 89](figures-step-results/class_89.png)

- **Hình thái thực tế:** Viên nén thuôn dài (`Caplet`) màu trắng; **một mặt có rãnh chia đôi (`score line`)** chạy ngang chính giữa, **mặt kia dập chìm dòng chữ `"PANADOL EX"`**.
- **Kích thước & dữ liệu:** `1.611` box (`842` train / `374` val / `395` test); trên `374` ROI validation có diện tích trung vị `416.390 px²`, tỷ lệ khung hình trung vị `1.50`.
- **Hiệu năng & thách thức AI:** Đạt **97,14% F1** (Precision `98,89%`, Recall `95,45%`, `357/374` đúng). Đây là lớp có tỷ lệ nhầm cao nhất với **Class 99** (`16` mẫu Class 89 bị đoán nhầm sang Class 99), vì khi cả hai viên nằm ngửa mặt rãnh chia (`score line`), hình dáng thuôn trắng của `PANADOL EX` và `TATANOL` gần như giống hệt nhau. Ngoài ra, chữ dập chìm và rãnh chia cũng đòi hỏi Tầng 3 phải có `Hard Negatives` để không báo nhầm thành vết nứt/dị vật.

---

### Class 91 — Viên nén thuôn dài (Caplet) hồng, rãnh chia sâu & dập logo

![Class 91](figures-step-results/class_91.png)

- **Hình thái thực tế:** Viên nén thuôn dài (`Caplet`) màu hồng nhạt; **một mặt có rãnh chia đôi sâu (`score line`)**, **mặt đối diện dập chìm biểu tượng logo hình học**.
- **Kích thước & dữ liệu:** `1.344` box (`763` train / `382` val / `199` test); trên `382` ROI validation có diện tích trung vị `453.329 px²`, tỷ lệ khung hình trung vị `1.49`.
- **Hiệu năng & thách thức AI:** Đạt **99,87% F1** (Precision `100,00%`, Recall `99,74%`, `381/382` đúng, chỉ `1` mẫu nhầm sang Class 89). Màu hồng đặc trưng giúp Tầng 2 phân tách gần như tuyệt đối với nhóm caplet trắng (`89, 99`), trong khi Tầng 3 cần được dạy nhận biết rãnh chia sâu bình thường để tránh nhầm thành viên nứt gãy.

---

### Class 99 — Viên nén thuôn dài (Caplet) trắng, rãnh chia & chữ `"TATANOL"`

![Class 99](figures-step-results/class_99.png)

- **Hình thái thực tế:** Viên nén thuôn dài (`Caplet`) màu trắng; **một mặt có rãnh chia đôi (`score line`)**, **mặt đối diện dập chìm dòng chữ `"TATANOL"`**.
- **Kích thước & dữ liệu:** `880` box (`367` train / `243` val / `270` test); trên `243` ROI validation có diện tích trung vị `477.405 px²`, tỷ lệ khung hình trung vị `1.48`.
- **Hiệu năng & thách thức AI:** Đạt **96,19% F1** (Precision `93,75%`, Recall `98,77%`, `240/243` đúng; `3` mẫu nhầm sang Class 89 và nhận `16` mẫu nhầm từ Class 89). Cặp **Class 89 ↔ Class 99** (`19/29` tổng số lỗi của toàn ma trận nhầm lẫn 7 lớp) là lý do trực tiếp thúc đẩy nâng cấp backbone sang **Scale-Aware DINOv2 ViT-B/14** để đọc tốt chi tiết chữ dập nổi vi mô.

---

## 3. Bảng Tổng Hợp Đặc Điểm Nhận Dạng & Hiệu Năng 7 Lớp

| Class ID | Dạng Bào Chế | Màu Sắc | Đặc Điểm Hai Mặt Thực Tế | Diện tích ROI trung vị (`px²`) | F1 Closed-Set 7 lớp (`n=1.943`) | Cặp Nhầm Chính / Thách Thức AI |
|:---:|---|---|---|---:|:---:|---|
| **10** | Viên nang cứng (`Capsule`) | Đỏ – Vàng | Vỏ bóng, khớp nối giữa 2 nửa | `559.580` | **100,00%** (`313/313`) | Tách biệt ở 7 lớp; sang 11 lớp cần phân biệt với nang khác (Class 2) |
| **46** | Viên nén tròn nhỏ dày | Trắng / ngà / ánh hồng | Mặt dập số `"5"` & mặt trơn | `34.040` | **91,59%** (`49/51`) | Nhỏ nhất bộ dữ liệu; dễ lẫn Class 51 (7 lớp) & Class 7 (11 lớp) khi `Resize` |
| **51** | Viên nén tròn vát cạnh | Trắng | Mặt dập `"F 250"` & mặt trơn | `244.286` | **98,25%** (`224/230`) | `6` mẫu mặt trơn / mờ chữ nhầm sang Class 46 |
| **64** | Viên nén tròn bao phim | Đen / Xanh đen đậm | Tròn bóng, dễ có điểm phản quang | `251.158` | **100,00%** (`350/350`) | Phân biệt 100%; cần chú ý đốm lóa sáng khi kiểm tra lỗi Tầng 3 |
| **89** | Viên nén thuôn (`Caplet`) | Trắng | Rãnh chia đôi & chữ `"PANADOL EX"` | `416.390` | **97,14%** (`357/374`) | Nhầm chéo mạnh với **Class 99** (`16` mẫu) khi chụp mặt rãnh chia |
| **91** | Viên nén thuôn (`Caplet`) | Hồng | Rãnh chia sâu & dập logo hình học | `453.329` | **99,87%** (`381/382`) | Rãnh chia sâu từng gây báo lỗi giả ở Tầng 3 trước khi thêm Hard Negatives |
| **99** | Viên nén thuôn (`Caplet`) | Trắng | Rãnh chia đôi & chữ `"TATANOL"` | `477.405` | **96,19%** (`240/243`) | Cùng kiểu dáng caplet trắng rãnh chia với **Class 89** (`3` mẫu nhầm sang 89) |
