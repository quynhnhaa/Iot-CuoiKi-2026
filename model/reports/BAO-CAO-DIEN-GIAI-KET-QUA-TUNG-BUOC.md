# Báo cáo diễn giải kết quả AI theo từng bước

*Cập nhật: 28/10/2026. Phạm vi: các phép thử đã ghi trong [báo cáo công việc](BAO-CAO-CONG-VIEC-AI.md), [báo cáo tiến độ](BAO-CAO-TIEN-DO-AI.md) và [nhật ký](NHAT-KY-LAM-VIEC-AI.md). Đây là bản giải thích số liệu, không phải kết quả đánh giá máy cấp phát hoàn chỉnh.*

## Cách đọc biểu đồ

Các bảng dưới đây dùng thanh `█` để nhìn nhanh. **Số in đậm mới là kết quả chính xác**; mỗi biểu đồ ghi đơn vị và mẫu số riêng. AP/F1/accuracy, tỷ lệ nhận viên đúng và tỷ lệ thuốc lạ lọt đo những việc khác nhau. Những kết quả trước khi sửa nhãn VAIPE 107 chỉ có giá trị theo dõi lịch sử. Validation đã được dùng nhiều lần để nghiên cứu nên các cải thiện nhỏ trên đó cần tập mới để xác nhận.

## Bước 1 — Làm sạch và chia dữ liệu VAIPE

**Vì sao làm:** ảnh hoặc box lỗi có thể làm lệch huấn luyện và đánh giá. Ảnh cùng nhóm chụp phải ở cùng một split để tránh ảnh gần giống xuất hiện ở cả train và test.

![Biểu đồ số ảnh và số box viên trong ba tập VAIPE](figures-step-results/01-vaipe-split.png)

| Kết quả | Số lượng | Biểu đồ (mỗi `█` ≈ 500 ảnh) |
|---|---:|---|
| Ảnh/nhãn gốc | 9.502 | `███████████████████` |
| Cặp lỗi loại đồng thời ảnh và nhãn | 26 | `< 1 khối` |
| Cặp hợp lệ | **9.476** | `███████████████████` |
| Train | **6.633 ảnh / 21.103 box / 829 nhóm** | `█████████████` |
| Validation | **1.421 ảnh / 5.794 box / 172 nhóm** | `███` |
| Test | **1.422 ảnh / 5.810 box / 172 nhóm** | `███` |

**Biểu đồ cho biết gì:** 26 cặp bị loại gồm 1 JPEG lỗi và 25 nhãn có box vượt kích thước ảnh sau EXIF. Tỷ lệ ảnh xấp xỉ 70/15/15; box không cần theo đúng tỷ lệ đó vì một ảnh có thể chứa nhiều viên. Không thấy `group_id` giao nhau giữa ba split.

**Rút ra:** có nền dữ liệu hợp lệ để đánh giá *trên VAIPE*. Điều này chưa chứng minh model chạy tốt với camera máy. [Nguồn](data-foundation-summary.md).

## Bước 2 — Phát hiện vị trí viên thuốc

**Vì sao làm:** detector tìm mọi viên dưới một nhãn `pill`; bộ nhận diện 7 ID chỉ chạy trên vùng viên đã cắt. YOLOv7, DINO và YOLO11s được chấm lại bằng cùng COCOeval trên test VAIPE.

![Biểu đồ AP và lỗi hộp của YOLOv7, YOLO11s, DINO](figures-step-results/02-detector-comparison.png)

| Model | AP@0.5:0.95 test (mỗi `█` ≈ 5 điểm %) | AP@0.75 | Kết quả ở confidence 0,25 |
|---|---|---:|---|
| **YOLOv7** | `███████████████` **74,22%** | **86,92%** | **5.791 TP / 32 FP / 19 FN** |
| YOLO11s | `███████████████` **73,09%** | 85,18% | 5.777 TP / 66 FP / 33 FN |
| DINO/ResNet-50 | `██████████████` **71,47%** | 84,48% | 5.783 TP / 37 FP / 27 FN |

**Biểu đồ cho biết gì:** AP đo chất lượng hộp qua nhiều ngưỡng IoU và score; tại ngưỡng chẩn đoán 0,25, TP là viên được tìm đúng, FP là hộp thừa, FN là viên bị bỏ sót. YOLOv7 có AP validation **76,76%**, YOLO11s **76,31%**, DINO **73,31%**. Checkpoint được chọn bằng validation; test xác nhận xu hướng. YOLO11s được train 30 epoch, ảnh 640 px, batch 8 như YOLOv7 nhưng kiến trúc và mặc định huấn luyện khác; nó có 9,4 triệu tham số so với khoảng 36,5 triệu của YOLOv7.

**Rút ra:** giữ YOLOv7 làm nguồn ROI vì kết quả của cấu hình đã chạy nhỉnh hơn và ít hộp sai hơn. Không suy ra mọi biến thể YOLO11 đều kém. Số đo GPU của YOLO11s và YOLOv7 không cùng quy trình, cũng chưa phải tốc độ Raspberry Pi. [So sánh YOLOv7/DINO](pill-detector-common-benchmark.md) · [YOLO11s](BAO-CAO-TIEN-DO-AI.md#3-phát-hiện-viên-và-tạo-roi).

## Bước 3 — Nhận diện 7 ID đã biết

**Vì sao làm:** sau khi tìm thấy viên, cần phân biệt bảy ID được chọn: 64, 91, 89, 99, 51, 46, 10. Đây là nhãn hình ảnh VAIPE, không xác minh hoạt chất.

![Biểu đồ F1 từng ID của bộ nhận diện bảy lớp](figures-step-results/03-recognition-seven-ids.png)

| Tập ROI khớp detector với nhãn | Số crop | Biểu đồ (mỗi `█` ≈ 500 ROI) |
|---|---:|---|
| Train | **5.782** | `████████████` |
| Validation | **1.943** | `████` |
| Test | **1.865** | `████` |

| Kết quả FGVC-PIM trên 1.865 ROI test | Giá trị |
|---|---:|
| Accuracy | **97,75%** |
| Macro F1 | **97,79%** |
| Nhầm ID 89 thành 99 | **30 ROI** |

**Biểu đồ cho biết gì:** 6.633 ảnh train ở bước trước dùng để học *tìm viên*; bộ nhận diện 7 ID học trên 5.782 **ảnh cắt từng viên**. FGVC-PIM phân biệt tốt trong bảy lớp nhưng còn nhầm cặp gần giống 89/99.

**Rút ra:** kết quả 97,75% là **closed-set**: gặp thuốc ngoài bảy ID, model vẫn chọn một trong bảy. Chưa thể dùng chỉ số này để cho thả viên. [Nguồn](recognition-pim-7class-test.md).

## Bước 4 — Thử từ chối thuốc lạ: giao thức ban đầu

**Vì sao làm:** một viên lạ có thể bị tầng 7 lớp gọi nhầm thành thuốc mục tiêu. Cổng open-set cần đồng thời nhận nhiều viên đúng và chặn viên lạ.

![Biểu đồ đánh đổi giữa nhận viên đúng và thuốc lạ lọt trước khi sửa nhãn 107](figures-step-results/04-open-set-historical.png)

| Lần thử theo thứ tự | Known đúng được nhận | Unknown lọt | Điều biểu đồ cho thấy → rút ra |
|---|---:|---:|---|
| ArcFace/SupCon, test đầu tiên | **16,35%** | **19/3.927** | Ngưỡng chặn nhiều thuốc lạ nhưng loại khoảng 84% viên đúng; không dùng. |
| MLP rejector học ví dụ âm, validation giữ riêng | **25,03%** | **2/1.710** | Ít lọt hơn nhưng bốn ID known bị loại hết. |
| Verifier bảy đầu theo ID | **39,75%** | **14/1.710** | Tăng độ phủ; ID 46 và 10 vẫn 0 mẫu được nhận. |
| Fine-tune PIM ArcFace rồi train verifier | **42,78%** | **29/1.710** | Macro F1 closed-set tăng 97,72→97,88%, nhưng thuốc lạ lọt nhiều hơn; không chọn. |
| Thêm màu HSV/RGB vào verifier | **29,30%** | **3/1.710** | Ít lọt hơn nhưng độ phủ giảm; không chọn. |

**Biểu đồ cho biết gì:** các phương án đổi số viên đúng được nhận lấy số thuốc lạ lọt. Dòng SupCon là **test cũ**, các dòng sau dùng **validation giữ riêng**; không xếp hạng trực tiếp chúng bằng một con số. Lúc này tập unknown còn chứa nhãn 107.

**Rút ra:** tăng F1 phân loại không tự động tăng an toàn của cổng từ chối. Audit cho thấy PIM dự đoán đúng **28/28 ID 46** và **38/38 ID 10**, nhưng verifier loại hết: nút thắt ở điểm xác minh, không phải chỉ ở đầu phân loại. [SupCon](recognition-open-set-benchmark.md) · [rejector](recognition-negative-rejector-validation.md) · [verifier/fine-tune](recognition-algorithm-improvement-20261027.md) · [màu](recognition-color-feature-study-20261027.md).

### Thử thêm đặc trưng và sửa cách chia thuốc lạ

| Lần thử | Known đúng được nhận | Unknown lọt | Điều rút ra |
|---|---:|---:|---|
| Đầu tám trạng thái | **36,59%** | **10/1.916** | Chưa vượt mốc theo cả hai mục tiêu. |
| PIM outlier exposure | **30,54%** | **7/1.916** | Từ chối viên đúng quá nhiều. |
| Feature PIM + ResNet layer4 | **40,44%** | **14/1.916** | Có tín hiệu vùng ảnh, vẫn lọt ID lạ. |
| Feature không gian layer4 | **41,27%** | **11/1.916** | Ứng viên nghiên cứu, ID 46 vẫn 0/28. |
| PIM + DINOv2 | **34,39%** | **8/1.916** | Chưa cải thiện tổng thể. |
| Tăng âm train lên 62 ID | **42,76% trên calibration** | **46/1.916 trên đánh giá** | Hai cột khác phía đánh giá, không được xem là cặp thắng; lọt 2,40%. |

**Biểu đồ cho biết gì:** khi chia unknown theo **ID không giao nhau**, phần đánh giá có 1.916 ROI thuộc ID lạ chưa dùng chọn ngưỡng. Một cách chia chỉ theo nhóm ảnh có thể còn lặp *cùng ID thuốc lạ* ở hai phía, tạo kết quả lạc quan.

**Rút ra:** đặc trưng tốt hơn trên lớp đã biết chưa giải quyết được việc gặp danh tính lạ mới. Các tỷ lệ known ở bảng này theo giao thức lịch sử; không so trực tiếp với bảng đã sửa nhãn 107 bên dưới. [Nguồn](recognition-autonomous-research-20261027.md).

## Bước 5 — Sửa nhãn 107 và đo lại open-set

**Vì sao làm:** VAIPE dùng 107 cho “ngoài đơn thuốc” theo ngữ cảnh đơn, không phải một ngoại hình viên cố định. Đã loại 6.458 ROI 107 khỏi unknown train và 1.005 khỏi unknown validation, rồi đánh giá lại. Ngưỡng chọn trên calibration; phía báo cáo gồm **727 known** và **1.414 unknown thuộc ID chưa thấy khi chọn ngưỡng**.

![Biểu đồ nhận đúng và ID lạ lọt theo giao thức đã bỏ nhãn 107](figures-step-results/05-open-set-corrected.png)

| Cổng | Known nhận đúng (mỗi `█` ≈ 5 điểm %) | ID lạ lọt (mỗi `█` ≈ 5 ROI) |
|---|---|---|
| PIM + verifier gốc | `███████████` **404/727 = 55,57%** | `█████` **26/1.414 = 1,84%** |
| Feature không gian | `███████████` **387/727 = 53,23%** | `█████` **25/1.414 = 1,77%** |

**Biểu đồ cho biết gì:** cả hai cổng cho lọt hơn mục tiêu khảo sát **1%** trên ID mới. Feature không gian giảm một lỗi lạ nhưng cũng mất 17 viên đúng.

**Rút ra:** không chọn cổng mới, chưa bật `ACCEPTED`. Đây là validation đã được xem nhiều lần, không phải test độc lập mới. [Nguồn](recognition-vaipe-solution-review-cpu-20261027.md).

## Bước 6 — Các phép thử open-set sau khi sửa 107

### 6A. Điểm OOD hậu kiểm trên CPU

**Vì sao làm:** thử chấm thuốc lạ từ đặc trưng PIM đã có, không huấn luyện thêm trọng số mạng. Gaussian/kNN/ViM vẫn tính thống kê hoặc lưu bank từ train-known.

| Cách chấm | Known nhận đúng | ID lạ lọt /1.414 | Điều rút ra |
|---|---:|---:|---|
| Cổng gốc | **55,57%** | **26** | Mốc so sánh. |
| MSP / energy / ViM | **19,94% / 15,82% / 20,77%** | **36 / 41 / 38** | Vừa nhận ít viên đúng, vừa lọt nhiều hơn mốc. |
| Mahalanobis / relative Mahalanobis | **25,72% / 6,74%** | **26 / 28** | Không tăng độ phủ; Mahalanobis nhận được 6/28 ID 46. |
| kNN k=1 / k=10 | **8,25% / 12,79%** | **7 / 11** | Ít lọt nhưng gần như từ chối hết viên đúng. |
| Mahalanobis so tâm âm train | **28,47%** | **3** | Chỉ phủ tốt ID 91/89; không dùng. |

**Biểu đồ cho biết gì:** không có điểm hậu kiểm nào nhận nhiều viên đúng như cổng gốc mà vẫn giảm lỗi lạ. Lần chạy Mahalanobis ban đầu cho **60,66% / 27 lọt** bị loại vì ID âm train trùng ID unknown đánh giá.

**Rút ra:** “không train” là lựa chọn của phép thử hậu kiểm, **không phải do dùng CPU**. [Nguồn](recognition-posthoc-ood-cpu-20261027.md).

### 6B. Học thêm ID âm, verifier mới và đối chiếu ảnh mẫu

**Vì sao làm:** model bảy lớp chưa biết nhiều danh tính lạ; thử DINOv2 toàn ID, đầu MLP, mạng so cặp và so ảnh mẫu thuốc mục tiêu.

![Biểu đồ đánh đổi giữa nhận đúng và ID lạ lọt cho các cổng theo thuốc mục tiêu](figures-step-results/06-target-verification.png)

| Phương án | Known đúng được nhận | ID lạ lọt | Điều rút ra |
|---|---:|---:|---|
| DINOv2 nhiều ID, tập âm `strict` | **48,56%** | **32/1.414** | Closed-set 7 ID đạt 98,76% nhưng từ chối ID mới không tốt hơn mốc. |
| Cổng theo mục tiêu gốc | **337/727** | **24 trường hợp** | Mốc cho các hàng theo mục tiêu. |
| MLP theo mục tiêu trên CPU | **368/727** | **25** | Tăng 31 viên đúng, lỗi lạ tăng 1; không thay cổng. |
| Mạng so cặp PIM + DINOv2 trên CPU | **283/727** | **40** | Kém mốc ở cả hai chỉ tiêu. |
| Cosine PIM + DINOv2 ảnh mẫu | **190/727** | **16** | Giảm lỗi bằng cách mất nhiều viên đúng. |
| PIM gốc × DINOv2 CLS ảnh mẫu | **346/727** | **16** | Hơn mốc +9 đúng, −8 lọt; ứng viên nghiên cứu. |
| PIM × patch DINOv2 | **287/727** | **18** | Tín hiệu patch chưa giúp bằng CLS toàn viên. |
| PIM × CLS vùng giữa 70% | **343/727** | **14** | Ít lọt hơn nhưng nhận ít hơn bản CLS toàn ROI. |
| PIM × CLS đa cửa sổ | **352/727** | **20** | Nhận thêm 6 so với CLS toàn ROI nhưng lọt thêm 4. |

**Biểu đồ cho biết gì:** từ dòng “cổng theo mục tiêu” trở xuống, số lỗi unknown **gộp bảy tình huống mục tiêu** trên cùng 1.414 ROI, không phải tỷ lệ sai của một mẻ máy. DINOv2 `strict` dùng chính sách khác nên chỉ đối chiếu ở mức nghiên cứu. Bản DINOv2 có tập âm trùng ID dùng chọn ngưỡng cho 93–97% known nhưng lọt 127–224/1.414; không chọn. Việc học nhiều ID âm đã biết không bảo đảm từ chối ID chưa từng thấy.

**Rút ra:** PIM × DINOv2 CLS có cải thiện nhỏ, chưa đủ để triển khai vì validation đã được xem nhiều lần. ID 46 vẫn **0/28** ở các biến thể ảnh mẫu; cắt vùng giữa không giải quyết vấn đề. [DINOv2 nhiều ID](recognition-fullid-dinov2-gpu-20261027.md) · [nhật ký ảnh mẫu](NHAT-KY-LAM-VIEC-AI.md#28102026--nghiên-cứu-và-thử-thay-nhánh-nhận-diện-bằng-đối-chiếu-ảnh-mẫu).

### 6C. NNDR, EVT và PatchCore cho danh tính

| Phương án | Known đúng /727 | ID lạ lọt | Known khác mục tiêu lọt | Điều rút ra |
|---|---:|---:|---:|---|
| Cổng mục tiêu gốc | **337** | **24** | **0** | Mốc cùng giao thức. |
| NNDR có âm, ngưỡng zero | **153** | **5** | — | Lỗi lạ giảm, độ phủ còn dưới một nửa mốc. |
| NNDR theo known, ngưỡng zero | **155** | **9** | — | Cùng đánh đổi. |
| NNDR có âm, EVT | **411** | **179** | — | Ngưỡng tổng quát kém sang ID mới. |
| PatchCore max / top-10 | **45 / 58** | **2 / 2** | **6 / 9** | Từ chối gần hết viên đúng, còn lọt known sai. |

**Biểu đồ cho biết gì:** làm ngưỡng chặt có thể tạo số “thuốc lạ lọt” đẹp nhưng máy sẽ từ chối cả viên đúng. EVT tăng độ phủ nhưng đánh đổi bằng 179 trường hợp lạ lọt.

**Rút ra:** không chọn NNDR, EVT hay PatchCore làm cổng danh tính. [Chi tiết và giao thức](BAO-CAO-CONG-VIEC-AI.md#54b-thử-các-đề-xuất-trong-cai-tien-pipeline-aimd-cpu-2810).

### 6D. Vì sao ID 46 vẫn bị từ chối

PIM phân loại đúng 28/28 ROI ID 46 ở nhóm audit, nhưng điểm verifier của một ID khác có thể cao hơn ID 46: khoảng **0,849** so với tối đa **0,834** trên calibration. Nếu hạ ngưỡng để nhận ID 46, viên khác có thể lọt. Trong 51 ROI validation, chỉ khoảng **12–14 ảnh** nhìn được chữ khắc nông; đây là ước lượng bằng mắt. Màu cùng ID thay đổi mạnh theo ánh sáng.

**Biểu đồ/ảnh cho biết gì:** [bảng 51 ROI validation](id46-audit-20261028/id46-validation-all.jpg) và [24 ROI train](id46-audit-20261028/id46-train-examples.jpg) cho thấy chi tiết phân biệt quá nhỏ hoặc mờ ở nhiều ảnh.

**Rút ra:** thêm OCR trên chính ảnh VAIPE này chưa có cơ sở; cần ảnh viên lớn, nét và ánh sáng chiếu chếch từ buồng chụp thật trước khi đánh giá lại.

## Bước 7 — Kiểm tra viên nguyên và viên lỗi

**Vì sao làm:** đúng ID vẫn chưa đủ; viên sứt, nứt hoặc vỡ phải bị giữ lại. PharmaVision dùng để học `normal/defective`; pillQC là phép kiểm tra chuyển sang miền ảnh khác.

![Biểu đồ fine-tune trên PharmaVision và suy giảm recall khi chuyển sang pillQC](figures-step-results/07-defect-domain-shift.png)

| Lần thử | Bắt viên lỗi | Viên tốt báo lỗi | Biểu đồ cho biết gì → rút ra |
|---|---:|---:|---|
| ResNet-50 đóng băng, PharmaVision validation | **30/30** | **24/30** | Không bỏ sót trong 30 ảnh nhưng báo nhầm 80% viên tốt. |
| ResNet-50 đóng băng, PharmaVision test | **96/100** | **56/100** | Baseline còn bỏ sót và báo nhầm nhiều. |
| EfficientNetV2-S đóng băng, PharmaVision test | **96/100** | **62/100** | Không hơn ResNet-50 trên test. |
| EfficientNetV2-S đóng băng, validation | **29/30** | **19/30** | Mốc cùng validation để fine-tune. |
| EfficientNetV2-S fine-tune block cuối, validation | **30/30** | **8/30** | Tốt hơn mốc validation, nhưng chỉ 60 ảnh dùng chọn checkpoint/ngưỡng. |
| Cùng checkpoint/ngưỡng trên pillQC | **26/43 = 60,47%** | **2/149** | Bỏ sót 17 viên sứt ở miền mới. |

**Biểu đồ cho biết gì:** fine-tune hai block cuối **vẫn chạy trên CPU** và cải thiện PharmaVision validation, nhưng kết quả pillQC giảm mạnh. Không dùng pillQC để đặt lại ngưỡng sau khi xem kết quả.

**Rút ra:** model lỗi hiện tại chưa đủ tin cậy cho ảnh camera khác miền. [Chi tiết](BAO-CAO-TIEN-DO-AI.md#5-kiểm-tra-viên-lỗi).

### Các lần thử sửa nhánh lỗi trên CPU

![Biểu đồ đánh đổi giữa bắt viên sứt và báo nhầm viên tốt của các phương án trên pillQC](figures-step-results/08-defect-alternatives.png)

| Phương án trên pillQC | Bắt viên sứt /43 | Viên tốt báo lỗi | Điều rút ra |
|---|---:|---:|---|
| EfficientNetV2-S gốc | **26** | **2/149** | Mốc ngoài miền. |
| BN-TTA từ 19 ảnh điện thoại, thay hẳn / pha 50:50 | **18 / 23** | **0/149 / 0/149** | Ít báo nhầm nhưng bỏ sót thêm; ảnh điện thoại chưa giúp chuyển sang pillQC. |
| BN-TTA từ chính pillQC | **39** | **34/149** | Bắt thêm lỗi nhưng báo nhầm quá nhiều. |
| PatchCore bank 190 viên tốt PharmaVision | **39** | **57/149** | Bank khác miền không ổn. |
| PatchCore bank 50 viên tốt pillQC | **35** | **5/74** | Cùng miền có ích, nhưng đã thấy viên tốt pillQC; không cùng điều kiện với mốc. |

**Biểu đồ cho biết gì:** PatchCore cùng miền đạt AUROC khoảng **0,972** qua sáu cách chia, nhưng ngưỡng từ 25 viên tốt làm số viên sứt bắt được dao động **16–38/43**. Thử ngưỡng bằng vết sứt nhân tạo với điểm top-10 cho trung bình **38,2/43**, khoảng **37–39/43**; viên tốt báo lỗi trung bình **3,7/74**. EVT cho **27,7/43**, không cải thiện.

**Rút ra:** PatchCore cùng miền và ngưỡng vết sứt nhân tạo là hướng nghiên cứu cho buồng chụp cố định, nhưng vết nhân tạo có thể giống pillQC quá mức, recall trung bình còn dưới 95% và chưa thử camera máy. AnomalyCLIP/WinCLIP chưa chạy vì thiếu mã/trọng số; không có kết quả để vẽ. [Chi tiết](BAO-CAO-CONG-VIEC-AI.md#64-thử-các-đề-xuất-trong-cai-tien-pipeline-aimd-cho-nhánh-lỗi-cpu-2810).

## Bước 8 — Ảnh điện thoại pilot và replay pipeline

**Ảnh điện thoại:** 19 ảnh của 5 tên thuốc, chưa có split theo viên vật lý và phiên chụp. Detector cho **17 ảnh một hộp**, **2 ảnh hai hộp**; hai ảnh hai hộp là hai mảnh của một viên vỡ. So leave-one-out trên ảnh cắt: DINOv2 đúng **17/19**, màu + kích thước đúng **16/19**. Viên chỉ chiếm **1,2–6%** khung hình.

**Biểu đồ cho biết gì:** model có thể tìm vùng viên trong một số ảnh điện thoại; DINOv2 và màu sai ở các cặp khác nhau. Vì ảnh ít, có cùng viên/phiên và chưa có nhãn box chuẩn, không gọi các tỷ lệ này là độ chính xác camera máy.

**Rút ra:** cần chụp gần hơn, nền/đèn cố định, ghi viên vật lý và phiên; không dùng 19 ảnh để train hay chốt ngưỡng.

| Replay CPU | Số hộp | Quyết định | Thời gian |
|---|---:|---|---:|
| `VAIPE_P_306_0` | 1 | `WRONG_DRUG` | 528 ms |
| `VAIPE_P_102_14` | 1 | `WRONG_DRUG` | 384 ms |
| `VAIPE_P_1027_0` | 2 | `MULTIPLE_PILLS` | 307 ms |
| Frame trống giả lập | 0 | `EMPTY_FRAME` | 181 ms |

**Biểu đồ cho biết gì:** bốn ca đi qua chuỗi xử lý mà **0 lệnh thả, 0 lần tăng bộ đếm**; 16/16 kiểm thử luồng quyết định đạt. Cổng danh tính được cố định đóng, vì vậy kết quả này kiểm tra logic dừng, không đo tỷ lệ chấp nhận đúng.

**Rút ra:** pipeline replay xử lý an toàn các ca mẫu trên laptop CPU. Chưa có thời gian end-to-end trên Raspberry Pi, camera, động cơ và cảm biến thật. [Nguồn](BAO-CAO-CONG-VIEC-AI.md#8-chạy-thử-pipeline-trên-cpu-replay).

## Nguyên nhân dẫn đến từng lần cải tiến

Đọc mỗi hàng theo mạch **kết quả/vấn đề quan sát được → nguyên nhân hoặc giả thuyết → phép thử → kết quả và quyết định**. “Giả thuyết” là lý do để thử, không phải nguyên nhân đã được chứng minh. Các con số dùng đúng giao thức ở phần trên; **không so trực tiếp các hàng khác mẫu số**. Đề tài máy thật yêu cầu [so viên với một mẫu chuẩn của mẻ](../../DeTai/de-tai-may-dem-va-loai-vien-loi-ai.md); benchmark bảy ID VAIPE là bước nghiên cứu để xây nền thuật toán.

### Nền dữ liệu và tầng 1 — tìm viên

| Bước | Vấn đề quan sát được | Vì sao dẫn đến cách làm đó | Kết quả / quyết định |
|---|---|---|---|
| Audit VAIPE | 1 JPEG lỗi, 25 nhãn có box vượt kích thước ảnh sau EXIF | Ảnh hoặc nhãn lỗi làm sai train và metric; chỉ bỏ một bên sẽ lệch cặp | Loại đồng thời 26 cặp; còn 9.476 cặp hợp lệ. |
| Split theo nhóm chụp | Một phiên chụp có nhiều ảnh gần giống | Chia từng ảnh ngẫu nhiên có thể đưa cùng nhóm vào train và test | 70/15/15 theo nhóm; không thấy nhóm giao nhau. |
| YOLOv7 một lớp `pill` | Máy cần tìm viên trước khi biết đó là thuốc nào | Detector chỉ học bảy ID sẽ bỏ qua viên thuộc ID khác | Dùng toàn bộ nhãn viên hợp lệ để train detector một lớp. |
| DINO làm đối chứng | Một checkpoint YOLOv7 chưa cho biết có phương án định vị tốt hơn không | Cần mốc kiến trúc khác trên cùng dữ liệu | DINO đạt AP test 71,47%, thấp hơn YOLOv7 74,22%; giữ làm mốc. |
| Chấm lại bằng COCOeval chung | Metric in riêng của hai framework chưa chắc tương đương | Cần cùng IoU, max detections và cách tính AP | YOLOv7 validation 76,76% > DINO 73,31%; chọn YOLOv7 bằng validation. |
| Thử YOLO11s | Cần kiểm tra model nhẹ hơn cho hướng Raspberry Pi; phiên bản mới không bảo đảm tốt hơn | Train cùng split, 640 px, 30 epoch, batch 8 rồi chấm chung | YOLO11s test 73,09%, FP/FN 66/33 so với YOLOv7 74,22%, 32/19; chưa thay nguồn ROI. |
| Xuất ROI từ hộp dự đoán | Classifier chạy thật sẽ nhận crop từ detector, không phải crop nhãn hoàn hảo | Ghép một-một hộp YOLOv7 với nhãn và cắt lề 10% | 9.590 ROI bảy ID; 10 nhãn không ghép được được ghi riêng. |

### Tầng 2 và tầng 3 — nhận diện, xác minh đúng mẫu, từ chối ID lạ

| Bước | Vấn đề quan sát được | Vì sao dẫn đến cách làm đó | Kết quả / quyết định |
|---|---|---|---|
| FGVC-PIM bảy ID | Có ROI, nhưng detector chỉ trả vị trí viên | Cần baseline phân biệt các ID gần giống như 89/99 và 51/46 | Macro F1 test 97,79%; 30 ROI ID 89 bị đoán thành 99. |
| Mở tầng 3 open-set | Closed-set bắt buộc gán mọi viên vào một trong bảy ID | Thuốc ngoài bảy ID có thể bị gọi thành thuốc mục tiêu rồi cho qua | Thử cổng xác minh danh tính trước `ACCEPTED`. |
| ArcFace / SupCon và ngưỡng | Cần xem embedding có giúp từ chối viên lạ không | Học biểu diễn từ known rồi chọn ngưỡng trên validation | SupCon test chỉ nhận 16,35% known, lọt 19/3.927 unknown; không dùng. Giao thức cũ còn nhãn 107. |
| Xem ảnh và điểm lỗi | 38 ROI unknown lọt validation, nhiều điểm gần 1,0 | Điểm tự tin cao không tách được viên lạ; cần biết lỗi tập trung ở ảnh/ID nào | Phát hiện nhiều lỗi liên quan ID 107 và ID gần giống; chuyển sang bộ từ chối học ví dụ âm. |
| MLP rejector với ID âm train tách ID đánh giá | SupCon từ chối quá nhiều viên đúng mà vẫn có viên lạ lọt | Dạy cổng bằng thuốc lạ đã biết, kiểm tra trên ID lạ chưa thấy | Nhận 25,03% known, lọt 2/1.710; bốn ID known bị từ chối hết. |
| Verifier bảy đầu theo ID | Một điểm MLP chung loại sạch ID 99, 51, 46, 10 | Mỗi thuốc mục tiêu có phân bố điểm và đối thủ gần giống khác nhau | Nhận 39,75% known, lọt 14/1.710; ID 46/10 vẫn 0. |
| Fine-tune PIM với ArcFace cân bằng | Giả thuyết embedding PIM chưa tách đủ các lớp gần giống | Cập nhật backbone rồi train lại verifier | F1 closed-set validation 97,72→97,88%, nhưng unknown lọt 14→29; không chọn. |
| Audit riêng ID 46 và 10 | Sau fine-tune hai ID vẫn bị cổng loại hết | Cần biết classifier đoán sai hay verifier chấm quá thấp | PIM đúng 28/28 ID 46 và 38/38 ID 10; nút thắt ở cổng xác minh. |
| Thêm HSV/RGB | Một số thuốc lạ giống ID 10 về hình, có thể khác màu | Ghép đặc trưng màu với embedding PIM | Unknown lọt 14→3 nhưng known nhận 39,75→29,30%; ID 46/10 vẫn 0. |
| kNN và đầu tám trạng thái | MLP/verifier chưa tạo ranh giới tốt | Thử lân cận embedding và lớp trạng thái lạ riêng | Đầu tám trạng thái nhận 36,59% known, lọt 10/1.916; không vượt mốc. |
| Outlier exposure | Thuốc lạ train có thể giúp cổng học ranh giới | Fine-tune PIM với âm train | Nhận 30,54% known, lọt 7/1.916; mất quá nhiều độ phủ. |
| ResNet layer4 và đặc trưng không gian | Chữ khắc/rãnh nhỏ có thể bị mất trong embedding toàn viên | Ghép feature map vùng ảnh hoặc thống kê không gian | Biến thể không gian nhận 41,27% known, lọt 11/1.916; ID 46 vẫn 0. |
| Ghép DINOv2 | PIM có thể thiếu tín hiệu tự giám sát về hình và bề mặt | Trích đặc trưng DINOv2 và ghép với PIM | Nhận 34,39% known, lọt 8/1.916; không chọn. |
| Tăng âm train lên 62 ID | Âm 33 ID có thể chưa đủ đa dạng | Lấy thêm ROI từ các ID âm không thuộc phía đánh giá | Calibration known 42,76%, nhưng 46/1.916 ID lạ mới lọt; không chọn. |
| Chia unknown theo ID không giao nhau | Chia theo nhóm ảnh vẫn có thể lặp cùng **ID lạ** ở calibration và đánh giá | Muốn kiểm tra khả năng gặp loại chưa từng dùng chọn ngưỡng | Dùng 1.917 calibration / 1.916 ID lạ giữ riêng trong lượt lịch sử. |
| Sửa nhãn 107 | Đọc thể lệ/mã đội thi: 107 là “ngoài đơn” theo ngữ cảnh, không phải một hình dạng thuốc | Tính 107 là ID thuốc lạ làm sai tập âm và kết luận open-set | Loại 107 khỏi unknown train/validation; đo lại trên 727 known và 1.414 ID lạ chưa thấy. |
| Cổng theo ID thuốc mục tiêu | Đề tài là một mẫu chuẩn cho mỗi mẻ, không phải chỉ hỏi “có giống một trong bảy ID?” | Chọn trước ID mục tiêu rồi xác minh riêng ID đó | Mốc mục tiêu nhận 337/727, lọt 24 trường hợp gộp bảy tình huống; ID 46 vẫn 0/28. |
| OOD hậu kiểm MSP, energy, Mahalanobis, kNN, ViM | Cổng gốc sau sửa 107 vẫn lọt 26/1.414 | Kiểm tra các điểm lạ phổ biến trên PIM đóng băng, chi phí CPU thấp | Không phương pháp nào tăng độ phủ và giảm lỗi đồng thời; Mahalanobis so tâm âm lọt 3 nhưng nhận 28,47% known. |
| DINOv2 phân loại thêm ID âm | Bộ phân loại bảy lớp biết quá ít về các danh tính khác | Thử học nhiều ID và chấm open-set từ model mạnh hơn | Bản `strict` nhận 48,56%, lọt 32/1.414; model biết âm train nhưng chưa từ chối tốt ID mới. |
| Đầu MLP theo mục tiêu | Đầu tuyến tính theo ID còn yếu | Thử ranh giới phi tuyến trên embedding có sẵn bằng CPU | 337→368/727 known, nhưng 24→25 unknown lọt; không thay cổng. |
| Mạng so cặp ảnh mẫu | Phân loại cố định bảy ID không khớp hoàn toàn yêu cầu “so với mẫu chuẩn mẻ” | Học cùng/khác ID trên PIM + DINOv2, dùng gallery thuốc mục tiêu | 283/727, lọt 40; kém mốc 337/24. |
| Giữ tỷ lệ ROI và so DINOv2 CLS/patch | Resize vuông rồi crop giữa có thể làm biến dạng viên hoặc mất biên | Letterbox ROI, so với 16 ảnh mẫu khác nhóm; thử điểm toàn ảnh và patch | PIM × CLS 346/727, lọt 16: cải thiện nhỏ; patch kém hơn. |
| Cắt vùng giữa/đa cửa sổ cho ID 46 | Giả thuyết nền và viền làm loãng chữ khắc ở giữa viên | So CLS cửa sổ 100%, 70%, 50% | Đa cửa sổ 352/727, lọt 20; ID 46 vẫn 0/28 → giả thuyết chưa được ủng hộ. |
| Xem chữ khắc ID 46 | Cổng tiếp tục loại 28/28 dù PIM phân loại đúng | Cần biết chi tiết phân biệt có thực sự thấy trong ROI không | Chỉ khoảng 12–14/51 ROI validation đọc được ký tự (ước lượng mắt); cần ảnh nét/đèn chếch, chưa làm OCR VAIPE. |
| NNDR và EVT | Đề xuất cổng lân cận không cần huấn luyện thêm; muốn chọn ngưỡng ít phụ thuộc model | So tỷ lệ khoảng cách láng giềng và thử ngưỡng zero/EVT | NNDR zero lọt 5 nhưng chỉ nhận 153/727; EVT nhận 411 nhưng lọt 179. |
| PatchCore cho danh tính | Ý tưởng chỉ lưu mẫu đúng, không cần ảnh thuốc lạ | Dùng bank patch từng mục tiêu | Chỉ nhận 45–58/727, vẫn lọt 6–9 known sai mục tiêu; không chọn. |

**Lưu ý nguyên nhân đã bị bác bỏ:** các kết quả “đẹp” khi tập âm train trùng ID dùng đánh giá hoặc chọn ngưỡng không chứng minh tổng quát hóa. Một lượt Mahalanobis **60,66% known / 27 lọt** và các lượt DINOv2 **93–97% known** bị loại khỏi kết luận vì giao thức âm không tách ID đúng cách. Các hàng trước và sau khi bỏ 107 cũng không cùng định nghĩa unknown.

### Tầng 4 — nhận viên lỗi và kiểm tra chuyển miền

| Bước | Vấn đề quan sát được | Vì sao dẫn đến cách làm đó | Kết quả / quyết định |
|---|---|---|---|
| Baseline ResNet-50/EfficientNetV2-S đóng băng | PharmaVision có nhãn `normal/defective` nhưng chưa có model | Trích feature ImageNet rồi học đầu logistic để có mốc nhanh trên CPU | ResNet-50 test bắt 96/100 lỗi, báo nhầm 56/100 viên tốt; chưa dùng được. |
| Fine-tune block cuối EfficientNetV2-S | Baseline báo nhầm nhiều viên tốt, nhất là ảnh xanh/trắng | Cập nhật block 6–7 và classifier thay vì chỉ học đầu logistic | Validation bắt 30/30 lỗi, báo nhầm giảm 19→8/30 so với EffNet đóng băng. |
| Đánh giá pillQC | PharmaVision validation chỉ 60 ảnh, cùng miền train | Giữ nguyên checkpoint/ngưỡng để kiểm tra ảnh sản phẩm khác | Chỉ bắt 26/43 viên sứt, bỏ sót 17; model chưa đủ tin cậy ngoài miền. |
| BN-TTA từ 19 ảnh pilot | Giả thuyết thống kê BatchNorm có thể thích nghi với ảnh khác miền | Ước lượng lại thống kê, không đổi trọng số/ngưỡng | Thay hẳn/pha 50:50 chỉ bắt 18/43 hoặc 23/43; không cải thiện pillQC. |
| BN-TTA từ pillQC | Kiểm tra liệu thích nghi đúng miền có giúp không | Dùng ảnh pillQC không nhãn để cập nhật thống kê | Bắt 39/43 nhưng báo nhầm 34/149 viên tốt; không chọn. |
| PatchCore bank PharmaVision | Model phân loại lỗi tổng quát kém; thử phát hiện khác mẫu viên tốt | Lưu patch 190 viên tốt PharmaVision | Bắt 39/43 nhưng báo nhầm 57/149; khác miền vẫn là trở ngại. |
| PatchCore bank pillQC | Giả thuyết bank cùng sản phẩm và kiểu chụp ổn định hơn | Dùng 50 viên tốt pillQC, đánh giá phần giữ riêng | Bắt 35/43, báo nhầm 5/74; AUROC khoảng 0,972, nhưng đã thấy dữ liệu cùng miền nên không so ngang với model gốc. |
| Ổn định ngưỡng PatchCore | Ngưỡng từ max của 25 viên tốt làm recall dao động 16–38/43 | Thử top-10, EVT và vết sứt nhân tạo trên sáu cách chia | Vết sứt nhân tạo + top-10 trung bình 38,2/43, dao động 37–39; báo nhầm 3,7/74, vẫn dưới mục tiêu recall 95%. EVT không giúp. |
| AnomalyCLIP, WinCLIP, `anomalib` | File đề xuất nêu các hướng này | Cần mã/trọng số hoặc thư viện chưa có trên máy ở lượt CPU | Chưa chạy, **không có kết quả để so**. |

### Ảnh pilot, điều khiển và điều kiện vận hành

| Bước | Vấn đề quan sát được | Vì sao dẫn đến cách làm đó | Kết quả / quyết định |
|---|---|---|---|
| Thử detector trên 19 ảnh điện thoại | Chỉ số VAIPE không nói model phản ứng ra sao với ảnh tự chụp | Chạy checkpoint YOLOv7 ở ngưỡng demo | 17 ảnh một hộp, 2 ảnh hai hộp là mảnh của cùng viên vỡ; chưa có nhãn box để tính AP. |
| So DINOv2 với màu/kích thước trên pilot | Các viên gần giống khác nhau ở hình và màu | So leave-one-out trên ROI detector | DINOv2 17/19, màu+kích thước 16/19, lỗi ở các cặp khác nhau; chưa ghép/chốt ngưỡng vì 19 ảnh dễ khớp riêng. |
| Dừng khi nhiều hộp hoặc danh tính không chắc | Một viên vỡ có thể thành hai hộp; cổng ID và cổng lỗi chưa đạt | Replay chuỗi detector → ROI → nhận diện → quyết định với cổng danh tính đóng | Bốn ca mẫu: `WRONG_DRUG`, `MULTIPLE_PILLS`, `EMPTY_FRAME`; 0 lệnh thả, 0 tăng bộ đếm. |
| Chuẩn bị ảnh camera và split theo viên vật lý/phiên | 19 ảnh có thể chụp lặp cùng viên; nhiều ảnh `o`/`x` khác nền, chưa có ảnh buồng chụp | Ghi viên vật lý, phiên chụp, mẫu chuẩn/ID lạ và dùng tập đánh giá mới | Chưa đủ dữ liệu để train/chốt ngưỡng cho máy thật; đây là việc tiếp theo, **chưa phải một cải thiện đã chứng minh**. |

## Kết luận chung

1. **Đã có nền detector và bộ phân loại 7 ID trên VAIPE**, nhưng hai kết quả này không tự chứng minh được từ chối thuốc lạ.
2. **Cổng danh tính open-set chưa đạt:** sau khi sửa nhãn 107, mốc không theo mục tiêu nhận 404/727 viên đúng nhưng lọt 26/1.414 ID lạ; các cải tiến nhỏ trên validation chưa đủ tin cậy để bật `ACCEPTED`.
3. **Cổng lỗi chưa đạt trên miền mới:** EfficientNetV2-S chỉ bắt 26/43 viên sứt pillQC; các hướng PatchCore/BN-TTA còn đánh đổi hoặc thiếu ảnh camera máy để xác nhận.
4. **Replay đã kiểm tra logic dừng**, chưa kiểm chứng hệ thống cấp phát thật. Bước quyết định tiếp theo là ảnh từ camera và buồng chụp của máy, với viên vật lý/phiên/ID lạ tách riêng cho đánh giá.
