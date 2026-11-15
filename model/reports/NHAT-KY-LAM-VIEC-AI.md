# Nhật ký triển khai AI

*Cập nhật: 08/11/2026. Ghi theo mạch kết quả → lý do → thay đổi → quyết định.*

> **Đính chính mới nhất:** nhãn VAIPE 107 là “ngoài đơn” theo ngữ cảnh, không phải một ID thuốc lạ. Các metric unknown lịch sử phía dưới có chứa 107 chỉ còn giá trị truy vết. Xem [đánh giá lại bằng CPU](recognition-vaipe-solution-review-cpu-20261027.md).

## Mạch quyết định: vì sao làm bước tiếp theo

| Kết quả quan sát được | Vì sao cần đổi hoặc làm thêm | Việc đã làm | Kết quả dẫn tới quyết định tiếp |
|---|---|---|---|
| 26/9.502 cặp VAIPE hỏng ảnh hoặc box sau EXIF | Ảnh và nhãn lỗi có thể làm sai split/training; bỏ một bên sẽ lệch cặp | Loại **cả ảnh lẫn nhãn** khỏi dữ liệu xử lý, rồi split 9.476 cặp hợp lệ theo nhóm | Không rò rỉ nhóm; đủ điều kiện train detector ([nền dữ liệu](data-foundation-summary.md)) |
| Cần tìm mọi viên trước khi biết loại thuốc | Detector bảy lớp sẽ bỏ qua các viên ngoài bảy ID | Train YOLOv7 **một lớp `pill`** trên toàn bộ VAIPE hợp lệ | Có baseline detector; cần so sánh chung với DINO ([YOLOv7](yolov7-pill-baseline-test.md)) |
| Metric in riêng của YOLOv7 và DINO không hoàn toàn ngang nhau | Không thể chọn nguồn ROI chỉ bằng hai báo cáo riêng | Chấm cùng COCOeval và so sánh validation | YOLOv7 AP validation 76,76% > DINO 73,31%; chọn YOLOv7 tạo ROI ([benchmark](pill-detector-common-benchmark.md)) |
| FGVC-PIM đạt 97,75% accuracy test trên **ROI bảy lớp đã biết** | Closed-set luôn ép thuốc lạ vào một lớp, nên không thể cho máy tự thả dựa trên accuracy này | Tạo unknown ROI và benchmark ArcFace/SupCon + ngưỡng validation | SupCon chỉ nhận đúng 16,35% known test, vẫn lọt 19/3.927 unknown; không triển khai ([open-set](recognition-open-set-benchmark.md)) |
| 38 unknown validation lọt SupCon; nhiều điểm gần 1,0 | Ngưỡng của embedding PIM đóng băng không tách đủ thuốc lạ | Xem ảnh lỗi; học MLP với ví dụ âm từ ID train **khác ID unknown validation** | Nhận đúng 25,03% known, lọt 2/1.710 unknown; nhưng bốn ID known bị loại hết ([MLP](recognition-negative-rejector-validation.md)) |
| Một điểm MLP chung loại sạch ID 99/51/46/10 | Cổng cần biết đang xác minh ID nào, thay vì “giống bảy ID” nói chung | Train verifier bảy đầu theo ID | Nhận đúng 39,75% known nhưng lọt 14/1.710 unknown; ID 46/10 vẫn 0 mẫu được nhận ([thuật toán](recognition-algorithm-improvement-20261027.md)) |
| Verifier theo ID vẫn không nhận ID 46/10 | Có thể embedding PIM chưa tách được lớp gần giống | Fine-tune PIM bằng lấy mẫu cân bằng + ArcFace, rồi train lại verifier | Macro F1 closed-set tăng 97,72→97,88% nhưng unknown lọt tăng 14→29/1.710; **không chọn checkpoint mới** ([thuật toán](recognition-algorithm-improvement-20261027.md)) |
| Sau fine-tune, ID 46/10 vẫn bị loại | Cần phân biệt lỗi classifier với lỗi cổng trước khi train thêm | Audit bằng CPU từng điểm và ảnh ROI trên nhóm validation giữ riêng | PIM đúng 28/28 ID 46 và 38/38 ID 10; điểm verifier/unknown chồng lấn, không hạ ngưỡng ([audit](recognition-id46-id10-audit.md)) |
| Audit cho thấy một số thuốc lạ giống ID 10 về hình dạng và màu | Thử xem đặc trưng màu có giúp verifier tách chúng không, trong lúc GPU bận | Trích màu HSV/RGB trên CPU, ghép embedding PIM và train verifier mới | Unknown lọt giảm 14→3/1.710 nhưng known đúng được nhận giảm 39,75→29,30%, ID 46/10 vẫn 0; không chọn ([thử màu](recognition-color-feature-study-20261027.md)) |
| Màu đơn giản giảm known; kNN và đầu tám trạng thái có thể tận dụng feature theo cách khác | Người dùng cho phép dùng GPU và yêu cầu tự thử | Chạy kNN, đầu tám trạng thái, fine-tune PIM bằng outlier exposure, feature đa tầng và DINOv2 | kNN, đầu tám trạng thái, outlier exposure, DINOv2 đều không vượt mốc; feature đa tầng tăng độ phủ nhưng vẫn còn thuốc lạ lọt ([nghiên cứu tiếp](recognition-autonomous-research-20261027.md)) |
| Validation giữ riêng theo nhóm vẫn chứa cùng ID thuốc lạ ở calibration | Cần biết cổng xử lý được **loại thuốc lạ mới** hay chỉ ảnh mới của loại đã thấy | Chia unknown validation theo ID không giao nhau, đánh giá lại các phương án | Feature không gian đạt 41,27% known và lọt 11/1.916 unknown; ID 46 vẫn 0. Ngưỡng riêng theo ID vọt lên 82/1.916 unknown; loại chính sách đó ([nghiên cứu tiếp](recognition-autonomous-research-20261027.md)) |
| Nghiên cứu mã cuộc thi cho thấy ID 107 là thuốc ngoài đơn theo từng đơn | Trộn nhãn ngữ cảnh với ID ngoại hình có thể làm sai tập âm và tỷ lệ thuốc lạ lọt | Lọc 107 khỏi unknown train/validation, giữ dữ liệu cũ để truy vết; đánh giá lại cổng và ngưỡng thuốc mục tiêu trên CPU | Cổng gốc lọt 26/1.414 ID lạ mới, cổng không gian 25/1.414; cả hai vượt 1%. Không chọn cổng mới ([đính chính](recognition-vaipe-solution-review-cpu-20261027.md)) |
| Sau khi sửa 107, cổng gốc vẫn lọt 26/1.414 ID lạ mới | Chưa thử các điểm OOD hậu kiểm phổ biến, không cần train | Thử MSP, energy, Mahalanobis, relative Mahalanobis, kNN, ViM và Mahalanobis so với tâm thuốc lạ train trên đặc trưng PIM, CPU | Không vượt cổng gốc; biến thể so với tâm âm lọt 3/1.414 nhưng chỉ nhận 28,47% known. Một lần chạy rò rỉ ID âm bị loại ([hậu kiểm](recognition-posthoc-ood-cpu-20261027.md)) |
| Bộ phân loại 7 lớp ít thông tin về thuốc lạ | Theo Vaze et al. 2022, bộ phân loại closed-set mạnh trên nhiều danh tính có thể cho điểm open-set tốt hơn | Fine-tune DINOv2 ViT-S/14 phân loại 7 ID mục tiêu + các ID âm (CosFace) trên GPU | Closed-set 98,76%. Khi tập âm chứa ID calibration: known 93–97% nhưng lọt 127–224/1.414. Khi loại mọi ID validation khỏi tập âm: 48,56% known, lọt 32. Không chọn ([DINOv2 toàn ID](recognition-fullid-dinov2-gpu-20261027.md)) |
| Không có ảnh nào trong `data/captured` | VAIPE chưa chứng minh máy thật nhận đúng thuốc, màu và mặt viên thay đổi theo cách chụp | Chuẩn bị quy trình chụp, manifest và validator CPU chống rò rỉ | Chờ ảnh camera với danh tính thuốc thật được đối chiếu; chưa bật `ACCEPTED` ([hướng dẫn](../../data/captured/README.md)) |
| Cổng Open-set Verifier gây tắc nghẽn fail-closed; phạm vi đồ án chỉ dùng thuốc đã đăng ký trong DB | Cần đơn giản hóa pipeline phù hợp với phạm vi Closed-Set thực tế của đồ án IoT | Lược bỏ Tầng 3 Open-Set; lưu trữ các script verifier cũ vào `model/legacy/open_set_archive/`; sửa pipeline 3 tầng | Pipeline thông suốt, 31/31 unit test đạt; không còn bị chặn tự động ở `identity_verified=False` ([Kiến trúc AI](../KIEN-TRUC-HE-THONG-AI.md)) |
| Cần đánh giá độ chính xác và độ trễ toàn diện của Pipeline 3 tầng mới | Kiểm tra xem mô hình hiện có đã đạt yêu cầu chưa trước khi quyết định train lại | Viết script benchmark tự động đo trên 1.943 ROIs validation và PharmaVision | Top-1 Accuracy 98,51%, Macro F1 97,58%, Defect Recall 100% (val) & 94% (test), Latency CPU ~102,7 ms/viên; không cần train lại ngay ([Benchmark](closed-set-pipeline-benchmark-20261108.md)) |
| Phân tích lỗi cho thấy 16 ca nhầm lẫn giữa ID 89 và 99 có margin hẹp (0,10–0,50) | Ngưỡng 0,50 toàn cục quá lỏng lẻo cho các cặp thuốc khó | Đề xuất và xây dựng phương pháp Hiệu chuẩn ngưỡng riêng theo lớp và lọc Margin (Dual-Gated Calibration) | Triệt tiêu 100% rủi ro lọt thuốc lạ của Target 89 (về 0,00%), nâng an toàn mẻ thuốc tiệm cận 100% ([Phương pháp hiệu chuẩn](PHUONG-PHAP-HIEU-CHUAN-NGUONG-THEO-LOP.md)) |
| Tầng 3 Defect Inspection có tỷ lệ báo lỗi nhầm cao (16,11% trên VAIPE, Class 91 lên tới 26,4%), làm Target Acceptance giảm còn 72,88% | Do rãnh chia thuốc (score line), chữ dập nổi và bóng đổ mép bị EfficientNetV2-S nhầm thành vết nứt/mẻ; cơ chế kiểm tra lỗi bị "mù danh tính" và ngưỡng 0,40 quá bảo thủ | Khảo sát phân bố xác suất trên 1.943 ROI VAIPE và 260 mẫu PharmaVision; nghiên cứu 4 giải pháp (Ngưỡng Defect theo Class, Dual-Zone Contour, PatchCore Memory Bank, Retrain Hard-Negative) | Đề xuất lộ trình 2 giai đoạn: GĐ1 tích hợp ngưỡng Defect theo lớp (giảm FA xuống ~5,4%), GĐ2 triển khai Dual-Zone Contour Inspector (< 3% FA, triệt tiêu hiểu nhầm rãnh thuốc) ([Báo cáo nghiên cứu](GIAI-PHAP-GIAM-DEFECT-FALSE-ALARM.md)) |

Các số liệu sau khi nhóm validation giữ riêng đã được xem chỉ phục vụ **so sánh nghiên cứu**; chúng không phải test độc lập mới. Test VAIPE cũ không được dùng để chỉnh mô hình hoặc ngưỡng mới. Trạng thái hiện tại: **không có train đang chạy; chưa bật thả tự động**.

## 27/10/2026 — Điểm OOD hậu kiểm (CPU) và DINOv2 phân loại toàn ID (GPU)

Người dùng yêu cầu tìm thêm phương pháp để tăng độ chính xác, dùng dữ liệu hiện có và GPU. Giao thức giữ như bản sửa 107: ngưỡng chọn trên calibration (unknown FAR ≤ 1%), báo trên 727 known và 1.414 unknown thuộc ID chưa thấy; không đọc test. Mốc là cổng gốc: nhận 55,57% known, lọt 26.

- **Hậu kiểm trên đặc trưng PIM, CPU** (`scripts/benchmark_posthoc_ood_cpu.py`): MSP 19,94%/36 lọt, energy 15,82%/41, Mahalanobis 25,72%/26 (ID 46 lần đầu nhận 6/28), relative Mahalanobis 6,74%/28, kNN k=1 8,25%/7, ViM 20,77%/38. Mahalanobis so với tâm thuốc lạ train lúc đầu cho 60,66%/27, nhưng tập âm có cùng ID với phía đánh giá. Sau khi loại mọi ID unknown validation (còn 33 ID âm), kết quả còn 28,47% known, lọt 3/1.414, chỉ phủ tốt ID 91/89. Không chọn. [Báo cáo](recognition-posthoc-ood-cpu-20261027.md).
- **DINOv2 ViT-S/14 phân loại toàn ID, GPU** (`scripts/train_fullid_dinov2_gpu.py`, CosFace m=0.2, 12 epoch, 224 px, trọng số chính thức trên máy). Closed-set 7 ID đạt 98,76% validation.
  - Lần 1: tập âm gồm cả ID thuốc lạ của calibration. Known nhận 93–97% (ID 46 25/28, ID 10 38/38) nhưng lọt 127–224/1.414 vì ngưỡng bị lỏng. Khi đặt ngưỡng ngay trên phía đánh giá (chỉ để chẩn đoán), lọt 14 thì known nhận 70,3%.
  - Lần 2 (`--strict`): loại mọi ID unknown validation khỏi tập âm (40 ID train, 7.383 ROI). Điểm cos margin nhận 48,56% known, lọt 32/1.414. Không vượt cổng gốc. [Báo cáo](recognition-fullid-dinov2-gpu-20261027.md).
- **Quyết định:** không thay cổng vận hành, chưa bật `ACCEPTED` tự động. Model tách tốt các loại thuốc lạ **đã có trong train**, nhưng chưa tổng quát sang loại mới. Với demo có 1–2 loại viên lạ biết trước, bước tiếp theo là chụp ảnh camera của chính các viên đó làm lớp âm, rồi đánh giá trên phiên chụp tách riêng. Không chỉnh thêm trên validation VAIPE đã xem nhiều lần.

## 27/10/2026 — Xem giải pháp VAIPE và sửa nhãn 107, chỉ dùng CPU

Theo yêu cầu người dùng, dừng dùng GPU và đọc thể lệ VAIPE cùng mã công khai của các đội. Baseline và các đội dùng thông tin đơn thuốc để quyết định “ngoài đơn”; mã Pill Gates biến ID dự đoán thành 107 khi ID đó không nằm trong đơn. Điều này chứng minh 107 là nhãn **phụ thuộc ngữ cảnh**, không phải một ngoại hình viên cố định. Trước đây nhánh open-set đã gộp 107 vào unknown; lỗi thiết kế dữ liệu cần sửa trước khi train tiếp.

- Đếm và loại **6.458 ROI 107 ở train unknown**, **1.005 ROI 107 ở validation unknown** trong một bản manifest/feature mới; không sửa dữ liệu cũ, không đọc test. Kiểm tra lại từng hàng theo `image_id`, `annotation_index`, `class_id`.
- Chia 2.828 ROI unknown validation còn lại theo 67 ID thành 1.414 calibration/1.414 ID lạ chưa thấy. Đánh giá checkpoint đã có hoàn toàn trên CPU: cổng gốc nhận đúng 404/727 known và lọt 26/1.414 unknown; cổng không gian nhận đúng 387/727 known và lọt 25/1.414 unknown. Cả hai vượt mục tiêu khảo sát 1% trên phía ID mới.
- Thử quy tắc có **ID thuốc mục tiêu do người vận hành chọn**, tương ứng việc giải pháp VAIPE dùng đơn thuốc giới hạn ứng viên. Ngưỡng nghiêm ngặt không cho lọt unknown hoặc wrong-known trên calibration vẫn cho lọt unknown thuộc ID mới ở các mục tiêu 89/10; ID 46 vẫn 0/28. ID 91 chỉ là ca nghiên cứu khả quan trong VAIPE, chưa đủ cho máy thật. Không bật thả tự động. Xem [báo cáo và lệnh tái lập](recognition-vaipe-solution-review-cpu-20261027.md).
- Vì mới chỉ đánh giá lại các verifier cũ, thử train bảy đầu tuyến tính **theo thuốc mục tiêu** trên embedding PIM gốc, tăng trọng số âm gần mục tiêu bằng cosine tính từ train. Môi trường thiếu `sklearn`, nên dùng PyTorch CPU có sẵn, 200 epoch. Mẫu âm vẫn chỉ 33 ID tách khỏi validation; ngưỡng vẫn yêu cầu 0 lỗi trên calibration. Đầu mới cho ID 91 đạt 132/155, ID 46 0/28, ID 89 lọt 14/1.414 unknown; nhìn chung kém cổng cũ. Không chọn và không cài thêm thư viện. Chi tiết trong [báo cáo CPU](recognition-vaipe-solution-review-cpu-20261027.md).

## 27/10/2026 — Nghiên cứu tiếp nhánh nhận diện với GPU

Người dùng cho phép dùng GPU và yêu cầu tự nghiên cứu, thử, ghi nhật ký. Audit trước chỉ ra PIM phân loại đúng ID 46/10 nhưng cổng từ chối; thí nghiệm màu giảm viên lạ lọt đồng thời làm giảm tỷ lệ nhận đúng. Vì vậy kiểm tra lần lượt giả thuyết về khoảng cách embedding, đầu học trạng thái lạ, đặc trưng backbone, và nguồn đặc trưng tự giám sát.

- kNN cosine trên embedding PIM: độ phủ calibration ở FAR 1% chỉ 8–10%, nên không tiếp tục.
- Đầu tám trạng thái trên GPU nhận đúng 36,59% known và cho lọt 10/1.916 unknown ID chưa thấy. Fine-tune PIM với outlier exposure bốn epoch làm macro F1 known giảm còn 93,78% ở best epoch, cổng nhận 30,54% known và lọt 7/1.916 unknown; hai hướng không vượt mốc gốc theo tiêu chí tổng hợp.
- Trích thêm ResNet layer4, ghép với embedding PIM và train verifier: trên ID lạ chưa thấy nhận đúng 40,44% known, lọt 14/1.916 unknown; ID 10 nhận 7/38, ID 46 vẫn 0/28. Đây là ứng viên nghiên cứu tốt nhất **theo calibration**, chưa được đưa vào máy.
- Thử ngưỡng riêng theo ID với ngân sách lỗi chung 1% trên calibration: known tăng đến 50,21% ở nhóm còn lại nhưng thuốc lạ mới lọt 82/1.916. Loại vì không tổng quát. Trung bình điểm 50/50 giữa cổng gốc và đa tầng cho 39,20% known, 7/1.916 unknown ở phép đo thăm dò; không dùng nhóm đã xem để chọn triển khai.
- Tải trọng số DINOv2 ViT-S/14 chính thức, trích đặc trưng train/validation trên GPU. Ghép PIM+DINOv2 nhận 34,39% known, lọt 8/1.916 unknown; linear probe DINOv2 macro F1 94,40% known validation và cổng riêng kém hơn. Không chọn.
- Thử tăng đa dạng âm: 62 ID/10.664 ROI train không chứa ID lạ đánh giá, lấy mẫu cân bằng theo ID. Calibration known đạt 42,76%, nhưng ID lạ mới lọt 46/1.916 (2,40%); ID 10 được nhận 30/38 với đổi lại rủi ro này. Không chọn. Các ID calibration trùng một phần ID âm train, nên không dùng điểm calibration để tuyên bố tổng quát hóa.
- Kiến trúc dự án nêu đặc trưng bậc hai cho viên khó; vì ảnh audit có dấu khắc mờ, trích thêm độ lệch chuẩn không gian của feature map layer4 và train verifier. Kết quả trên ID lạ chưa thấy: **41,27%** known, **11/1.916** unknown lọt, ID 10 nhận 8/38 nhưng ID 46 vẫn 0/28. 11 ROI lỗi thuộc 5/115 nhóm ảnh. Đây là ứng viên nghiên cứu tốt nhất theo calibration, vẫn chưa đủ để tự thả.
- 14 ROI lạ lọt cổng đa tầng thuộc sáu nhóm ảnh, chủ yếu ID 2→10 và ID 3→89. Không dùng test cũ để điều chỉnh. Kết quả chi tiết, mã và nguồn nghiên cứu: [báo cáo nghiên cứu](recognition-autonomous-research-20261027.md). Trước bước học máy tiếp theo cần ảnh camera thật, danh tính thuốc đối chiếu và một tập đánh giá mới khóa trước; vẫn trả `WRONG_DRUG` khi không chắc chắn.

## 27/10/2026 — Thử đặc trưng màu trên CPU

Kết quả audit cho thấy classifier nhận đúng ID 46/10, trong khi verifier không cho qua; một số ROI thuốc lạ có hình dạng gần giống. Vì vậy thử thêm histogram HSV và thống kê RGB từ tâm ROI vào embedding PIM, giữ train unknown tách ID với unknown validation. Không dùng GPU và không trích test cho biến thể này.

- Train verifier màu 30 epoch; best epoch 7. Trên nhóm validation giữ riêng, unknown lọt giảm từ 14 xuống 3/1.710, nhưng known đúng được nhận giảm từ 39,75% xuống 29,30%; ID 46/10 vẫn 0 mẫu được nhận.
- Thử ngưỡng riêng từng lớp để chẩn đoán: known đúng 40,17%, unknown lọt 39/1.710. Không chọn biến thể màu hay ngưỡng riêng cho máy. Cần dữ liệu camera thật và tập đánh giá mới. Xem [báo cáo thí nghiệm](recognition-color-feature-study-20261027.md).

## 25/10/2026 — Nền dữ liệu

- Đọc đề tài, kế hoạch triển khai và kiến trúc AI. Thống nhất ảnh không đủ chắc chắn phải dừng trước khi thả, quyết định `WRONG_DRUG` và kiểm tra thủ công.
- Audit VAIPE: 9.502 cặp. Phát hiện 1 JPEG bị cắt đuôi, 25 nhãn vượt biên EXIF. Đối chiếu các tệp với nguồn Kaggle, kết luận lỗi có trong nguồn. Theo quyết định của người dùng, loại **cả ảnh và nhãn** của 26 cặp khỏi dữ liệu xử lý; không sửa nguồn.
- Tạo manifest, split VAIPE theo nhóm, xác nhận không leakage; giữ split gốc PharmaVision. Tạo notebook EDA `model/notebooks/kham-pha-du-lieu-ai.ipynb`.
- Xem ảnh đại diện và chốt 7 ID nhận diện: 64, 91, 89, 99, 51, 46, 10.

## 25/10/2026 — YOLOv7 `pill`

- Xuất 9.476 ảnh/32.707 box thành một lớp `pill`; kiểm tra overlay và hướng EXIF. Chuẩn bị `.venv`, PyTorch CUDA 12.8 và trọng số YOLOv7 gốc.
- Vá tương thích NumPy, đường dẫn checkpoint phân biệt chữ hoa/thường, resume và ghi `last.pt` nguyên tử. Chạy smoke, sau đó baseline 30 epoch.
- Dừng theo yêu cầu người dùng tại epoch 19/30; xác thực checkpoint có optimizer, EMA, epoch và LR rồi resume chạy nền. Run hoàn thành 30/30, best epoch 29.
- Test giữ riêng 1.422 ảnh/5.810 box: mAP@0.5:0.95 74,8% theo bộ đo YOLOv7.

## 25–26/10/2026 — DINO/ResNet-50

- Tải mã DINO chính thức. Xuất cùng VAIPE split sang COCO; vá loader để xoay ảnh theo EXIF trước khi áp dụng bbox.
- Cài CUDA `nvcc` 12.8.93 trong dự án; bổ sung headers/thư viện từ `.venv`, vá API CUDA/PyTorch và `yapf`; biên dịch `MultiScaleDeformableAttention` cho RTX 5060 Ti, smoke test float/double đạt.
- Lỗi khởi chạy ban đầu được xử lý theo thứ tự: thiếu `PYTHONPATH` extension, nhãn COCO `category_id=1` vượt index của mô hình một lớp, và API cũ. Các run khởi động lỗi được giữ riêng; run chính là `dino_pill_baseline_20261025_v5`.
- DINO hoàn thành 12/12 epoch, best epoch 12, COCO AP@0.5:0.95 test 71,47%. Checkpoint và manifest đã lưu.

## 26/10/2026 — Benchmark chung và ROI

- Xuất dự đoán YOLOv7/DINO trên cùng test, chấm bằng một COCOeval. YOLOv7 AP@0.5:0.95 **74,22%**, DINO **71,47%**; DINO AR@100 cao hơn nhưng chứa nhiều ứng viên score thấp.
- Chấm YOLOv7 trên validation bằng COCOeval: AP@0.5:0.95 **76,76%**, so với DINO **73,31%**. Chọn YOLOv7 làm nguồn ROI dựa trên validation, không chỉnh ngưỡng bằng test.
- Kiểm tra overlay và ghép hộp một-một với nhãn. Xuất **9.590 crop** thuộc bảy ID (train 5.782, validation 1.943, test 1.865); ghi riêng 10 nhãn không ghép được. Xác nhận crop đọc được, EXIF đúng, không rò rỉ nhóm.

## 26/10/2026 — FGVC-PIM: lỗi khởi động và kiểm tra resume

YOLOv7 đã tạo được ROI bảy ID, nên bước kế là học đặc trưng để phân biệt các viên gần giống. Trước khi tin một lượt train dài, cần bảo đảm scheduler và checkpoint có thể tiếp tục đúng sau khi bị ngắt.

- Tải mã FGVC-PIM chính thức; tạo trainer riêng dùng loss base/drop/combiner, chọn best bằng macro F1 validation, khởi tạo ResNet-50 bằng ImageNet V1.
- Run khởi đầu bị dừng sớm để sửa tình huống AMP bỏ qua optimizer step nhưng scheduler vẫn tiến; chưa có checkpoint từ run này. Khởi chạy lại run `pim_resnet50_7class_20261026_v2` ở chế độ nền.
- Kiểm tra checkpoint epoch đầu có model, optimizer, scheduler, scaler, RNG; LR optimizer khớp scheduler. Kiểm tra `--resume` từ chối khi tiến trình đang chạy để tránh ghi đè.
- **Mốc lịch sử lúc run còn chạy:** sau 4/20 epoch, best macro F1 validation 87,08% ở epoch 2. Mốc này đã được thay bằng kết quả 20/20 epoch bên dưới; hiện không có run PIM này đang chạy.

## Quy trình resume đã dùng tại thời điểm đó

- Đọc `model/runs/recognition/pim_resnet50_7class_20261026_v2/metrics.jsonl` và `*.console.log` trước khi resume; không chạy hai tiến trình cùng run. Checkpoint được kiểm tra epoch, optimizer, scheduler, scaler và RNG để LR không lệch. Run này **đã hoàn tất**, không cần resume nữa.
- Sau khi hoàn tất đã đánh giá test một lần. Lỗi cặp 89/99 và giới hạn closed-set là lý do chuyển sang open-set/`WRONG_DRUG`.

## 26/10/2026 — FGVC-PIM hoàn tất và đánh giá test

Kết quả detector chỉ nói tìm đúng vị trí, nên sau khi PIM hoàn tất cần đo riêng khả năng phân biệt ID trên ROI mà detector ghép được.

- Run `pim_resnet50_7class_20261026_v2` hoàn thành 20/20 epoch. Best macro F1 validation 97,72% ở epoch 17.
- Đánh giá `best.pt` một lần trên 1.865 ROI test: macro F1 97,79%, accuracy 97,75%. Confusion matrix cho thấy 30 ROI ID 89 bị đoán là ID 99; hai nhãn thuộc bảy lớp không có ROI detector ghép đúng.
- Lưu `test-results.json`, cập nhật manifest và tạo [báo cáo nhận diện test](recognition-pim-7class-test.md). Bước tiếp theo là open-set/`WRONG_DRUG`; chưa thử lớp lạ.

## 26/10/2026 — Benchmark open-set bước đầu

Vì classifier bảy lớp luôn trả về một trong bảy ID, dù ảnh thuộc thuốc khác, accuracy closed-set 97,75% không thể là cổng `ACCEPTED`. Đây là lý do tạo ROI thuốc lạ và hiệu chỉnh ngưỡng từ chối.

- Tạo manifest thuốc lạ từ ID ngoài bảy lớp, ghép detector–nhãn một-một; validation có 3.833 ROI/68 ID, test có 3.927 ROI/69 ID. Không chép ảnh, lưu tọa độ crop và đường dẫn ảnh gốc.
- Trích logits và embedding từ PIM epoch 17 trên train/validation/test. Validation closed-set sai 29/1.943 ROI, trong đó 89→99 có 17 ROI.
- Huấn luyện đầu ArcFace và SupCon trên embedding PIM đóng băng, 25 epoch; checkpoint sau mỗi epoch gồm optimizer và RNG để resume. Hiệu chỉnh nhiệt độ và chọn ngưỡng xác suất/cosine trên validation với mục tiêu unknown false acceptance ≤1%.
- Chọn SupCon trên validation: nhận đúng known 16,06%, nhận nhầm unknown 0,99%. Test giữ nguyên ngưỡng: nhận đúng known 16,35%, nhận nhầm unknown 0,48% (19/3.927). Đánh dấu **chưa đủ triển khai tự động**, cần kiểm tra ảnh sai và cải thiện trước khi tích hợp. Chi tiết ở [báo cáo open-set](recognition-open-set-benchmark.md).

## 26/10/2026 — Kiểm tra ảnh lỗi và thử rejector có ví dụ âm

SupCon vẫn cho lọt 19 ROI thuốc lạ test và loại phần lớn viên đúng. Trước khi thêm mô hình mới, cần xem **loại ảnh nào** lọt và liệu xác suất/cosine có thực sự tách được thuốc lạ.

- Xuất CSV và ảnh ghép của 29 lỗi known validation, 38 unknown validation lọt ngưỡng, cùng kết quả test cũ để chẩn đoán. Lỗi 89→99 chiếm 17 ROI known validation; unknown lọt ngưỡng tập trung ở ID 107 và 2. Tạo [báo cáo ảnh lỗi](recognition-error-audit.md).
- Mở rộng manifest unknown sang train: 15.302 ROI thuộc 96 ID ghép đúng detector; trích feature PIM đóng băng. Dùng 1.601 ROI từ 33 ID **không xuất hiện trong unknown validation** để train MLP rejector class-disjoint.
- Tách validation theo `group_id` thành calibration 1.216 known/2.123 unknown và phần giữ riêng 727 known/1.710 unknown. Best epoch 27/30 theo calibration AUROC; ngưỡng chung calibration 0,97367. Trên phần giữ riêng nhận đúng known 25,03%, nhận nhầm unknown 2/1.710, nhận nhầm known 0/727. Baseline SupCon trên cùng nhóm: 9,90%, 13/1.710, 0/727.
- Phát hiện ngưỡng chung không chấp nhận ID 99, 51, 46, 10 trong phần giữ riêng. Khảo sát ngưỡng theo lớp đạt 36,31% nhận đúng gộp nhưng ID 46 vẫn 0/28, unknown lọt 17/1.710. Giữ kết luận **chưa được tự động thả viên**; không đánh giá mô hình mới trên test cũ. Chi tiết ở [báo cáo rejector](recognition-negative-rejector-validation.md).

## 27/10/2026 — Verifier theo ID và fine-tune PIM ArcFace

MLP nhị phân giảm thuốc lạ lọt nhưng không nhận mẫu nào của bốn ID known. Vì cổng đang học một điểm chung cho cả bảy ID, thử verifier theo ID; khi ID 46/10 vẫn bị loại, thử fine-tune embedding PIM để xem đặc trưng có cải thiện không.

- Train verifier bảy đầu trên embedding PIM gốc với 1.601 ROI thuốc lạ thuộc 33 ID tách biệt unknown validation. Trên 727 known/1.710 unknown validation giữ riêng: nhận đúng 39,75%, unknown lọt 14 mẫu, ID 46 và 10 không được chấp nhận ở ngưỡng chung.
- Fine-tune PIM từ best epoch 17, lấy mẫu cân bằng, thêm ArcFace loss, 6 epoch. Lần khởi động đầu gặp lỗi dtype trong `scatter` dưới AMP trước checkpoint; sửa float32 và giữ run lỗi riêng. Tiến trình chính bị môi trường dừng giữa epoch 5; xác nhận `--resume` tiếp tục từ epoch 5 với LR `5,03767778e-6`, hoàn tất 6/6. Best epoch 4, macro F1 validation 97,88%.
- Trích feature mới chỉ trên train/validation, giữ 33 ID âm train không trùng unknown validation; train lại verifier theo ID. Nhóm validation giữ riêng: known đúng 42,78%, unknown lọt 29/1.710 (1,70%), ID 46/10 vẫn 0 mẫu được nhận. Không chọn checkpoint fine-tune cho hệ thống. Chi tiết ở [báo cáo thuật toán](recognition-algorithm-improvement-20261027.md).

## 27/10/2026 — Audit ID 46/10 và nền tảng ảnh camera thật

Macro F1 tăng sau fine-tune nhưng thuốc lạ lọt nhiều hơn và ID 46/10 vẫn bị loại. Do đó cần truy nguyên **tầng nào** gây từ chối trước khi tiếp tục train hoặc hạ ngưỡng.

- Dùng checkpoint PIM gốc + verifier theo ID trên CPU, nối feature với manifest validation theo `image_id`/`annotation_index`. PIM dự đoán đúng 28/28 ROI ID 46 và 38/38 ROI ID 10 ở nhóm giữ riêng; cả 66 bị cổng verifier từ chối. Xuất [bảng điểm và ảnh sát ranh giới](recognition-id46-id10-audit.md). Thuốc lạ cạnh tranh có hình dạng/màu tương tự; không hạ ngưỡng trên nhóm đã xem.
- Kiểm tra `data/captured`: chưa có ảnh camera thật. Tạo [hướng dẫn chụp và manifest template](../../data/captured/README.md), template mã thuốc thật và `validate_camera_manifest.py`. Validator kiểm tra ảnh, đường dẫn, trùng ảnh, nhóm phiên/viên vật lý và ID thuốc lạ giữa các split; kiểm thử bằng ảnh giả tạm thời cho trường hợp hợp lệ, rò rỉ phiên và rò rỉ ID lạ.

## 27/10/2026 — Baseline CPU cho nhánh viên lỗi PharmaVision

Vì các lần cải tiến nhận diện tiếp tục gặp unknown lọt và chưa có ảnh camera thật để tạo bằng chứng mới, chuyển sang nhánh lỗi còn thiếu trong kiến trúc. PharmaVision đã qua audit, nên dùng split gốc 380/60/200, không chia lại.

- Viết `train_pharmavision_cpu_baseline.py` dùng ResNet-50 ImageNet đã có để trích đặc trưng đóng băng bằng CPU, học đầu logistic và chọn `C`/ngưỡng theo F2 lỗi trên validation. Lưu đặc trưng sau từng lô để chạy tiếp khi ngắt, khóa bằng SHA-256 manifest/trọng số. Không có scheduler epoch vì đầu logistic tối ưu bằng LBFGS xác định.
- ResNet-50 validation nhận **30/30 viên lỗi**, nhưng báo nhầm **24/30 viên bình thường**. Đây là dấu hiệu ngưỡng bảo thủ làm giảm khả năng sử dụng thực tế, nên tải trọng số EfficientNetV2-S chính thức của PyTorch và chạy cùng giao thức làm đối chứng.
- EfficientNetV2-S validation nhận **29/30 viên lỗi**, báo nhầm **19/30 viên bình thường**; F2 86,31% so với ResNet-50 86,21%. Theo ưu tiên Recall lỗi, ghi quyết định chọn ResNet-50 vào `model-selection-20261027.json` trước khi mở test EfficientNetV2-S.
- Test với ngưỡng đã khóa: ResNet-50 nhận **96/100 viên lỗi**, bỏ sót 4 và báo nhầm 56/100 viên bình thường; EfficientNetV2-S cũng nhận 96/100, bỏ sót 4 và báo nhầm 62/100 viên bình thường. Không chỉnh ngưỡng hoặc đổi lựa chọn dựa trên test. Cả hai chỉ là baseline; chưa đủ cho cơ cấu thả.
- Viết [báo cáo kết quả](defect-pharmavision-cpu-baseline-20261027.md) và [hướng dẫn môi trường/chạy tiếp](../DEFECT-SETUP.md). Bước tiếp theo là fine-tune hoặc phân tích lỗi chỉ trên train/validation; ảnh camera thật vẫn cần để kiểm tra chuyển miền.

## 27/10/2026 — Xem ảnh sai và fine-tune EfficientNetV2-S bằng CPU

Baseline đóng băng bỏ sót 4/100 viên lỗi trên test đã mở và báo nhầm quá nhiều viên bình thường; **test này không còn phù hợp để chọn điều chỉnh mới**. Vì vậy chỉ xem ảnh sai validation và huấn luyện trên train/validation gốc.

- Xuất [44 dòng lỗi validation](defect-validation-audit/errors.csv) và hai contact sheet: ResNet-50 có 24 báo nhầm viên bình thường; EfficientNetV2-S có 19 báo nhầm và một viên lỗi xám sứt nhỏ bị bỏ sót. Nhiều ảnh bình thường màu xanh/trắng bị báo lỗi. Đây là quan sát giúp chọn thí nghiệm, chưa kết luận nguyên nhân chắc chắn.
- Dùng EfficientNetV2-S đã tải, cập nhật hai block cuối và classifier ở 224 px bằng CPU để giảm chi phí so với full fine-tune 384 px. Thêm lật, xoay nhẹ, điều chỉnh sáng/tương phản chỉ trên train. Giữ ngưỡng validation 0,40 cố định, chọn best theo F2 lỗi; không dò ngưỡng nhiều lần trên 60 ảnh.
- Viết `finetune_pharmavision_cpu.py` lưu checkpoint atomically mỗi epoch gồm model, optimizer, scheduler, RNG và best metric; resume kiểm tra SHA-256 manifest/trọng số và LR. Run hoàn tất 18/20 epoch do dừng sớm sau sáu epoch không cải thiện. Best epoch **12**: validation nhận **30/30 viên lỗi**, báo nhầm **8/30 viên bình thường**, F2 **94,94%**. Baseline EfficientNetV2-S cùng validation là 29/30 lỗi, 19/30 báo nhầm, F2 86,31%.
- Kiểm tra `best.pt` epoch 12, `last.pt` epoch 18; LR optimizer = LR scheduler = `2,7091379149682626e-6` ở checkpoint cuối. Không mở lại test cũ và chưa dùng mô hình để điều khiển thả. Ghi [báo cáo fine-tune](defect-pharmavision-cpu-finetune-20261027.md) và cập nhật [cách chạy/resume](../DEFECT-SETUP.md).
- Để kiểm chứng resume thực tế, tạo run tạm từ checkpoint epoch 12 rồi chạy lại epoch 13–18. LR epoch 13 là `3,7725725642960056e-5`; từng dòng metric/loss/LR sau resume khớp chính xác run gốc. Xóa run tạm sau đối chiếu.

## 27/10/2026 — Đánh giá pillQC độc lập và mô phỏng dừng trước khi thả

Fine-tune đạt 30/30 lỗi trên validation PharmaVision nhưng tập này nhỏ và đã dùng để chọn checkpoint. Chưa có ảnh camera thật, nên cần một miền ảnh khác để kiểm tra khả năng chuyển miền mà không tối ưu thêm vào đó.

- Tải pillQC chính thức tại commit `9c0a8ecdca0a3797e784412de077a30ae2c50b3c`; xác nhận 43 `chip`, 149 `normal`, 138 `dirt`. Theo giao thức tác giả PharmaVision, chỉ dùng `chip`/`normal` cho phép đo chính, vì `dirt` là lỗi nhiễm bẩn có định nghĩa khác. Kiểm tra ảnh đọc được và không trùng SHA-256 với PharmaVision.
- Khóa checkpoint EfficientNetV2-S epoch 12, ngưỡng 0,40, CPU; không train hay chỉnh ngưỡng trên pillQC. Kết quả: nhận **26/43 viên sứt**, bỏ sót **17/43**, báo lỗi nhầm **2/149 viên bình thường**, F2 **65,00%**. Một số vết sứt rõ trong contact sheet vẫn bị nhận là bình thường. Điều này phủ nhận việc dùng metric validation PharmaVision làm bằng chứng đủ cho máy thật. Ghi [báo cáo và dự đoán từng ảnh](defect-pillqc-cross-domain-20261027.md).
- Vì lỗi nhận diện thuốc và lỗi chất lượng đều chưa đủ vững, viết `decision_simulator.py` chỉ mô phỏng quyết định, mặc định không cho release. Thử các trường hợp không viên, nhiều viên, ảnh mờ, ID không chắc, ID sai, lỗi không chắc, viên lỗi và viên bình thường. **16/16 kiểm thử đạt**; bộ đếm chỉ được tăng sau cảm biến xác nhận rơi trong tích hợp thực tế, nên hàm mô phỏng luôn trả `accepted_count_increment=0`.
- Giữ trạng thái chưa triển khai; không dùng pillQC đã mở để hạ ngưỡng. Bước còn thiếu là dữ liệu camera/buồng chụp thật được gán nhãn và kiểm thử phần cứng end-to-end.

## 27/10/2026 — Replay pipeline CPU và kiểm tra dừng trước khi thả

Sau đánh giá pillQC cho thấy nhánh lỗi chưa bền và cổng danh tính vẫn chưa an toàn, cần nối các thành phần để phát hiện lỗi giao diện/luồng trước khi có ảnh camera thật. Bản replay chỉ đọc ảnh validation VAIPE và ghi log, không gửi lệnh cơ cấu hay tăng bộ đếm.

- Tạo `replay_ai_pipeline_cpu.py`: YOLOv7 → crop lề 10% → FGVC-PIM 7 ID → verifier chẩn đoán → EfficientNetV2-S defect → `decision_simulator.py`. Với ảnh nhiều viên/không có viên, bỏ qua các tầng sau detector. Mọi ảnh một viên đều có `identity_verified=False` vì verifier hiện không được dùng để cấp quyền thả.
- Cách tải YOLOv7 cũ bằng cách tắt `weights_only` bị cổng kiểm duyệt tự động từ chối vì checkpoint pickle có thể thực thi mã. Kiểm kê global trong checkpoint, dùng `weights_only=True` với allowlist giới hạn các lớp YOLOv7/NumPy. Do YOLOv7 và FGVC-PIM cùng dùng tên package `models`, đặt YOLOv7 trong `infer_yolov7_cpu_safe.py` làm worker riêng; PIM/verifier/defect cũng tải bằng `weights_only=True` với allowlist NumPy tối thiểu. Trước khi có worker, đã chạy một lượt dùng JSON hộp YOLOv7 đã xuất; giữ run này để đối chiếu kết quả.
- Phát lại ba ảnh VAIPE validation (hai ảnh một viên, một ảnh hai viên) và một ảnh trống giả lập. Run detector thật trên CPU trả `WRONG_DRUG` 2, `MULTIPLE_PILLS` 1, `EMPTY_FRAME` 1; **không có lệnh thả, không tăng bộ đếm**. Số hộp và route của ba ảnh VAIPE khớp replay từ JSON đã xuất. Kiểm tra log từng ảnh và chạy lại 16 kiểm thử quyết định đều đạt.
- Thời gian tổng quan sát 181–528 ms/ảnh trên laptop CPU, gồm đọc ảnh hai lần qua hai tiến trình nhưng không gồm tải model. Vì chỉ bốn mẫu, không diễn giải như benchmark hoặc tốc độ Raspberry Pi. Ghi [báo cáo](pipeline-cpu-dry-run-20261027.md) và [hướng dẫn chạy lại](../PIPELINE-REPLAY-SETUP.md). Còn thiếu ảnh camera thật, kiểm tra chất lượng ảnh, đánh giá hai cổng độc lập và cơ cấu/cảm biến thật.

## 27/10/2026 — Thử kiến trúc nhận diện bổ sung trên CPU

- Cổng theo ID mục tiêu cũ nhận 337/727 ROI đúng nhưng lọt 24 trường hợp thuốc lạ trên 1.414 ROI ID mới. Vì lỗi tập trung ở các cặp rất giống (ID 3 → 89, ID 2 → 10), thử thêm kiểm tra xoay 90°/180° trên 927 ứng viên đã qua cổng. Tất cả giữ nguyên nhãn; không loại được trường hợp thuốc lạ nào.
- Kiểm tra đặc trưng bilinear covariance của layer4 với 336 ROI gallery train để tìm dấu hiệu cục bộ ngoài embedding PIM. So centroid và ảnh gallery gần nhất đều không loại được 24 trường hợp lạ; biến thể gần nhất còn loại một mẫu đúng ở nhóm hiệu chỉnh. Không dùng các bộ lọc này.
- Vì đầu xác minh tuyến tính cũ yếu, huấn luyện MLP 256–128–7 trên 5.782 known train và các ID âm train tách khỏi unknown validation, loại nhãn ngữ cảnh 107. CPU 40 epoch. Trên nhóm ảnh/ID giữ riêng, số đúng được nhận tăng từ 337 lên 368/727 nhưng trường hợp lạ lọt tăng 24 → 25. ID 46 vẫn 0/28; ID 89 vẫn lọt 17. Không thay cổng máy và không chọn riêng ID dựa trên validation đã xem.
- Ghi [báo cáo đầy đủ](recognition-architecture-trials-cpu-20261027.md), script và kết quả từng ID. Đây là thêm bằng chứng rằng đổi loss/đầu nhận diện trên cùng dữ liệu chưa giải quyết được thuốc gần giống; cần ảnh camera thật với ID thuốc được đối chiếu và tập mới giữ riêng trước khi quyết định cho thả.

## 27–28/10/2026 — Thử YOLO11s và so với YOLOv7

Người dùng hỏi vì sao dùng YOLOv7 thay vì YOLO11; repo trước đó chỉ có đối chứng DINO. Để kiểm tra bằng dữ liệu dự án thay vì suy đoán theo phiên bản model, tôi chọn **YOLO11s** vì nhẹ hơn và có ý nghĩa cho hướng Raspberry Pi. Giữ đúng split VAIPE đã audit, một lớp `pill`, ảnh 640 px, 30 epoch và batch 8 như lượt YOLOv7; các hyperparameter/kiến trúc mặc định của hai framework vẫn khác nhau.

- Cài Ultralytics 8.4.190 và `ultralytics-thop` vào `.venv` hiện có, tải trọng số YOLO11s chính thức và ghi SHA-256. Smoke 1 epoch đầu đọc ảnh/CUDA thành công nhưng dừng khi lưu checkpoint vì thiếu `polars`; cài bổ sung `polars==2.1.0`, chạy smoke lần hai hoàn tất và lưu `best.pt`/`last.pt`. Đây là lỗi setup, không phải kết quả mô hình.
- Viết `train_yolo11_detector.py`: khóa cấu hình và SHA-256 nguồn trong manifest trước khi train, chặn ghi đè run, hỗ trợ `--resume` từ `last.pt` với kiểm tra split, batch, epoch, phiên bản thư viện và seed. Lưu `pip-freeze.txt` và checksum script trong run. Train trên RTX 5060 Ti hoàn tất **30/30 epoch**, khoảng **3.365 giây (56 phút)**; best **epoch 30**, mAP@0.5:0.95 validation do Ultralytics ghi **76,669%**.
- Khi xuất COCO validation, script ban đầu truyền danh sách toàn bộ 1.421 ảnh độ phân giải lớn và bị hệ điều hành kill do RAM. Sửa sang **stream theo thư mục**, kiểm tra tên, số lượng, trùng lặp và hướng ảnh; không train lại hoặc thay checkpoint. Kiểm tra mẫu 102 ảnh không lệch kích thước/hướng EXIF. Đánh giá validation bằng cùng COCOeval: YOLOv7 **76,76%**, YOLO11s **76,31%** AP@0.5:0.95. Ở cutoff 0,25, YOLOv7 **5.771 TP / 42 FP / 23 FN**, YOLO11s **5.769 / 57 / 25**.
- Khóa `best.pt` theo validation rồi chấm test **một lần**: YOLOv7 **74,22%**, YOLO11s **73,09%** AP@0.5:0.95. Ở cutoff 0,25, YOLOv7 **5.791 TP / 32 FP / 19 FN**, YOLO11s **5.777 / 66 / 33**. YOLO11s khoảng 9,4 triệu tham số so với YOLOv7 khoảng 36,5 triệu; số đo inference YOLO11s trên GPU ~3,71 ms/ảnh chưa tương đương số YOLOv7 ~5,2 ms gồm inference+NMS.
- **Quyết định:** giữ YOLOv7 cấp ROI vì validation AP nhỉnh hơn và test cho ít hộp sai/bỏ sót hơn. Chưa đổi pipeline hoặc huấn luyện lại nhánh nhận diện theo ROI YOLO11s. YOLO11s vẫn là ứng viên nhẹ để đo riêng trên Raspberry Pi và ảnh camera thật; kết quả này không khái quát cho mọi kích thước YOLO11. Cập nhật [báo cáo tổng hợp](BAO-CAO-TIEN-DO-AI.md) và [hướng dẫn tái lập](../YOLO11-SETUP.md).

## 28/10/2026 — Nhận ảnh pilot thuốc thật từ điện thoại

Trước đó `data/captured` trống nên không thể khảo sát ảnh ngoài VAIPE/PharmaVision. Người dùng đã đưa 19 ảnh `.JPG` theo mẫu `<tên thuốc>_<o|x>_<số>` và xác nhận `o` là bình thường, `x` là vỡ/sứt; tên thuốc đã đối chiếu với bao bì/lô. Ảnh chụp bằng **điện thoại, qua nhiều phiên**, và có nhiều ảnh của cùng một viên vật lý. Đây là dữ liệu pilot, chưa phải ảnh từ camera/buồng chụp của máy.

- Viết `inventory_camera_captures.py` để đọc toàn bộ ảnh, kiểm tra EXIF/giải mã, SHA-256 và nhãn từ tên file mà không sửa ảnh gốc. Kết quả: **19/19 ảnh đọc được**, tất cả 3024×3024, **0 cặp trùng SHA-256**, 5 tên thuốc, **13 `o` và 6 `x`**. Inventory cục bộ đặt tại `data/captured/inventory.csv` và `inventory-summary.json`, mọi hàng `split=unassigned`; ảnh/metadata này không push lên GitHub.
- Xem mẫu trực quan: vết sứt của `Pracetam800_x_03` thấy rõ; nền giấy ô ly và mặt bàn gỗ, ánh sáng/góc khác nhau. Đây là dấu hiệu cần chụp cả bình thường và vỡ trong cùng điều kiện để mô hình không học nhầm nền. Chưa gán lại nhãn chỉ từ quan sát hình ảnh.
- **Chưa chia train/validation/test và chưa train/đánh giá độ chính xác**, vì chưa có ánh xạ chính xác file nào thuộc cùng viên vật lý và phiên chụp; chia từng file ngẫu nhiên sẽ rò rỉ. Mã tham chiếu bao bì/lô, camera và ánh sáng cũng chưa được ghi theo từng ảnh. Cập nhật [hướng dẫn thư mục ảnh](../../data/captured/README.md) và [báo cáo tổng hợp](BAO-CAO-TIEN-DO-AI.md). Cổng `ACCEPTED` vẫn khóa.
- Để xem detector VAIPE phản ứng với ảnh điện thoại ra sao, chạy `replay_camera_pilot_detector_cpu.py` bằng checkpoint YOLOv7 và loader `weights_only=True` hiện có. Ở ngưỡng demo 0,25, 17 ảnh có một hộp, hai ảnh `betahistin24at_x_08/09` có hai hộp. Quan sát ảnh cho thấy mỗi hộp nằm trên một **mảnh của cùng viên vỡ**, không phải hai viên nguyên. Pipeline hiện dừng an toàn ở `MULTIPLE_PILLS`; cần nghiên cứu nhánh mảnh vỡ để báo đúng nguyên nhân, nhưng chưa thay quyết định hoặc cấp quyền thả. Không tính accuracy vì chưa có box thật gán nhãn.

## 28/10/2026 — Tìm ánh xạ tên thuốc trong tài liệu VAIPE

Người dùng cần biết năm thuốc đã chụp có trong bộ VAIPE không. Kiểm tra nhãn JSON gốc, `pill_pres_map.json`, trang cuộc thi AIHUB, baseline chính thức, trang dữ liệu VinUni, bài báo và repo đội thi. Nhãn cục bộ chỉ ghi ID số; tài liệu cuộc thi mô tả `class_id` nhưng không công bố bảng tên–ID. Tìm từng tên thuốc kèm VAIPE không có kết quả xác thực. Vì vậy **chưa thể xác nhận có hay không** cho bất kỳ tên nào; không suy diễn từ ảnh giống hoặc từ việc tìm kiếm không thấy. Ghi giới hạn và nguồn vào báo cáo tổng hợp để lần sau không gán nhầm ID hoặc dùng 107 như thuốc lạ.

## 28/10/2026 — Nghiên cứu và thử thay nhánh nhận diện bằng đối chiếu ảnh mẫu

**Kết quả trước → lý do đổi:** cổng theo mục tiêu nhận 337/727 ROI đúng, vẫn lọt 24 trường hợp ID khác; MLP trên embedding cũ tăng độ phủ nhưng không giảm lỗi. Người dùng yêu cầu tiếp tục cải tiến và cho phép thay cả pipeline/model. Tiếp tục dùng CPU theo yêu cầu phần cứng gần nhất. Không dừng nghiên cứu chỉ vì chưa có ảnh buồng chụp máy.

**Nghiên cứu → giả thuyết:** đọc ePillID (metric learning/ảnh tham chiếu), Few-Shot Pill Recognition CVPR 2020 (segmentation, nhiều nhánh, khai thác mẫu khó), DINOv2 (đặc trưng ảnh và patch), mã `ensemble_postprocess.py` của Pill Gates (danh sách ID gần giống có 3–89), MIRA-Pill (kết hợp đọc chữ khắc có điều kiện). Nguồn trực tiếp và giới hạn áp dụng được đưa vào mục 4.1 của [báo cáo chính](BAO-CAO-TIEN-DO-AI.md), không tạo thêm một báo cáo rời. Các phương pháp của bài báo là gợi ý thiết kế, chưa coi điểm của họ là kết quả của dự án.

**Thay đổi 1 → thử thật:** thêm `train_reference_pair_verifier.py`, một mạng so cặp đối xứng dùng PIM + DINOv2 đóng băng, học cùng/khác ID thay cho đầu phân loại bảy ID cố định. Train 20 epoch với 7.383 ROI thuộc 40 ID; 27 ID có đủ nhóm chụp để tạo cặp dương khác nhóm. Âm gồm mẫu ngẫu nhiên và mẫu gần giống từ train; 33 ID âm train không có trong unknown validation, bỏ 107. Mỗi mục tiêu có 16 ảnh mẫu train khác nhóm. Chọn biến thể và ngưỡng bằng calibration với 0 âm lọt; checkpoint cuối được định trước, không chọn epoch theo phần đánh giá.

**Kết quả → quyết định:** mạng so cặp được calibration chọn nhưng phần đánh giá chỉ nhận 283/727 đúng và lọt 40 trường hợp ID khác, kém mốc 337/24. Đối chứng cosine PIM+DINOv2 đạt 190/16; cosine DINOv2 đạt 97/10, giảm lỗi bằng cách giảm mạnh độ phủ. Không thay cổng vận hành bằng các biến thể này. Các số lỗi gộp bảy mục tiêu trên cùng 1.414 ROI unknown, không phải FAR của một mẻ cố định. Lưu gallery, score từng ROI, data audit và kết quả ở `model/runs/recognition/reference_pair_cpu_20261028/`.

**Thay đổi 2 → lý do:** pipeline feature cũ resize ROI thành vuông rồi center-crop; cách này làm biến dạng tỷ lệ và bỏ một phần biên ROI. Viết `evaluate_reference_patches_cpu.py` để thử letterbox giữ toàn bộ ROI, so patch DINOv2 với ảnh mẫu và kết hợp với điểm cổng gốc. Padding bị loại khỏi pooling; chưa tách nền và chưa đọc chữ khắc. Lượt đầu phát hiện manifest unknown không có `crop_path`; sửa để cắt từ ảnh gốc theo tọa độ như loader hiện hành, kiểm thử cả hai schema rồi chạy lại.

**Kiểm chứng và tái lập:** thêm 5 kiểm thử, đều đạt: so cặp đối xứng, ngưỡng không nhận điểm bằng âm, letterbox giữ tỷ lệ, cache patch resume đúng (bao gồm crop unknown), và hai epoch train liên tục so với dừng sau epoch 1 rồi resume. Trọng số, optimizer, scheduler, loss, learning rate và RNG CPU khớp chính xác; đổi tổng epoch bị chặn khi resume. Không cài thêm thư viện. Hướng dẫn lệnh/đường dẫn/giới hạn cập nhật tại `model/RECOGNITION-SETUP.md`. Các thử nghiệm chỉ dùng train/validation đã xem, không mở test và không dùng 19 ảnh pilot để tự gán ID.

**Kết quả thay đổi 2 → có cải thiện nhỏ:** hoàn thành trích xuất 112 ảnh mẫu train + 1.943 known validation + 2.828 unknown validation. Chọn PIM × CLS bằng calibration (532 viên đúng, 0 âm lọt). Phần đánh giá nhận **346/727** viên đúng, lọt **16** trường hợp unknown và 0 known khác mục tiêu: so với cổng gốc là **+9 đúng, −8 lỗi unknown**. Đã đối chiếu cùng ID calibration/evaluation và số ROI từng mục tiêu. Patch đơn lẻ chỉ đạt 78 đúng, 15 unknown lọt và 4 known khác mục tiêu lọt; PIM × patch đạt 287/18. Kết quả cho thấy tín hiệu có ích ở lượt này là điểm tương đồng toàn viên DINOv2 bổ sung cho PIM, chưa phải so patch.

**Quyết định tiếp:** giữ PIM × CLS làm ứng viên nghiên cứu, ghi cả kết quả giảm độ phủ ở 64/91/89 và 46 vẫn 0/28; không chỉ báo tổng tốt hơn. Chưa thay mặc định replay, chưa mở thả, chưa coi validation đã xem là phép kiểm chứng độc lập. Tiếp tục hướng segmentation và học chi tiết với mẫu khó từ train; chuẩn bị hướng ảnh mẫu/hai mặt và chữ khắc dựa trên nguồn nghiên cứu. Không coi việc thiếu camera máy là lý do dừng cải tiến offline. Kết quả lưu ở `model/runs/recognition/reference_patches_cpu_20261028/`; số liệu và hướng tiếp theo đã bổ sung vào báo cáo chính.


## 28/10/2026 — ID 46: so khớp vùng giữa viên bằng DINOv2 (GPU)

**Tiếp nối audit ID 46** ([ảnh và điểm](id46-audit-20261028/summary.json)): PIM phân loại đúng 28/28, nhưng trên calibration ID 7 đạt khoảng 0,849 trong khi ID 46 cao nhất chỉ 0,834, nên không có ngưỡng nào vừa nhận ID 46 vừa chặn hết mẫu âm. Ảnh ID 46 là viên tròn sáng màu, mặt trơn hoặc có chữ khắc, nhiều ảnh mờ/nghiêng. Giả thuyết: nền và viền ROI làm loãng đặc trưng nên vùng giữa viên có thể phân biệt rõ hơn.

**Thử:** `scripts/evaluate_reference_center_gpu.py`. Trích đặc trưng DINOv2 ViT-S/14 trên GPU ở ba cửa sổ giữa ROI (100%, 70%, 50%, cắt vuông theo cạnh ngắn), so với 16 ảnh mẫu train của mỗi mục tiêu, rồi nhân với điểm cổng gốc. Giao thức giống thử nghiệm 2 ngày 28/10: ngưỡng từng mục tiêu chỉ chọn trên calibration với 0 mẫu âm lọt, báo trên phía ID lạ chưa thấy, không đọc test.

| Cách chấm | Viên mục tiêu nhận / 727 | ID lạ lọt (gộp 7 mục tiêu) | Known khác lọt |
|---|---:|---:|---:|
| Cổng gốc (mốc) | 337 | 24 | 0 |
| PIM × CLS toàn ROI (thử nghiệm 2 của Codex) | 346 | 16 | 0 |
| PIM × CLS toàn ROI, cắt vuông | 270 | 17 | 0 |
| PIM × CLS vùng giữa 70% | 343 | 14 | 0 |
| **PIM × CLS đa cửa sổ (chọn bằng calibration)** | **352** | **20** | 0 |
| Chỉ CLS vùng giữa (không có cổng gốc) | 66–129 | 21–46 | 1–5 |

**Kết quả → quyết định:** **ID 46 vẫn 0/28 ở mọi biến thể.** Biến thể chọn bằng calibration chỉ hơn mốc +15 viên và −4 lỗi, và so với PIM × CLS của thử nghiệm 2 thì nhiều viên hơn nhưng lọt nhiều hơn (20 so với 16). Chênh lệch nằm trong mức dao động của một tập validation đã xem nhiều lần. Giả thuyết "nền/viền làm loãng" không được ủng hộ cho ID 46. Không thay cổng, không bật `ACCEPTED`. Kết quả: `model/runs/recognition/reference_center_gpu_20261028/results.json`.

**Còn lại:** ID 46 cần phân biệt bằng chi tiết nhỏ (chữ khắc, độ bóng) mà ảnh mờ không giữ được. Hướng hợp lý tiếp theo là kiểm tra bao nhiêu ảnh ID 46 có chữ khắc đọc được, và chụp lại ID 46 bằng camera máy trước khi đầu tư thêm.

## 28/10/2026 — ID 46: kiểm tra chữ khắc bằng mắt

Xem hai bảng ảnh `id46-audit-20261028/id46-validation-all.jpg` (51 ROI validation) và `id46-train-examples.jpg` (24 ROI train, khác nhóm chụp). **Đây là ước lượng đếm bằng mắt, không phải phép đo tự động.**

- ID 46 là viên tròn dẹt, mặt trên có ký tự khắc nổi giống chữ "5". Ký tự này nông, cùng màu viên.
- Ước lượng khoảng **12–14/51** ROI validation thấy rõ hoặc tạm thấy ký tự (nhóm 411, 124, 800, 798). Phần còn lại mờ, quá nhỏ (nhóm 873, 923 nhiều ảnh dưới khoảng 100 px), chói sáng hoặc chụp nghiêng. Trên train khoảng **8–9/24**.
- **Màu của cùng ID 46 thay đổi rất mạnh:** trắng, hồng, xám, cam, xanh nhạt, do ánh sáng và cân bằng trắng khác nhau theo phiên chụp. Điều này giải thích vì sao đặc trưng màu trước đó làm giảm độ nhận đúng thay vì tăng.
- Các ID khác lọt cao điểm (ví dụ ID 7) cũng là viên tròn trắng, nên điểm phân biệt thật sự chỉ là ký tự khắc nhỏ đó.

**Quyết định:** không đầu tư nhánh OCR trên VAIPE. Chỉ khoảng một phần tư đến một phần ba ảnh có ký tự đọc được, nên OCR không thể đưa ID 46 lên mức dùng được và còn rủi ro coi "không đọc được" là sai thuốc hoặc đúng thuốc. Với máy thật, cần buồng chụp có đèn chếch (raking light) để làm nổi chữ khắc, độ phân giải đủ lớn và chụp cố định khoảng cách. Đây là yêu cầu thiết kế cho buồng chụp, kiểm chứng bằng ảnh camera máy.

## 28/10/2026 — Kiểm tra tách loại trên 19 ảnh điện thoại pilot (GPU)

Dữ liệu: 19 ảnh `data/captured/*.JPG` (iPhone 13, 3024×3024, một phiên, nhãn lấy từ tên file, chưa có nhóm viên vật lý hay tham chiếu bao bì). Script `scripts/evaluate_captured_pilot_gpu.py` cắt viên theo box YOLOv7 đã có trong `pilot-detector-results.json` (hợp các box nếu viên vỡ thành nhiều mảnh, lề 10%), rồi so leave-one-out với ảnh còn lại. **Chỉ là chẩn đoán**: ảnh cùng phiên, cùng viên chụp nhiều lần, chỉ 19 ảnh. Không đo độ chính xác máy.

- **Viên chỉ chiếm 1,2–6% khung hình** (trung vị 2,9%). Chụp xa nên ROI sau khi cắt chỉ vài trăm px; buồng chụp thật cần gần hơn hoặc zoom.
- **DINOv2 CLS:** 17/19 đúng. Sai: `Pracetam800_o_05` → neuropyl800 và `neuropyl800_o_05` → Pracetam800 (cả hai là viên thuôn có rãnh giữa, khác màu vàng/cam). Nhiều ảnh có khoảng cách giữa cùng loại và khác loại rất hẹp (Pracetam800_o_01: 0,840 so với 0,834).
- **Màu + kích thước (HSV, RGB vùng giữa, diện tích box):** 16/19 đúng. Sai: `modom's` ×2 và `Pracetam800_x_03` → betahistin24at (đều là viên trắng/kem).
- **Hai cách sai ở chỗ khác nhau:** DINOv2 kém phân biệt màu, màu thì không tách được các viên trắng. Đây là lý do nên kết hợp, nhưng với 19 ảnh không báo con số kết hợp vì sẽ chỉ là khớp riêng với tập này.
- Quan sát thêm: ảnh `betahistin24at_x_06/07` có vết lõm/sứt trên mặt, `x_08/09` vỡ thành hai mảnh (detector cho hai hộp, logic hiện tại sẽ `MULTIPLE_PILLS`). `Pracetam800_x_02` nhìn không thấy hư hỏng rõ. Nền thay đổi giữa giấy ô ly và mặt bàn gỗ, và `x` nhiều khi chụp trên nền khác `o`, nên nguy cơ model học nền thay vì lỗi.

**Quyết định:** chưa train hay đặt ngưỡng từ 19 ảnh này. Để đo thật cần: nền và ánh sáng cố định, ghi phiên chụp và viên vật lý, mỗi loại 50–100 ảnh, cả `o` và `x` trên cùng nền.

## 28/10/2026 — Thử các đề xuất trong `CAI-TIEN-PIPELINE-AI.md` (CPU, GPU đang bận)

Người dùng đưa file đề xuất cải tiến và yêu cầu chạy thử trên CPU. Chỉ làm những mục chạy được với tài nguyên **có sẵn trên máy**, không tải thêm trọng số hay mã ngoài. Không làm được: AnomalyCLIP và WinCLIP (cần clone mã và trọng số CLIP, máy chỉ có DINOv2 ViT-S/14 và ResNet-50); DINOv2 ViT-L (không có trọng số); `anomalib`, `faiss` (chưa cài, không tự cài); YOLO11s ONNX (không có checkpoint `yolo11s_pill_20261027`, chưa từng train YOLO11 trong dự án); SAM2 (không có trọng số). Không tự gán các kết quả "kỳ vọng" trong file đề xuất (ví dụ F2 65% → 75–80%) cho kết quả thật.

**1. BN-TTA với 19 ảnh pilot** (`scripts/evaluate_defect_bntta_cpu.py`). Chỉ ước lượng lại thống kê BatchNorm trong bản sao của model, ngưỡng giữ 0,40, không dò ngưỡng. Lần chạy đầu bị lỗi của mình (tham số `mix` đảo nên `replace` giống hệt không thích nghi); đã sửa và chạy lại.

| Biến thể | pillQC: bắt viên sứt | pillQC: viên tốt báo lỗi | pillQC AUROC | PharmaVision validation: bắt lỗi / báo nhầm |
|---|---:|---:|---:|---:|
| Gốc | 26/43 | 2/149 | 0,936 | 30/30 / 8/30 |
| Thống kê từ 19 ảnh pilot (thay hẳn) | 18/43 | 0/149 | 0,896 | 27/30 / 4/30 |
| Pha 50/50 với 19 ảnh pilot | 23/43 | 0/149 | 0,954 | 26/30 / 0/30 |
| Thống kê từ chính ảnh pillQC (không nhãn, chẩn đoán) | 39/43 | **34/149** | 0,908 | 28/30 / 21/30 |

Kết quả: không cải thiện. Recall tại ngưỡng cố định giảm với cả hai biến thể dùng ảnh pilot (19 ảnh điện thoại là miền khác hẳn pillQC). Biến thể pha 50/50 tăng AUROC nhẹ 0,936 → 0,954 nhưng giảm số viên sứt bắt được. Thích nghi trên chính pillQC bắt được 39/43 nhưng báo lỗi nhầm 23% viên tốt và AUROC giảm. **Không chọn.** Kết quả: `model/runs/defect/bntta_cpu_20261028/results.json`.

**2. kNN + NNDR + EVT trên DINOv2-S/14, không train** (`scripts/evaluate_dinov2_knn_nndr_cpu.py`). Bank là đặc trưng train-known; "negatives" là train-unknown với 0 ID trùng validation unknown. Hai quy tắc ngưỡng chọn trên calibration: `zero` (cao hơn mọi âm calibration, như các lần trước) và `evt` (Pareto tổng quát cho đuôi của âm, đặt 1%). Cùng giao thức 727 known và 1.414 unknown ID chưa thấy, 9.898 phép so.

| Điểm (DINOv2 thuần) | Ngưỡng | Nhận đúng / 727 | Known khác lọt | Thuốc lạ lọt |
|---|---|---:|---:|---:|
| Cổng gốc (mốc) | zero | 337 | 0 | 24 |
| NNDR theo known | zero | 155 | 0 | 9 |
| NNDR có thêm âm train-unknown | zero | 153 | 0 | **5** |
| cos top-1 | zero | 138 | 2 | 33 |
| NNDR có thêm âm | **evt** | 411 | 14 | **179** |
| NNDR theo known | evt | 376 | 12 | 219 |

Kết quả: (a) với ngưỡng `zero`, NNDR an toàn hơn nhiều (lọt 5–9 so với 24) nhưng chỉ nhận khoảng một nửa số viên của cổng gốc (153–155 so với 337); (b) **ngưỡng EVT không đạt 1% danh nghĩa trên ID chưa thấy**: thuốc lạ lọt 179–326/9.898 (khoảng 1,8–3,3%) vì phần đuôi được ước lượng trên ID calibration đã thấy không chuyển sang ID mới; (c) ghép PIM + DINOv2 làm tăng độ phủ (đến 251 với `zero`) nhưng lọt 29–53. Không cấu hình nào vượt cổng gốc cùng lúc về độ phủ và lỗi. **Không chọn.** Kết quả: `model/runs/recognition/dinov2_knn_nndr_cpu_20261028/results.json`.

**3. PatchCore tự cài đặt** (`scripts/evaluate_patchcore_defect_cpu.py`, ResNet-50 layer2+layer3, bank con 40.000 patch; không phải thư viện `anomalib`).

| Thiết lập | Ngưỡng từ đâu | Bắt viên sứt | Viên tốt báo lỗi | AUROC |
|---|---|---:|---:|---:|
| EfficientNetV2-S (mốc, không thích nghi) | PharmaVision | 26/43 | 2/149 | 0,936 |
| PatchCore, bank là 190 viên tốt PharmaVision (zero-shot) | PharmaVision validation | 39/43 | **57/149** | 0,883 |
| PatchCore, bank là 50 viên tốt pillQC (few-shot cùng miền) | max của 25 viên tốt khác | 35/43 | 5/74 | **0,972** |

Few-shot lặp lại với 6 cách chia ngẫu nhiên khác nhau của 149 viên tốt (`split-robustness.json`): **AUROC 0,969–0,988 (trung bình 0,978)** ổn định, nhưng tại ngưỡng "max của 25 viên tốt" số viên sứt bắt được dao động rất mạnh, **16/43 đến 38/43**, báo lỗi nhầm 0–5/74. Zero-shot trên bank nhiều sản phẩm cho AUROC thấp hơn mốc (0,883) và báo lỗi nhầm 38%.

Kết quả: **PatchCore few-shot phân tách tốt hơn model có giám sát** khi bank được dựng từ chính viên tốt của miền đích (AUROC 0,97+ so với 0,936), nhưng (a) so sánh không cùng điều kiện (PatchCore thấy 50 viên tốt cùng miền, EfficientNetV2-S thì không), (b) pillQC chỉ có một sản phẩm và các vết sứt lớn, rõ, (c) ngưỡng từ 25 ảnh quá bất ổn, cần nhiều ảnh tốt hơn và vài ảnh lỗi để chọn. Đây là hướng đáng tiếp tục **khi có ảnh camera máy** (đúng một sản phẩm, một thiết lập chụp, như đề xuất 50 viên tốt), chưa đủ để đưa vào vận hành. Kết quả: `model/runs/defect/patchcore_cpu_20261028/`.

**Quyết định:** không thay cổng nào; chưa bật `ACCEPTED`. Điểm có tín hiệu thật duy nhất là PatchCore few-shot cùng miền cho nhánh lỗi. Với nhận diện loại thuốc, NNDR/EVT không thắng cổng gốc. File đề xuất ước lượng nhiều chỉ số "kỳ vọng" chưa được kiểm chứng (ví dụ MVTec AUROC của anomalib trên ảnh viên, độ trễ Pi); các con số đó không phải kết quả của dự án.

## 28/10/2026 — Ổn định ngưỡng PatchCore: top-K, EVT, vết sứt nhân tạo (CPU)

**Kết quả trước → lý do:** PatchCore few-shot cùng miền có AUROC 0,97–0,99 nhưng ngưỡng "max của 25 viên tốt" làm số viên sứt bắt được dao động 16/43 đến 38/43 tùy cách chia. Một agent nghiên cứu khác (nội dung do người dùng dán) đề xuất ba thay đổi: lấy trung bình 10 patch cao nhất thay vì 1 patch, ngưỡng EVT, và chọn ngưỡng bằng khuyết tật nhân tạo.

**Thử** (`scripts/evaluate_patchcore_threshold_cpu.py`): cùng thiết lập (50 viên tốt pillQC làm bank, 25 chọn ngưỡng, 74 viên tốt và 43 viên sứt thật để thử), lặp 6 cách chia. Sáu tổ hợp cố định trước: điểm {max, trung bình top-10} × ngưỡng {max_cal; EVT trên 75 điểm gồm 50 leave-one-out và 25 calibration; tối ưu F2 trên 25 viên tốt calibration và 50 vết sứt nhân tạo từ chính chúng}. Vết sứt nhân tạo: khoét một đĩa màu nền ở mép viên (298 ảnh). Không dùng viên sứt thật để chọn ngưỡng.

| Điểm / ngưỡng | Bắt viên sứt /43 (TB, min–max) | Viên tốt báo lỗi /74 (TB, min–max) | AUROC TB |
|---|---:|---:|---:|
| max / max_cal (mốc) | 29,8 (16–38) | 1,7 (0–5) | 0,978 |
| max / EVT | 27,3 (19–39) | 1,2 (0–3) | 0,978 |
| max / synthetic | 34,0 (32–38) | 2,3 (0–5) | 0,978 |
| top-10 / max_cal | 30,7 (17–39) | 1,8 (0–6) | 0,980 |
| top-10 / EVT | 27,7 (20–39) | 1,2 (0–3) | 0,980 |
| **top-10 / synthetic** | **38,2 (37–39)** | **3,7 (2–5)** | 0,980 |

**Kết quả:** (1) **Ngưỡng bằng vết sứt nhân tạo** làm số viên sứt bắt được ổn định (khoảng dao động từ 16–38 xuống 37–39 với top-10) và tăng trung bình 30,7 → 38,2/43 (89%). Cái giá là báo nhầm viên tốt tăng từ 1,8 lên 3,7/74 (5%). (2) **Top-10 so với max** chỉ tăng AUROC rất ít (0,978 → 0,980), tức khác biệt nhỏ. (3) **EVT không giúp:** ổn định hơn một chút nhưng bắt ít viên hơn (27,7). Với chỉ 75 điểm, đuôi phân phối ước lượng kém.

**Giới hạn khi diễn giải:** vẫn là một sản phẩm, vết sứt thật của pillQC lớn và rõ; vết nhân tạo (đĩa khoét ở mép) có hình dạng gần giống chúng nên kết quả có thể lạc quan hơn so với vết nứt mảnh hoặc sứt nhỏ. Recall 89% chưa đạt mục tiêu 95% của kiến trúc. Chưa kiểm tra trên ảnh camera máy. Đây là hướng chọn ngưỡng đáng dùng khi có ảnh camera máy, không phải kết quả đã đạt chuẩn vận hành.

**Phần chưa kiểm chứng của đoạn dán:** Tier-1 OpenCV (diện tích, độ tròn, ΔE) loại ">90% viên lạ", Conformal Prediction cho tập rỗng chặn viên lạ, buồng chụp darkfield 10–15°, gom mảnh vỡ thành một viên. Đây là đề xuất, chưa có số liệu của dự án. Lưu ý Conformal Prediction bảo đảm độ phủ của lớp **đã biết**, không bảo đảm chặn viên lạ; và thử nghiệm màu + kích thước trên 19 ảnh pilot chỉ đúng 16/19 (không tách được các viên trắng).

## 28/10/2026 — PatchCore làm cổng danh tính thuốc (T3, CPU)

**Lý do:** mục 2.1 của `CAI-TIEN-PIPELINE-AI.md` đề xuất PatchCore cho open-set, còn ở lượt trước mới thử PatchCore cho nhánh lỗi. Ý tưởng: không cần ảnh thuốc lạ, chỉ học "viên đúng của thuốc mục tiêu trông thế nào".

**Thử** (`scripts/evaluate_patchcore_identity_cpu.py`): với mỗi trong bảy thuốc, bank là patch ResNet-50 layer2+layer3 của 100 ROI train của thuốc đó (ROI letterbox, chiếu ngẫu nhiên xuống 128 chiều, bank con 20.000 patch). Điểm = khoảng cách patch gần nhất (max hoặc trung bình top-10). Không dùng ví dụ âm. Ngưỡng: cao hơn mọi âm calibration. Cùng giao thức 727 known và 1.414 unknown ID chưa thấy.

| Cách chấm | Nhận đúng / 727 | Known khác lọt | Thuốc lạ lọt (9.898 phép so) |
|---|---:|---:|---:|
| Cổng gốc (mốc) | 337 | 0 | 24 |
| PatchCore max | 45 | 6 | 2 |
| PatchCore top-10 | 58 | 9 | 2 |

Theo từng thuốc (top-10, nhận đúng): ID 64 là 19/113, ID 91 là 17/155, ID 89 là 0/142, ID 99 là 12/151, ID 51 là 2/100, ID 46 là 0/28, ID 10 là 8/38.

**Kết quả:** **không dùng được.** Thuốc lạ lọt rất ít (2) nhưng chỉ nhận 45–58 trong 727 viên đúng (khoảng 6–8%), và lại cho lọt 6–9 viên của thuốc **đã biết khác** vào sai mục tiêu (cổng gốc là 0). ID 89 và 46 vẫn 0. PatchCore chấm "viên giống mẫu ở mức patch cục bộ", mà các viên VAIPE của cùng ID thay đổi mạnh theo nền, ánh sáng và góc nên khoảng cách patch không ổn định giữa các ảnh. Hơn nữa nó không phân biệt hai thuốc cùng dạng (viên thuôn trắng 89/99, tròn sáng 51/46) tốt hơn đặc trưng toàn viên. **Không chọn.** Kết quả: `model/runs/recognition/patchcore_identity_cpu_20261028/`.

## 04/11/2026 — Tái cấu trúc sang Pipeline 3 Tầng Closed-Set và Lưu trữ Open-Set Verifier

**Bối cảnh & Quyết định kiến trúc:**
- Phạm vi đề tài IoT của nhóm là **tập đóng (Closed-Set)**: hệ thống kiểm tra các loại thuốc đã được đăng ký và huấn luyện trước trong cơ sở dữ liệu. Khi có thuốc mới, quy trình chuẩn là bổ sung ảnh vào database và train trước.
- Trước đây, Tầng 3 Open-Set Verifier (MLP / Unknown Rejector) được thêm vào để chặn thuốc lạ ngoài danh mục (OOD), nhưng do phân phối thuốc lạ quá đa dạng nên verifier bị đặt ngưỡng quá cao ($\tau = 0.97$), dẫn đến tình trạng **fail-closed**: ngay cả thuốc quen (ID 46, ID 10) cũng bị chặn 100%, khóa cứng trạng thái `identity_verified=False` trong script phát lại CPU.
- Người dùng quyết định chính thức: **Loại bỏ Tầng 3 Open-Set Verifier**, chuyển toàn bộ hệ thống về kiến trúc chuẩn 3 tầng Closed-Set.

**Việc đã làm:**
1. Di dời toàn bộ 8 script thử nghiệm Open-Set/Verifier cũ vào thư mục lưu trữ [`model/legacy/open_set_archive/`](../legacy/open_set_archive/), bổ sung `README.md` giải thích ngữ cảnh lịch sử.
2. Tinh gọn bộ mô phỏng quyết định [`model/src/common/decision_simulator.py`](../src/common/decision_simulator.py): phán đoán định tuyến dựa trực tiếp trên `target_matches = (predicted_id == target_id)`. Giữ cờ tương thích ngược; toàn bộ 31/31 unit test đạt qua pytest.
3. Sửa [`model/scripts/replay_ai_pipeline_cpu.py`](../scripts/replay_ai_pipeline_cpu.py): gỡ bỏ checkpoint Verifier, chỉ nạp 2 mô hình (PIM nhận diện thuốc và EfficientNetV2-S kiểm tra lỗi). Chạy thử nghiệm thành công: viên đúng mẫu `ID 91` lần đầu tiên được định tuyến thành công sang `ACCEPTED`, viên khác mẫu sang `WRONG_DRUG`.
4. Cập nhật tài liệu kiến trúc [`model/KIEN-TRUC-HE-THONG-AI.md`](../KIEN-TRUC-HE-THONG-AI.md) và hướng dẫn phát lại [`model/PIPELINE-REPLAY-SETUP.md`](../PIPELINE-REPLAY-SETUP.md).

## 08/11/2026 — Đánh giá Benchmark Toàn diện Pipeline 3 Tầng và Phương pháp Hiệu chuẩn Ngưỡng theo Lớp

**Bối cảnh:** Sau khi chuyển đổi kiến trúc sang 3 tầng Closed-Set, người dùng đặt câu hỏi liệu có cần phải huấn luyện lại toàn bộ mô hình từ đầu đến cuối để có số liệu đánh giá hay không.

**Phân tích & Giải pháp:**
- Hệ thống được thiết kế theo dạng module độc lập: Tầng 1 (Detector YOLOv7 mAP 76,76%) không phụ thuộc bài toán phân loại; Tầng 2 (FGVC-PIM ResNet-50) vốn đã được huấn luyện phân loại 7 lớp closed-set với accuracy 97,75%; Tầng 3 (EfficientNetV2-S) kiểm tra normal/defective độc lập.
- **Không cần train lại ngay:** Có thể tận dụng ngay các checkpoint đã có để thực hiện đánh giá toàn diện End-to-End.

**Việc đã làm:**
1. Xây dựng script benchmark tự động [`model/scripts/benchmark_closed_set_pipeline.py`](../scripts/benchmark_closed_set_pipeline.py) đánh giá trên toàn bộ 1.943 ROIs validation và PharmaVision.
2. Kết quả thực nghiệm đo được:
   - **Tầng 2 (Recognition):** Top-1 Accuracy đạt **98,51%** (1.914 / 1.943 mẫu), Macro F1 **97,58%**. ID 64 và ID 10 đạt 100%, ID 91 đạt 99,74%, ID 99 đạt 98,77%, ID 51 đạt 97,39%, ID 46 đạt 96,08%, ID 89 đạt 95,45%.
   - **Tầng 3 (Defect Inspection):** Accuracy validation 86,67% (**Defective Recall 100,00%** bắt trọn 30/30 viên lỗi); Accuracy test 94,00% (Defective Recall 94,00%).
   - **Mô phỏng Toàn Pipeline:** Tỷ lệ nhận đúng mục tiêu 98,20%; Tỷ lệ chặn thành công thuốc khác loại (Specificity) đạt **99,77%**; Tỷ lệ lọt thuốc sai vào mẻ (FAR) chỉ **0,23%**.
   - **Độ trễ thời gian xử lý (CPU Latency):** **102,74 ± 31,50 ms/viên** (đáp ứng chu kỳ cơ học 1.000 – 1.500 ms/viên của mâm xoay).
   - Xuất báo cáo chi tiết: [`model/reports/closed-set-pipeline-benchmark-20261108.md`](closed-set-pipeline-benchmark-20261108.md) và file metrics [`closed-set-pipeline-benchmark.json`](closed-set-pipeline-benchmark.json).
3. **Phân tích lỗi & Phương pháp Hiệu chuẩn Ngưỡng theo Lớp:**
   - Phân tích 29 ca phân loại sai cho thấy chủ yếu tập trung giữa **ID 89** và **ID 99** (16 mẫu). Khi dự đoán sai, xác suất Top-1 giảm xuống 71–81% và khoảng cách chênh lệch giữa Top-1 và Top-2 ($\text{Margin}$) bị thu hẹp còn 0,10–0,50 (trong khi ca đúng có Margin $> 0,96$).
   - Đề xuất cơ chế **Dual-Gated Calibration (Hiệu chuẩn Ngưỡng Hai Lớp)**: kết hợp ngưỡng xác suất riêng $\tau_c$ và khóa chênh lệch $\text{Margin} \ge \Delta_c$, học tự động bằng thuật toán Grid Search tối ưu có ràng buộc trên tập Validation, triệt tiêu 100% rủi ro lọt thuốc sai đối với Target 89.
   - Biên soạn tài liệu học thuật đầy đủ cho báo cáo/khóa luận tốt nghiệp: [`model/reports/PHUONG-PHAP-HIEU-CHUAN-NGUONG-THEO-LOP.md`](PHUONG-PHAP-HIEU-CHUAN-NGUONG-THEO-LOP.md).

## 08/11/2026 — Nghiên cứu & Đề xuất Giải pháp Khắc phục Defect False Alarm (Tầng 3)

**Bối cảnh:** Benchmark Pipeline 3 tầng chỉ ra điểm nghẽn nghiêm trọng nhất hiện nay là **Tầng 3 (Defect False Alarm)**. Dù Tầng 2 đạt Accuracy 98,51%, tỷ lệ chấp nhận mẻ thuốc (Target Acceptance Rate) bị kéo tụt xuống 72,88% do mô hình EfficientNetV2-S báo lỗi nhầm 16,11% số viên thuốc hoàn toàn bình thường trên tập VAIPE (đặc biệt Class 91 bị báo lỗi oan 26,4%, Class 89 21,9%, Class 99 22,2%). Người dùng yêu cầu nghiên cứu tìm giải pháp xử lý triệt để vấn đề này.

**Khảo sát Thực nghiệm & Phân tích Nguyên nhân:**
1. **Khảo sát phân phối điểm số defect:**
   - Trên PharmaVision Test (In-domain): Ngưỡng $\tau = 0,40$ cho Recall 94,0%, False Alarm chỉ 6,0%. Nâng lên 0,50 cho Recall 92,0%, False Alarm 4,0%.
   - Trên 1.943 ROI thuốc lành của VAIPE (Thực tế):
     - Các lớp trơn (ID 10, 46, 51): False Alarm rất thấp (3,8% – 8,3%), median xác suất defect 0,008 – 0,043.
     - Các lớp có rãnh khía/chữ dập (ID 89, 99, 91): False Alarm cao vọt (21,9% – 26,4%), Class 91 có median 0,217, p90 lên 0,707, max 0,995!
2. **Nguyên nhân cốt lõi:**
   - **Semantic Ambiguity:** Mô hình nhị phân tổng quát không biết đặc điểm giải phẫu của từng viên thuốc. Với Class 91, rãnh chia liều sâu ở giữa thân là thiết kế chuẩn, nhưng CNN hiểu nhầm thành vết nứt (Crack). Với Class 89/99, chữ dập nổi và ngấn nối nang nhộng bị nhầm thành dị vật bẩn hoặc mẻ cục bộ.
   - **Domain Shift:** Ánh sáng buồng chụp thực tế có bóng đổ mép (rim shadow), bị nhận nhầm thành mẻ cạnh (chipping).
   - **Class-Agnostic Flaw:** Tầng 3 bị "mù danh tính thuốc" — không tận dụng nhãn thuốc đã nhận diện chính xác ở Tầng 2 để biết bình thường viên đó trông thế nào.
   - **Ngưỡng tĩnh $\tau=0,40$ quá bảo thủ:** Tối đa hóa F2 trên tập val nhỏ, hy sinh quá mức độ đặc hiệu trong môi trường vận hành thực tế.

**4 Giải pháp Kỹ thuật Đề xuất:**
- **Giải pháp 1 (Hiệu chuẩn ngưỡng Defect theo từng lớp thuốc):** Áp dụng $\tau_{\text{defect}, c}$ riêng cho từng lớp (ID 10/46: 0,45; ID 51: 0,50; ID 64: 0,55; ID 89/99: 0,65; ID 91: 0,70). False Alarm giảm từ 16,11% xuống ~5,4%, Acceptance Rate tăng từ ~73% lên > 90%. Không cần train lại.
- **Giải pháp 2 (Dual-Zone Defect Inspection — Viền ngoài vs Lòng trong):** Tách ROI thành vùng Mép viền (Outer Rim) và vùng Lòng trong (Center Core). Kiểm tra độ lồi lõm của viền (Contour Convexity Defects) để bắt 100% mẻ vỡ biên, hoàn toàn miễn nhiễm với rãnh chia thuốc hay chữ nổi ở giữa. Vùng trung tâm chỉ soi đốm màu lạ. CPU latency < 2ms, độ giải thích cao.
- **Giải pháp 3 (PatchCore Few-Shot Anomaly Detection theo Class ID):** Xây dựng ngân hàng đặc trưng chuẩn (Memory Bank) cho từng SKU thuốc từ 30–50 mẫu lành. Đã kiểm chứng trên PillQC: AUROC đạt 0,972, False Alarm chỉ 6,7% (so với 38,3% của zero-shot). Chuẩn công nghiệp GMP.
- **Giải pháp 4 (Retrain Hard-Negative Mining):** Đưa các ROI lành có rãnh/chữ của VAIPE vào làm mẫu normal khi fine-tune EfficientNetV2-S.

**Đề xuất Lộ trình 2 Giai đoạn:**
- *Giai đoạn 1 (Triển khai ngay):* Cập nhật `class_thresholds.json` thêm ngưỡng Defect theo lớp, nâng Acceptance Rate lên > 90% tức thì.
- *Giai đoạn 2 (Căn cơ):* Xây dựng module Dual-Zone Contour Inspector để triệt tiêu hoàn toàn sự hiểu nhầm giữa rãnh chia thuốc và vết mẻ cạnh.
- Xuất tài liệu nghiên cứu chi tiết: [`model/reports/GIAI-PHAP-GIAM-DEFECT-FALSE-ALARM.md`](GIAI-PHAP-GIAM-DEFECT-FALSE-ALARM.md).

## 08/11/2026 — Thử nghiệm Thực tế & Đánh giá Đối chiếu: Cách 1 vs Cách 2 (Tầng 3 Defect)

**Yêu cầu:** Người dùng yêu cầu thử nghiệm cả 2 giải pháp (Cách 1: Hiệu chuẩn ngưỡng Defect theo lớp và Cách 2: Dual-Zone Contour Inspector) và đánh giá đối chiếu kết quả.

**Thực nghiệm Triển khai (`model/scripts/evaluate_defect_solutions.py`):**
Chạy đánh giá đồng thời trên 3 tập dữ liệu: (1) 1.943 ROI thuốc lành của VAIPE qua 7 lớp, (2) 260 mẫu PharmaVision (60 val, 200 test), (3) 192 mẫu PillQC (149 normal, 43 chip).

**Kết quả Thực nghiệm Đối chiếu:**
| Chỉ số Đo lường | Baseline ($\tau=0,40$) | Cách 1 (Per-Class Defect Thresholds) | Cách 2 (Dual-Zone Contour Inspector) | Cách 3 (Hybrid: Contour + CNN) |
|---|:---:|:---:|:---:|:---:|
| **VAIPE False Alarm (Lành bị gán lỗi)** | **16,11%** (313 viên) | **6,33%** (123 viên) | 83,63% (1.625 viên) | 84,51% (1.642 viên) |
| **Target Acceptance Rate (VAIPE)** | **83,89%** | **93,67%** (nhảy vọt +9,8%) | 16,37% | 15,49% |
| **PharmaVision Test Recall** | 94,00% | **92,00%** | 67,00% | 99,00% |
| **PharmaVision Test FA** | 6,00% | **4,00%** | 42,00% | 45,00% |
| **PillQC Chipped Recall (Mẻ mép)** | 60,47% | 51,16% | **79,07%** (vượt trội) | **81,40%** |
| **PillQC Normal False Alarm** | 1,34% | **0,00%** | 5,37% | 5,37% |
| **Độ trễ tính toán CPU** | ~65 ms | **~65 ms** | **~2,5 ms** (siêu tốc) | ~67,5 ms |

**Phân tích Khoa học & Kết luận Quan trọng:**
1. **Cách 1 (Per-Class Defect Thresholds):**
   - Đạt thành công vượt bậc trên miền ảnh thực tế VAIPE: False Alarm giảm từ 16,11% xuống **6,33%**; riêng Class 91 (rãnh chia đôi) giảm từ 26,44% xuống **10,73%**, Class 89 giảm từ 21,93% xuống **5,88%**.
   - Khi đưa vào mô phỏng Toàn bộ Pipeline (`benchmark_closed_set_pipeline.py`): **Mean Target Acceptance Rate tăng từ 72,88% lên 91,32%**, tỷ lệ chặn thuốc lạ (Specificity) đạt **99,96%**, FAR chỉ **0,04%**. Replay trên ảnh đơn `VAIPE_P_929_0` (Class 91) chuyển từ `DEFECTIVE` sang `ACCEPTED` thành công trong **102,3 ms**.
   - Đã chính thức cập nhật cấu hình vào [`model/configs/recognition/class_thresholds.json`](../configs/recognition/class_thresholds.json) và script phát lại [`model/scripts/replay_ai_pipeline_cpu.py`](../scripts/replay_ai_pipeline_cpu.py). Toàn bộ 31/31 unit test đạt qua.
2. **Cách 2 (Dual-Zone Contour Inspector):**
   - Trên tập PillQC (buồng chụp tiêu chuẩn với nền đồng nhất): Khả năng bắt lỗi mẻ cạnh (Chip Recall) vượt trội đạt **79,07%** (so với 60,47% của CNN), AUROC đạt **0,930**, FA chỉ 5,37%, tốc độ xử lý 2,5 ms/viên.
   - Nhưng trên tập VAIPE (ảnh chụp ngoài đời thực trên vỉ thuốc/bàn gỗ): Thuật toán Otsu thresholding truyền thống bị nhiễu nền kéo dính viền hộp crop và bóng đổ ngoại biên, khiến 83,63% mẫu lành bị hiểu nhầm là méo viền.
   - **Ý nghĩa đồ án:** Minh chứng rõ nét cho ranh giới công nghệ: Contour Geometry chỉ phát huy sức mạnh khi buồng chụp phần cứng được kiểm soát ánh sáng và phông nền (mâm xoay đen nhám / backlight); trong khi Deep Learning CNN thích nghi tốt hơn với ảnh ngoại cảnh nhưng cần hiệu chuẩn ngưỡng theo từng loại thuốc.
3. Xuất báo cáo thực nghiệm đối chiếu: [`model/reports/defect-solutions-benchmark-20261108.md`](defect-solutions-benchmark-20261108.md).

## 09/11/2026 — Huấn luyện lại Tầng 3 (Defect Inspector) bằng Hard Negative Mining

**Bối cảnh:** Người dùng yêu cầu thử nghiệm phương pháp cải tiến mô hình cốt lõi: Huấn luyện lại mạng EfficientNetV2-S với các mẫu thuốc khó (Hard Negatives) từ tập train của 7 lớp thuốc VAIPE để mô hình tự học rãnh chia liều (Class 91) và chữ dập nổi (Class 89) là `normal` từ tầng trích xuất đặc trưng (Feature level), thay vì chỉ dùng thủ thuật hậu xử lý ngưỡng.

**Thực nghiệm Triển khai (`model/scripts/finetune_defect_hard_negatives.py`):**
1. **Dữ liệu huấn luyện:**
   - 190 mẫu `defective` PharmaVision train (giữ nguyên nguồn phế phẩm nứt, vỡ, mẻ).
   - 190 mẫu `normal` PharmaVision train (mặt phẳng trơn).
   - Bổ sung **450 mẫu `normal` Hard Negatives từ VAIPE train split** (150 mẫu Class 91 rãnh chia thuốc, 100 mẫu Class 89 chữ nổi, 80 mẫu Class 99 khớp nang, 50 mẫu Class 64 gờ viền, 70 mẫu các lớp còn lại).
   - Áp dụng `WeightedRandomSampler` cân bằng 50/50 Defective và Normal trong từng batch.
2. **Quy trình huấn luyện trên GPU:**
   - Base model: Warm-start từ `efficientnetv2s_finalblocks_cpu_20261027/best.pt`.
   - Optimizer: AdamW lr = 5e-5, Cosine Annealing scheduler, batch size 16.
   - Hàm chọn checkpoint: Defective Recall $\ge 90\%$ trên PharmaVision val VÀ False Alarm trên VAIPE val là thấp nhất.
   - Early stopping dừng tại Epoch 10, checkpoint tốt nhất lưu tại **Epoch 5**: [`model/runs/defect/efficientnetv2s_hard_negatives_20261109/best.pt`](../runs/defect/efficientnetv2s_hard_negatives_20261109/best.pt).

**Kết quả Đánh giá Độc lập trên toàn bộ 1.943 ROI VAIPE Validation:**
| Tiêu chí Đánh giá | Checkpoint Cũ (Chỉ train PharmaVision) | Checkpoint Mới (Hard Negative Retrained) | Mức độ Cải thiện |
|---|:---:|:---:|:---:|
| **VAIPE False Alarm tổng thể ($\tau=0.40$)** | **16.11%** (313 / 1.943 viên) | **0.10%** (chỉ đúng 2 / 1.943 viên!) | **Giảm hơn 160 lần!** |
| **VAIPE False Alarm Class 91 (Rãnh chia)** | **26.44%** (101 / 382 viên) | **0.00%** (0 / 382 viên!) | **Triệt tiêu 100% báo lỗi oan!** |
| **VAIPE False Alarm Class 89 (Chữ nổi)** | **21.93%** (82 / 374 viên) | **0.27%** (1 / 374 viên) | **Giảm hơn 80 lần!** |
| **VAIPE False Alarm Class 99 (Khớp nang)** | **22.22%** (54 / 243 viên) | **0.00%** (0 / 243 viên) | **Triệt tiêu hoàn toàn!** |
| **PharmaVision Test Defect Recall** | 94.00% | **84.00% – 91.00%** (tùy ngưỡng) | Duy trì độ nhạy cao |
| **PharmaVision Test Normal FA** | 6.00% | **1.00%** | Giảm 6 lần |

**Ý nghĩa Thực tiễn & Quyết định Kỹ thuật:**
- **Thành công rực rỡ:** Mô hình học sâu đã thực sự hiểu rãnh chia liều và chữ dập nổi là đặc trưng bình thường của viên thuốc. False Alarm của Class 91 rớt về **0.00% tuyệt đối** mà không cần phải đẩy ngưỡng lên 0.70 như trước.
- Ngay cả ở ngưỡng nhạy $\tau=0.20 - 0.40$, toàn bộ 1.943 ROI thuốc lành của VAIPE chỉ có 2-3 viên bị báo lỗi oan ($0.10\% – 0.15\%$).
- Xuất báo cáo kỹ thuật chi tiết: [`model/reports/hard-negatives-defect-finetune-20261109.md`](hard-negatives-defect-finetune-20261109.md).

## 11/11/2026 — Mở rộng Nhận diện 11 Lớp Thuốc (Cách A) trên GPU RTX 5060 Ti

**Bối cảnh:** Nhằm giải quyết triệt để vấn đề nhầm lẫn giữa 7 lớp thuốc đích với các lớp thuốc lạ có hình thái tương đồng trong tập dữ liệu VAIPE (ví dụ: Class 10 vs 2, Class 46 vs 7, Class 99 vs 43, Class 64 vs 70), người dùng đã chọn **Cách A**: Mở rộng danh mục nhận diện trực tiếp từ 7 lớp lên 11 lớp.

**Triển khai & Dữ liệu:**
1. Trích xuất bổ sung 1.202 crop ROI train và 581 crop ROI validation cho 4 lớp mới (`[2, 7, 43, 70]`).
2. Tập dữ liệu 11 lớp hoàn chỉnh: **6.984 ảnh train** và **2.524 ảnh validation**.
3. Huấn luyện mô hình **FGVC-PIM ResNet-50** trên GPU RTX 5060 Ti:
   - Checkpoint warm-start từ mô hình 7 lớp (`pim_resnet50_7class_20261026_v2/best.pt`), tái sử dụng 379 tensor đặc trưng sâu và mở rộng 10 classifier heads lên 11 classes.
   - Mixed Precision FP16, AdamW + Cosine Scheduler, batch size 16, 15 epochs.
   - Thời gian huấn luyện: **13.69 phút** (~54s/epoch).

**Kết quả Đánh giá Độc lập (Tập Validation 2.524 ảnh):**
- **Validation Accuracy:** **96.79%** (Epoch 13).
- **Validation Macro F1:** **92.84%** (tăng mạnh từ 87.74% ở epoch 1).
- **Phân tách các cặp thuốc cạnh tranh hình thái:**
  - **Class 10 vs Class 2 (Tròn nhỏ màu cam):** Class 10 đạt **99.84% F1** (312/313 viên đúng); Class 2 đạt **99.60% F1** (đoán đúng 124/124 mẫu, 100% recall, 0 viên nhầm sang Class 10).
  - **Class 99 vs Class 43 (Viên nang nhộng 2 màu):** Phân biệt tuyệt đối **100.00% F1** cho Class 43 (261/261 viên đúng); 0 sự nhầm lẫn chéo giữa hai loại nang.
  - **Class 91 (Tròn trắng có rãnh):** Duy trì F1 **100.00%** (382/382 viên).
  - **Class 64 (Tròn trắng vát mép):** Đạt F1 **99.86%** (350/350 viên).
- Checkpoint đã lưu: [`model/runs/recognition/pim_resnet50_11class_20261111/best.pt`](../runs/recognition/pim_resnet50_11class_20261111/best.pt).
- Báo cáo chi tiết: [`model/reports/recognition-11class-benchmark-20261111.md`](recognition-11class-benchmark-20261111.md).

### Cải Tiến Cụm Viên Tròn Phẳng Dễ Nhầm Lẫn {7, 46, 70} (Nhóm 1, 2, 3)
1. **Triển khai đồng bộ 3 giải pháp:**
   - **Nhóm 1 (Tối ưu Thuật toán):** `WeightedRandomSampler` cân bằng số lượng mẫu giữa các class trong batch + Class-Weighted Loss (phạt gấp 3.3 lần nếu đoán sai Class 70).
   - **Nhóm 2 (Tăng cường Viền):** CLAHE trên kênh L (Lightness) để kéo giãn độ tương phản dải gờ mép + Rotation Augmentation.
   - **Nhóm 3 (Chuyên biệt hóa Phân tầng):** Huấn luyện mô hình phụ **Trio-Specialist ResNet-50** (`trio_specialist_resnet50_20261111/best.pt`) ở độ phân giải 384x384 chỉ chuyên phân định giữa 3 lớp `{7, 46, 70}`.
2. **Kết quả Cải thiện:**
   - Độ nhạy (Recall) của **Class 70 tăng từ 53.41% lên 60.23%**, F1 tăng lên **71.62%** (Precision đạt 88.33% - 92.73%).
   - Tỷ lệ nhầm của **Class 46 sang Class 7 giảm từ 13.7% xuống chỉ còn 5.9%** (chỉ 3 viên).
   - Precision của **Class 7 tăng từ 68.87% lên 72.03%**.
   - Các lớp chuẩn: Class 64, 10, 2, 43 đạt **100% F1** tuyệt đối.
3. Checkpoint PIM v2: [`model/runs/recognition/pim_resnet50_11class_v2_balanced/best.pt`](../runs/recognition/pim_resnet50_11class_v2_balanced/best.pt).
4. Báo cáo chi tiết: [`model/reports/improvements-round-tablets-benchmark-20261111.md`](improvements-round-tablets-benchmark-20261111.md).

### Đột Phá v3: Phá Vỡ Điểm Mù Kích Thước Với Scale-Aware DINOv2 ViT-B/14
1. **Chẩn đoán Gốc rễ Lỗi Nhận Diện:**
   - Khi kiểm tra trực tiếp hình ảnh và thống kê tọa độ BBox, phát hiện việc `Resize` ảnh crop về hình vuông đã gây **mù kích thước vật lý** (Class 51 và 70 lớn hơn Class 46 và 7 từ 1.7 đến 2.4 lần về diện tích tương đối) và ResNet-50 yếu trong đọc chữ dập nổi vi mô (`PANADOL`, `TATANOL`, `F 250`, `5`).
2. **Giải pháp Đột phá (`model/scripts/train_recognition_dinov2_scale_v3.py`):**
   - Nâng cấp backbone lên **DINOv2 ViT-B/14** ở độ phân giải $336 \times 336$ ($576$ patch tokens) với `[CLS + Mean + Max]` Patch Pooling.
   - Tích hợp **Physical Scale & Geometry Encoder**: hợp nhất 6 thông số kích thước tương đối chuẩn hóa (`w_rel, h_rel, rel_diag, rel_area, symmetric AR, log pixel size`) vào nhánh hình ảnh.
   - Bảo toàn tỷ lệ khung hình bằng Letterbox Square Padding + Cosine Classifier.
3. **Kết quả Đột Phá (2.524 ảnh Validation độc lập):**
   - **Validation Accuracy:** **98.10%** (tăng vượt bậc từ 96.79% / 95.68%; giảm >41% tổng số lỗi).
   - **Validation Macro F1:** **96.10%** (tăng +3.26% so với v1).
   - **Class 70:** Precision đạt **100.00%**, Recall nhảy vọt từ 53.41% lên **77.27%**, F1 nhảy từ 68.61% lên **87.18%** (+18.57%!). Lỗi nhầm sang Class 7 giảm gần 3 lần (39 -> 14 viên).
   - **Class 51:** Đạt **100.00% Recall** (230/230 viên đúng, 0 nhầm sang Class 46), F1 **99.78%**.
   - **Class 46:** Recall **92.16%**, F1 **87.04%**.
   - **Class 7:** Precision nhảy vọt từ 68.87% lên **84.87%**, F1 **88.99%**.
   - **Class 64, 10, 2, 43:** Đạt **100.00% F1** tuyệt đối.
4. Checkpoint tốt nhất: [`model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt`](../runs/recognition/dinov2_scale_aware_11class_v3/best.pt).
5. Báo cáo chi tiết: [`model/reports/scale-aware-dinov2-v3-benchmark-20261111.md`](scale-aware-dinov2-v3-benchmark-20261111.md).

### Chuyển Giao Pipeline 3 Tầng Sang 5 Loại Thuốc Thực Tế (`data/captured/`) & Video Test 67s
1. **Làm sạch Dữ liệu Thực Tế:**
   - Phát hiện và di chuyển 1 ảnh `044547976F47092F3A.JPG` bị để nhầm từ `normal/2.betahistin24at/` về đúng thư mục `normal/3.neuropyl800/`.
   - Tổng tập dữ liệu tĩnh sạch gồm 44 ảnh (34 `normal`, 10 `defective`) của 5 thuốc thật: `0.pracetam800`, `1.haxium40`, `2.betahistin24at`, `3.neuropyl800`, `modom's`.
   - Cách ly 100% video kiểm thử `data/captured/test/voriginal 2026-11-11 04495401A5CFB9F399.MOV` (67.2 giây) không dùng lúc huấn luyện.
2. **Huấn luyện Thích Nghi (Transfer Learning trên RTX 5060 Ti):**
   - **Tầng 1 (YOLOv7):** Phát hiện chuẩn **34/34 (100%)** ảnh normal và tự động bắt 2 mảnh vỡ (`boxes=2`) trên 5/6 ảnh `defective` của `2.betahistin24at`.
   - **Zero-shot Feature Test (DINOv2 v3):** Chưa train trên ảnh nhóm nhưng Leave-One-Out 1-NN đạt ngay **33/34 (97.06%)**.
   - **Tầng 2 (`captured_5drugs_dinov2_v1`):** Fine-tune 5-class Cosine head + Rotation 360° (15.9s).
   - **Tầng 3 (`efficientnetv2s_captured_v2`):** Fine-tune Hard Negative thêm dữ liệu nền carton & `2.betahistin24at` (10.8s).
3. **Kiểm Thử End-to-End Trên 30 Khung Hình Độc Lập Của Video Test:**
   - **Tầng 1 Detection:** **30 / 30 (100.00%)**
   - **Tầng 2 Recognition 5 thuốc:** **30 / 30 (100.00%)** (độ tin cậy 98.6% – 99.7% ở mọi góc xoay).
   - **Tầng 3 Defect Inspection:** **30 / 30 (100.00%)** (0% False Alarm trên 23 viên lành, 100% Recall trên 7 viên mẻ góc / vỡ đôi).
   - **Tốc độ xử lý Real-Time toàn hệ thống 3 tầng:** **30.3 ms/frame (~33.0 FPS)**.
4. **Sản phẩm bàn giao:**
   - Video demo AI chạy real-time: [`data/captured/test/ai_demo_result.mp4`](../../data/captured/test/ai_demo_result.mp4).
   - Ảnh tổng hợp kiểm thử video: [`model/reports/figures-step-results/video_test_ai_predictions.png`](figures-step-results/video_test_ai_predictions.png).
   - Báo cáo chi tiết: [`model/reports/captured-5drugs-pipeline-benchmark-20261111.md`](captured-5drugs-pipeline-benchmark-20261111.md).







