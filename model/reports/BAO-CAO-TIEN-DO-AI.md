# Báo cáo tổng hợp AI — máy đếm và loại viên

*Cập nhật: 28/10/2026. Đây là báo cáo chính để đọc kết quả hiện tại. Các báo cáo thí nghiệm cũ được giữ làm hồ sơ truy vết; số liệu lịch sử dùng định nghĩa “thuốc lạ” khác không thay thế kết quả đã sửa dưới đây.*

## 1. Kết luận hiện tại

Pipeline nghiên cứu đã chạy được trên ảnh VAIPE: **YOLOv7 phát hiện viên → cắt ROI → FGVC-PIM nhận diện ID → đầu xác minh → EfficientNetV2-S kiểm tra lỗi → quyết định**. Detector và bộ nhận diện 7 lớp có kết quả tốt khi đánh giá đúng phạm vi của chúng. **Hệ thống chưa đủ căn cứ để tự động thả viên**: bộ xác minh còn nhận nhầm một số ID thuốc lạ, mô hình lỗi bỏ sót nhiều viên sứt trên bộ ảnh khác miền, và chưa có ảnh từ camera/buồng chụp thật.

Trong bản replay hiện tại, `identity_verified=False`, `identity_gate_validated=False`, `hardware_ready=False`. Ảnh hoặc danh tính không đủ chắc chắn trả `WRONG_DRUG` và dừng trước khi thả. Chưa có kết nối động cơ/cảm biến thật; bộ đếm chỉ có thể tăng sau cảm biến xác nhận viên rơi trong bản tích hợp sau này.

| Thành phần | Trạng thái | Kết quả cần nhớ |
|---|---|---|
| Nền dữ liệu | Hoàn thành audit/split | VAIPE còn 9.476 cặp ảnh–nhãn hợp lệ; PharmaVision giữ split gốc |
| Phát hiện viên | Có checkpoint YOLOv7 một lớp `pill`; đã thử thêm YOLO11s | COCO AP@0.5:0.95 test: YOLOv7 74,22%, YOLO11s 73,09%; giữ YOLOv7 tạo ROI |
| Nhận diện ID | Có FGVC-PIM 7 ID | Accuracy closed-set test 97,75%; **không đo khả năng từ chối thuốc lạ** |
| Xác minh thuốc lạ | Đang nghiên cứu | Cổng theo ID mục tiêu còn 24 trường hợp lạ lọt trên 1.414 ROI thuộc ID đánh giá mới, gộp 7 tình huống mục tiêu |
| Viên sứt/lỗi | Có EfficientNetV2-S nghiên cứu | Trên pillQC mới miền, bỏ sót 17/43 viên sứt |
| Pipeline | Có replay CPU và mô phỏng quyết định | 4 ảnh replay, 0 lệnh thả, 0 tăng bộ đếm |

**Cập nhật nghiên cứu 28/10:** PIM kết hợp độ giống DINOv2 với ảnh mẫu train, giữ nguyên tỷ lệ ROI, tăng số viên mục tiêu được nhận **337 → 346/727**, giảm trường hợp ID lạ lọt **24 → 16** khi gộp bảy mục tiêu. Đây là cải thiện nhỏ trên validation đã xem, chưa thay mặc định replay và chưa đủ để cho thả. Chi tiết ở mục 4.1.

Các ID VAIPE là nhãn ảnh, **không xác nhận hoạt chất hoặc thuốc thật**. Không suy ra độ an toàn của máy từ những tỷ lệ trên.

## 2. Dữ liệu và phạm vi các lớp

- VAIPE ban đầu có 9.502 cặp ảnh/nhãn. Loại **đồng thời ảnh và nhãn** của 26 cặp lỗi (1 JPEG bị cắt đuôi, 25 box không hợp lệ sau EXIF), còn 9.476 cặp. Split theo nhóm chụp: train 6.633 ảnh / 21.103 box; validation 1.421 / 5.794; test 1.422 / 5.810. Không thấy nhóm chụp giao nhau giữa các split. Danh sách loại trừ: [excluded-invalid-pairs.csv](../../data/processed/vaipe/excluded-invalid-pairs.csv).
- PharmaVision có 640 ảnh; giữ split tác giả: 380 train, 60 validation, 200 test.
- YOLOv7 chỉ cần biết **có viên thuốc**, nên học một lớp `pill` trên toàn bộ VAIPE hợp lệ. Nhánh gọi tên thuốc ở vòng đầu chỉ học bảy ID đã chọn: **64, 91, 89, 99, 51, 46, 10**. Đây là phạm vi thử nghiệm, không có nghĩa VAIPE chỉ có bảy loại thuốc. Cấu hình ở [selected-classes.json](../configs/recognition/selected-classes.json).
- Nhãn VAIPE **107** mang nghĩa “ngoài đơn thuốc” theo ngữ cảnh, không phải một ID ngoại hình thuốc lạ. Những phép đo unknown lịch sử có tính 107 không dùng làm kết luận cuối cho xác minh danh tính. Đánh giá đã sửa loại 107 khỏi tập unknown ngoại hình; không gán nó thành known.
- Đã nhận **19 ảnh pilot chụp điện thoại** trong `data/captured`: 5 tên thuốc, 13 ảnh viên bình thường (`o`), 6 ảnh viên vỡ/sứt (`x`) theo tên file. Tất cả đọc được ở 3024×3024, không trùng SHA-256. Người chụp cho biết tên thuốc đã đối chiếu với bao bì/lô, nhưng mã tham chiếu và nhóm ảnh theo viên vật lý/phiên chưa được ghi trong manifest. Tất cả vẫn `unassigned`; chưa phải dữ liệu kiểm tra camera máy hoặc tập đánh giá độc lập. Xem [hướng dẫn ảnh pilot](../../data/captured/README.md).
- Chẩn đoán YOLOv7 CPU ở ngưỡng demo 0,25 trên 19 ảnh điện thoại: **17 ảnh một hộp, 2 ảnh hai hộp**. Hai ảnh hai hộp là một viên `betahistin24at` vỡ thành hai mảnh; detector thấy từng mảnh. Logic hiện tại dừng ở `MULTIPLE_PILLS`, không thả viên. Chưa có nhãn bounding box để tính AP/recall trên tập này, và chưa có ảnh camera máy để đánh giá chuyển miền vận hành.

## 3. Phát hiện viên và tạo ROI

YOLOv7 một lớp được train 30 epoch, best epoch 29; DINO/ResNet-50 4-scale train 12 epoch. Theo yêu cầu so sánh thêm YOLO11, đã train **YOLO11s một lớp** từ trọng số detection pretrained trong 30 epoch, ảnh 640 px, batch 8, cùng split VAIPE; best epoch **30** theo validation, không dùng test để chọn. Cùng chấm bằng COCOeval trên 1.422 ảnh, 5.810 box test:

| Model | AP@0.5 | AP@0.75 | AP@0.5:0.95 | AR@0.5:0.95 |
|---|---:|---:|---:|---:|
| YOLOv7 | 98,92% | 86,92% | **74,22%** | 80,13% |
| YOLO11s | 98,83% | 85,18% | 73,09% | 79,73% |
| DINO | 98,68% | 84,48% | 71,47% | **81,70%** |

Giữ YOLOv7 để xuất ROI: trên **cùng COCOeval validation**, YOLOv7 đạt **76,76%**, YOLO11s **76,31%**, DINO **73,31%**. Test chỉ kiểm tra quyết định đã chọn, không dùng chỉnh ngưỡng. Ở cutoff confidence 0,25 trên test, YOLOv7 có **5.791 TP / 32 FP / 19 FN**; YOLO11s **5.777 TP / 66 FP / 33 FN**. Cutoff này chỉ để chẩn đoán ROI, chưa phải ngưỡng vận hành. DINO có AR cao hơn khi giữ thêm ứng viên điểm thấp; AR này chưa phải recall ở ngưỡng thả viên.

YOLO11s có khoảng **9,4 triệu tham số**, so với YOLOv7 khoảng **36,5 triệu**. Lượt xuất dự đoán YOLO11s đo inference trung bình **3,71 ms/ảnh** trên RTX 5060 Ti; số YOLOv7 trước đây khoảng **5,2 ms/ảnh gồm inference và NMS**, nên không coi hai con số là benchmark tốc độ ngang quy trình. YOLO11s đáng cân nhắc cho phần cứng hạn chế sau khi đo end-to-end trên Raspberry Pi/camera thật, nhưng **chưa thay nguồn ROI** vì AP và lỗi hộp đều kém hơn ở lượt này. Hai họ dùng kiến trúc và mặc định huấn luyện khác nhau; kết quả chỉ nói về **YOLO11s cấu hình đã chạy**, không chứng minh mọi biến thể YOLO11 kém YOLOv7. Checkpoint nghiên cứu nằm tại `model/runs/detector/yolo11s_pill_20261027/weights/best.pt`; code và lệnh tái lập ở [YOLO11-SETUP.md](../YOLO11-SETUP.md). Các checkpoint/run lớn không đưa lên GitHub.

ROI được ghép một-một giữa hộp YOLOv7 và nhãn gốc với IoU ≥ 0,5, thêm lề crop 10%. Trong bảy ID, có **9.590 crop hợp lệ**: train 5.782, validation 1.943, test 1.865. Mười nhãn không ghép được bị loại khỏi metric classifier, không gán sai sang hộp khác. Dữ liệu: [yolov7_rois](../../data/processed/vaipe/recognition/yolov7_rois).

## 4. Nhận diện danh tính và thuốc lạ

**FGVC-PIM/ResNet-50 bảy lớp** hoàn thành 20 epoch, best epoch 17; macro F1 validation 97,72%. Trên 1.865 ROI test thuộc đúng bảy lớp đã học: accuracy **97,75%**, macro F1 **97,79%**; nhầm lẫn nổi bật là 30 mẫu ID 89 thành ID 99. Closed-set buộc mọi ảnh vào một trong bảy lớp, nên kết quả này không đủ để quyết định thả viên khi có loại thuốc ngoài bảy ID.

Để đo khả năng từ chối, tập unknown validation được loại nhãn ngữ cảnh 107, rồi chia theo **ID thuốc lạ**: 1.414 ROI hiệu chỉnh và 1.414 ROI thuộc ID chưa xuất hiện trong phía hiệu chỉnh. Known validation gồm 1.216 ROI hiệu chỉnh và 727 ROI từ nhóm ảnh khác. Đây là validation **đã được xem nhiều lần**, không phải test độc lập mới.

| Chính sách xác minh trên phía giữ riêng | Known đúng được nhận | Unknown ID mới bị nhận nhầm |
|---|---:|---:|
| Cổng PIM + verifier gốc, một ngưỡng chung | 404/727 (55,57%) | 26/1.414 (1,84%) |
| Cổng theo **ID thuốc mục tiêu**, ngưỡng nghiêm ngặt từng ID | 337/727 (46,35%) | 24 trường hợp trên 1.414 ROI unknown |
| Đầu MLP mới theo ID mục tiêu | 368/727 (50,62%) | 25 trường hợp trên cùng 1.414 ROI |

Dòng thứ hai và ba cộng kết quả của **bảy tình huống thuốc mục tiêu giả định** trên cùng tập ảnh, không phải tỷ lệ sai của một mẻ máy chỉ có một mục tiêu. Ở cổng theo mục tiêu, từng ID là: 64 **70/113 đúng, 0 lạ**; 91 **135/155, 0**; 89 **114/142, 17**; 99 **7/151, 1**; 51 **1/100, 0**; 46 **0/28, 0**; 10 **10/38, 6**. ID 46 bị loại hết; ID 89 và 10 có thuốc lạ gần giống lọt qua. Ngưỡng được đặt để không chấp nhận ROI sai trên phần hiệu chỉnh, nhưng điều đó không bảo đảm cho ID chưa thấy.

Đã thử ArcFace/SupCon, verifier theo ID, đặc trưng màu, đặc trưng không gian ResNet, DINOv2, kNN, điểm OOD hậu kiểm, huấn luyện thêm âm, kiểm tra xoay ảnh, covariance bilinear và đầu MLP. Một số phương pháp tăng số viên đúng được nhận nhưng cũng tăng thuốc lạ lọt, hoặc giảm lỗi lạ bằng cách từ chối quá nhiều viên đúng. MLP mới tăng 337 → 368 viên đúng nhưng lạ lọt 24 → 25; xoay và bilinear không loại được lỗi lạ nào. **Không thay cổng vận hành theo các thử nghiệm này.**

Đã thử thêm DINOv2 phân loại nhiều ID trên GPU như một hướng mở rộng quá bảy lớp: closed-set bảy ID đạt 98,76%, nhưng khi dùng âm train tách hẳn ID unknown validation, cách chấm tốt nhất về độ phủ trong lượt nghiêm ngặt chỉ nhận 48,56% known và vẫn lọt 32 unknown. Vì vậy việc học thêm nhiều ID chưa tự giải quyết khả năng từ chối loại chưa thấy. Repo có script/checkpoint nghiên cứu; pipeline replay vẫn dùng PIM bảy lớp.

### 4.1. Nghiên cứu thay nhánh nhận diện — 28/10/2026

Người dùng cho phép đổi model và pipeline để cải thiện nhận diện. Tiếp tục bằng CPU; hướng mới là **ảnh viên → ROI → đối chiếu ảnh mẫu thuốc mục tiêu → kiểm tra chi tiết → quyết định**, thay vì bắt buộc dự đoán một trong bảy ID trước mọi phép xác minh. Bảy mục tiêu chỉ giữ vai trò benchmark để so sánh công bằng; không phải giới hạn cố định của mạng so cặp.

| Nguồn nghiên cứu trực tiếp | Điều áp dụng hoặc cần thử |
|---|---|
| [ePillID, CVPR Workshops 2020](https://arxiv.org/abs/2005.14288), [mã tác giả](https://github.com/usuyama/ePillID-benchmark) | Metric learning giữa ảnh viên và ảnh tham chiếu; nhiều mặt viên cung cấp thêm thông tin. Lấy ý tưởng đối chiếu ảnh mẫu, không tuyên bố tái lập toàn bộ phương pháp ePillID. |
| [Few-Shot Pill Recognition, CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/html/Ling_Few-Shot_Pill_Recognition_CVPR_2020_paper.html) | W2-net tách viên khỏi nền, mạng nhiều nhánh và khai thác mẫu khó. Bước tiếp theo có cơ sở là tách nền và học chi tiết bề mặt, thay vì chỉ huấn luyện thêm đầu phân loại trên embedding cũ. |
| [DINOv2](https://arxiv.org/abs/2304.07193) | Đặc trưng ở mức ảnh và vùng nhỏ; thử giữ tỷ lệ ROI và so các patch với ảnh mẫu bằng encoder chính thức đã có trên máy. |
| [Pill Gates — hậu xử lý VAIPE](https://github.com/huyenbui117/pill-yolov7/blob/main/ensemble_postprocess.py) | Mã nguồn có danh sách các ID gần giống, gồm 3–89; dùng đơn thuốc để xử lý nhãn. Điều này hỗ trợ tập trung audit các cặp khó, không chứng minh hai ID có cùng danh tính hóa học và không cho phép tự gộp nhãn. |
| [MIRA-Pill, 2026](https://www.techscience.com/cmc/v89n3/69354/html) | Kết hợp nhánh thị giác với đọc chữ khắc khi có bằng chứng đủ tin cậy. Đây là hướng cần nhãn chữ khắc/ảnh rõ; chưa triển khai VLM hoặc coi không đọc được chữ là đúng thuốc. Điểm xếp hạng của bài báo không thay thế phép đo từ chối ID lạ của dự án. |

**Thử nghiệm 1 — mạng so cặp dùng PIM + DINOv2 đóng băng.** Train 20 epoch cố định trên 7.383 ROI thuộc 40 ID; 33 ID âm train tách khỏi unknown validation, loại 107. Các cặp dương phải khác nhóm chụp; 27 ID đủ điều kiện tạo cặp dương, các ID còn lại chỉ làm nguồn âm. Một nửa mẫu âm lấy từ các cặp gần giống trong train. Chọn 16 ảnh mẫu khác nhóm train cho mỗi mục tiêu. So sánh ba biến thể được định trước; chọn mạng so cặp theo số viên đúng được nhận trên calibration với 0 mẫu âm lọt, sau đó mới tổng hợp phần đánh giá. Không dùng test.

| Phương pháp | Viên mục tiêu được nhận / 727 | Trường hợp ID lạ lọt, gộp 7 mục tiêu | Known khác mục tiêu lọt |
|---|---:|---:|---:|
| Cổng PIM gốc | 337 | 24 | 0 |
| Mạng so cặp mới, chọn bằng calibration | 283 | 40 | 0 |
| Cosine PIM + DINOv2 với ảnh mẫu | 190 | 16 | 0 |
| Cosine DINOv2 với ảnh mẫu | 97 | 10 | 0 |

**Không chọn thử nghiệm 1 thay cổng cũ.** Mạng so cặp giảm lỗi ở ID 89 nhưng tăng lỗi ở ID 64/10; cosine giảm lỗi nhờ từ chối quá nhiều viên đúng. Đây không phải cải thiện đồng thời độ phủ và lỗi thuốc khác. Dữ liệu đánh giá gồm 727 ROI known và 1.414 ROI unknown, mỗi ROI unknown được xét dưới bảy tình huống mục tiêu: 9.898 phép so. Không diễn giải các tổng 24/40/16/10 thành tỷ lệ lỗi của một mẻ chỉ có một thuốc mục tiêu. Validation đã xem nhiều lần, nên toàn bộ kết quả là chẩn đoán. Kết quả chi tiết: [pair results](../runs/recognition/reference_pair_cpu_20261028/results.json).

**Thử nghiệm 2 — giữ hình dạng ROI và so chi tiết DINOv2.** Trích xuất lại 112 ảnh mẫu train, 1.943 ROI known validation và 2.828 ROI unknown validation. Letterbox 224 px giữ toàn bộ ROI và tỷ lệ hình học; trung bình patch có trọng số bỏ vùng padding rồi tạo lưới 8×8. So cục bộ dùng điểm tương đồng patch gần nhất theo cả hai chiều, với ảnh mẫu có CLS gần nhất trong từng mục tiêu. Đây là biến thể thực nghiệm do dự án thiết kế, chưa phải segmentation nền hoặc OCR. Bốn cách chấm được định trước; biến thể kết hợp PIM và CLS được chọn trên calibration (532 viên đúng được nhận, 0 mẫu âm lọt), trước khi tổng hợp phần đánh giá.

| Cách chấm ở thử nghiệm 2 | Viên mục tiêu được nhận / 727 | ID lạ lọt, gộp 7 mục tiêu | Known khác mục tiêu lọt |
|---|---:|---:|---:|
| DINOv2 CLS, ROI giữ tỷ lệ | 105 | 12 | 16 |
| DINOv2 patch cục bộ | 78 | 15 | 4 |
| **PIM gốc × độ giống CLS với ảnh mẫu (chọn bằng calibration)** | **346** | **16** | **0** |
| PIM gốc × độ giống patch cục bộ | 287 | 18 | 0 |

Điểm kết hợp được tính `score_target = score_PIM_verifier × (1 + cosine_DINOv2)/2`, vẫn yêu cầu nhãn PIM trùng mục tiêu cho hai biến thể kết hợp; ngưỡng từng mục tiêu chỉ chọn từ calibration. Các biến thể DINOv2 đơn lẻ không có điều kiện PIM này. So với cổng gốc cùng giao thức, biến thể được chọn tăng **9 ROI đúng** (46,35% → 47,59%), giảm **8 trường hợp ID khác** (24 → 16); chưa có kiểm định độc lập để kết luận cải thiện khái quát.

| ID mục tiêu | Cổng cũ: nhận đúng / ID lạ lọt | Ứng viên PIM × CLS: nhận đúng / ID lạ lọt |
|---:|---:|---:|
| 64 | 70/113 · 0 | 52/113 · 0 |
| 91 | 135/155 · 0 | 113/155 · 0 |
| 89 | 114/142 · 17 | 86/142 · 13 |
| 99 | 7/151 · 1 | 49/151 · 0 |
| 51 | 1/100 · 0 | 35/100 · 0 |
| 46 | 0/28 · 0 | 0/28 · 0 |
| 10 | 10/38 · 6 | 11/38 · 3 |

**Quyết định:** giữ PIM × CLS làm ứng viên nghiên cứu tiếp vì tổng độ phủ tăng và lỗi ID khác giảm. Cải thiện không đồng đều: 64/91/89 mất độ phủ, 46 vẫn không nhận được, 89/10 vẫn lọt ID khác. Không ghép chọn từng model cho từng ID theo phần đánh giá đã xem. Patch đơn lẻ chưa hơn CLS; chưa đủ bằng chứng thay pipeline replay hoặc bật `ACCEPTED`. Kết quả và kiểm tra cùng split: [results.json](../runs/recognition/reference_patches_cpu_20261028/results.json), [comparison.json](../runs/recognition/reference_patches_cpu_20261028/comparison.json).

**Khả năng chạy lại:** mạng so cặp có checkpoint lưu optimizer, cosine scheduler, epoch và RNG; kiểm thử dừng/resume trên CPU khớp chính xác với chạy liền mạch. Trích xuất patch lưu cache nguyên tử từng batch, kiểm tra SHA ảnh/weights/cấu hình trước resume. Có 5/5 kiểm thử đạt, gồm cache cho manifest unknown phải cắt từ ảnh gốc. Lệnh, cache và giới hạn ở [RECOGNITION-SETUP.md](../RECOGNITION-SETUP.md). Chưa dùng 19 ảnh điện thoại để train hoặc đặt ngưỡng; chưa có phép đo xác minh danh tính cho năm tên thuốc thật.

## 5. Kiểm tra viên lỗi

Baseline PharmaVision train trên 380 ảnh, validation 60, test 200. ResNet-50 đóng băng được chọn theo validation; trên test đã mở, nó nhận 96/100 viên lỗi nhưng bỏ sót 4/100 và báo lỗi nhầm 56/100 viên bình thường. EfficientNetV2-S đóng băng cũng bỏ sót 4/100 và báo nhầm 62/100. Test đó không còn độc lập để chọn điều chỉnh mới.

Fine-tune hai block cuối EfficientNetV2-S trên CPU, không dùng test cũ để chọn. Best epoch **12** (dừng sớm ở epoch 18), ngưỡng 0,40: validation nhận **30/30** viên lỗi, báo nhầm **8/30** viên bình thường, F2 **94,94%**. Checkpoint lưu optimizer, scheduler và RNG; kiểm tra resume từ epoch 12 cho epoch 13–18 khớp metric, loss và learning rate của run gốc.

Đánh giá chuyển miền trên pillQC, giữ nguyên checkpoint/ngưỡng, chỉ dùng 43 ảnh `chip` và 149 ảnh `normal`: nhận **26/43** viên sứt, bỏ sót **17/43**, báo lỗi nhầm **2/149** viên bình thường; F2 **65,00%**. Không dùng pillQC để chỉnh ngưỡng. Kết quả cho thấy mô hình này chưa đủ tin cậy cho ảnh ngoài miền huấn luyện hoặc cơ cấu thật. Checkpoint nghiên cứu: [best.pt](../runs/defect/efficientnetv2s_finalblocks_cpu_20261027/best.pt); dự đoán từng ảnh: [predictions.csv](defect-pillqc-cross-domain-20261027/predictions.csv).

## 6. Pipeline chạy thử và an toàn dừng

[replay_ai_pipeline_cpu.py](../scripts/replay_ai_pipeline_cpu.py) dùng YOLOv7 thật trên CPU, sau đó ROI, PIM, verifier chẩn đoán, defect và [decision_simulator.py](../src/common/decision_simulator.py). Replay ba ảnh VAIPE validation và một frame trống giả lập:

| Đầu vào | Số viên YOLOv7 | Quyết định |
|---|---:|---|
| `VAIPE_P_306_0` | 1 | `WRONG_DRUG` — danh tính chưa được xác minh |
| `VAIPE_P_102_14` | 1 | `WRONG_DRUG` — danh tính chưa được xác minh |
| `VAIPE_P_1027_0` | 2 | `MULTIPLE_PILLS` |
| Frame trống giả lập | 0 | `EMPTY_FRAME` |

**0 lệnh thả, 0 tăng bộ đếm.** Thời gian toàn lượt 181–528 ms/ảnh trên laptop CPU cho bốn ảnh này, không gồm khởi tạo model; không phải benchmark Raspberry Pi/camera thật. Logic quyết định có **16/16 kiểm thử đạt**, nhưng chưa kiểm thử cơ cấu hoặc cảm biến. Output run: [events.jsonl](../runs/pipeline/validation_model_replay_with_empty_cpu_20261027/events.jsonl), [summary.json](../runs/pipeline/validation_model_replay_with_empty_cpu_20261027/summary.json), [run-manifest.json](../runs/pipeline/validation_model_replay_with_empty_cpu_20261027/run-manifest.json).

## 7. Việc cần làm tiếp và cách chạy lại

### Tra cứu tên thuốc trong tài liệu cuộc thi VAIPE (28/10/2026)

Đã đối chiếu năm tên trên ảnh pilot (`Haxium40`, `Pracetam800`, `betahistin24at`, `modom's`, `neuropyl800`) với [trang cuộc thi AIHUB](https://www.aihub.ml/competitions/230), [baseline chính thức](https://github.com/VAIPE-Challenge-2022/ai4vn-vaipe-baseline), [trang dữ liệu VinUni](https://smarthealth.vinuni.edu.vn/resources/), bài báo VAIPE và các repo đội thi công khai. Trang cuộc thi quy định output là `class_id` số, không công bố bảng `class_id → tên thuốc`; baseline cũng không nêu bảng này. Tìm kiếm từng tên kèm VAIPE không thấy nguồn nào xác nhận. JSON nhãn VAIPE đã tải tại `data/external/vaipepill2022/public_train/pill/label/` chỉ có tọa độ và `label` số; `pill_pres_map.json` chỉ nối file đơn với file ảnh viên.

**Kết luận cho cả năm tên: chưa xác định được có/không trong VAIPE từ tài liệu và metadata hiện có.** Không được hiểu kết quả tìm kiếm không thấy là thuốc vắng mặt. Bài báo và tài liệu về các biến thể VAIPE dùng phạm vi lớp khác nhau, nên không lấy danh sách tên ở hình minh họa của biến thể khác để gán ID cho tập cuộc thi 2022. Cần bảng ánh xạ có nguồn từ ban tổ chức hoặc đối chiếu có xác minh từ bao bì/lô và ảnh tham chiếu trước khi gán ID VAIPE cho ảnh chụp. Nhãn 107 vẫn là thuốc ngoài **đơn đang xét**, không phải danh tính thuốc lạ.

1. **Tiếp tục cải tiến thuật toán bằng dữ liệu hiện có:** lấy PIM × DINOv2 CLS làm ứng viên so sánh; thử tách nền ROI rồi học đặc trưng bề mặt với các cặp khó được khai thác chỉ từ train. Audit ảnh có/không có chữ khắc trước khi đầu tư nhánh OCR. Có thể đánh giá học từ ảnh mẫu/hai mặt trên benchmark công khai như ePillID; không cần chờ ảnh camera máy mới nghiên cứu tiếp. Các hướng này là việc tiếp theo, chưa được báo cáo là đã train hay đã cải thiện.
2. Từ 19 ảnh điện thoại pilot, bổ sung nhóm **viên vật lý, phiên chụp** và mã tham chiếu bao bì/lô; sau đó thu thêm ảnh từ **camera và buồng chụp của máy**, gồm thuốc đúng, thuốc sai gần giống, viên lỗi và nhiều góc/mặt khi có thể. [Mẫu manifest và quy tắc chia](../../data/captured/README.md) đã có; hiện chưa có ảnh từ camera máy.
3. Khóa trước tập đánh giá độc lập theo **viên vật lý, phiên chụp và ID thuốc lạ**. Đánh giá từng thuốc mục tiêu về nhận đúng, nhận nhầm thuốc khác, từ chối khi ảnh mờ/che khuất và lỗi chất lượng. Validation VAIPE đã xem nhiều lần chỉ còn dùng chẩn đoán.
4. Chỉ sau khi hai cổng danh tính và lỗi qua tiêu chí của hệ thống, tích hợp camera, động cơ, cảm biến xác nhận rơi; đo độ trễ và thử dừng trước khi thả trên Raspberry Pi/cơ cấu thật. Giữ `ACCEPTED` tự động tắt đến lúc đó.

**File chạy chính:** [pipeline replay](../scripts/replay_ai_pipeline_cpu.py), [logic quyết định](../src/common/decision_simulator.py). Lệnh phát lại mẫu, môi trường và giới hạn được ghi ở [PIPELINE-REPLAY-SETUP.md](../PIPELINE-REPLAY-SETUP.md). Hướng dẫn tái lập riêng: [YOLOv7](../DETECTOR-SETUP.md), [YOLO11s](../YOLO11-SETUP.md), [nhận diện](../RECOGNITION-SETUP.md), [kiểm tra lỗi](../DEFECT-SETUP.md). Nhật ký theo mạch *kết quả → lý do → thay đổi → quyết định* ở [NHAT-KY-LAM-VIEC-AI.md](NHAT-KY-LAM-VIEC-AI.md); đây là nhật ký, không phải báo cáo thứ hai cần đọc để nắm kết luận.
