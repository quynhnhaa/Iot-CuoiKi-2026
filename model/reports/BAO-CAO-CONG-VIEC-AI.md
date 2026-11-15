# Báo cáo công việc nhánh AI — máy đếm, kiểm tra viên lỗi và phát hiện viên lạ

*Cập nhật: 28/10/2026. Tổng hợp từ các báo cáo trong `model/reports/`, [nhật ký](NHAT-KY-LAM-VIEC-AI.md), [báo cáo tiến độ](BAO-CAO-TIEN-DO-AI.md) và các lần chạy trong `model/runs/`. Mọi con số lấy từ file kết quả đã lưu; chỗ nào là ước lượng bằng mắt đều được ghi rõ.*

---

## 1. Mục tiêu

Máy nhận **một mẫu viên chuẩn cho mỗi mẻ**, camera kiểm tra từng viên rồi đưa vào một trong ba ô ([đề tài](../../DeTai/de-tai-may-dem-va-loai-vien-loi-ai.md)):

| Kết quả | Ý nghĩa |
|---|---|
| `ACCEPTED` | đúng loại mẫu chuẩn và còn nguyên |
| `DEFECTIVE` | đúng loại nhưng sứt, nứt, vỡ nhìn thấy được |
| `WRONG_DRUG` | khác mẫu chuẩn, hoặc ảnh không đủ chắc chắn để quyết định |

Nguyên tắc an toàn: **không ép ảnh không rõ vào một ô**. Khi không chắc, máy dừng trước cửa thả (theo quyết định của nhóm, nhánh này trả `WRONG_DRUG`). Ngoài ba kết quả trên còn có `EMPTY_FRAME` (không có viên) và `MULTIPLE_PILLS` (nhiều viên hoặc viên bị tách mảnh); cả hai đều giữ máy lại.

Pipeline AI gồm bốn tầng ([kiến trúc](../KIEN-TRUC-HE-THONG-AI.md)):

```text
Ảnh camera → [1] Phát hiện viên + cắt ROI → [2] Nhận diện loại thuốc → [3] Open-set: đúng mẫu hay thuốc lạ → [4] Kiểm tra nguyên/lỗi → quyết định
```

Phạm vi báo cáo này: phần **AI** (dữ liệu, bốn tầng, mô phỏng quyết định). Phần cơ khí, cảm biến, motor/servo và ThingsBoard **chưa có code trong repo**, nên chưa có kết quả end-to-end.

---

## 2. Dữ liệu

Chưa có ảnh từ camera và buồng chụp của máy, nên nhóm dùng **hai bộ dữ liệu công khai** để dựng và đánh giá model, cộng 19 ảnh điện thoại tự chụp để thử.

| Bộ dữ liệu | Dùng cho | Quy mô | Ghi chú |
|---|---|---|---|
| [VAIPE Pill 2022](../../data/external/VAIPE-2022-SOURCE.md) | Phát hiện viên, nhận diện loại thuốc, thuốc lạ | 9.502 cặp ảnh/nhãn gốc, 107 ID thuốc | Ảnh chụp tự do (tay, bàn, nền khác nhau) |
| PharmaVision | Phân loại viên nguyên/lỗi (`normal`/`defective`) | 640 ảnh: train 380, validation 60, test 200, cân bằng hai lớp | Giữ nguyên split của tác giả |
| pillQC | Kiểm tra chuyển miền cho nhánh lỗi | 43 `chip`, 149 `normal`, 138 `dirt` | Một sản phẩm, một kiểu lỗi |
| Ảnh điện thoại tự chụp | Thử sơ bộ | 19 ảnh iPhone 13, 5 loại thuốc | Chưa có nhóm viên vật lý, chưa phải ảnh camera máy |

### 2.1. VAIPE: 7 loại thuốc được chọn để benchmark

Nhóm duyệt bảy ID cho vòng nhận diện đầu: **64, 91, 89, 99, 51, 46, 10**. Hai cặp **89/99** (viên thuôn trắng) và **51/46** (viên tròn sáng) được giữ lại cố ý vì rất dễ nhầm.

![Ảnh mẫu bảy ID VAIPE: mỗi hàng một ID, mỗi ảnh là ROI từ một nhóm chụp khác nhau](vaipe-demo-contact-sheet.jpg)

*Mỗi hàng là một ID (64 đen tròn, 91 hồng thuôn, 37, 89 và 99 trắng thuôn, 51 và 46 trắng tròn, 10 viên nhộng đỏ vàng). ID 89/99 trông gần giống nhau (nhận biết chủ yếu nhờ chữ in và rãnh); 46 chỉ có một ký tự "5" khắc nông. Hàng ID 37 là ID tham khảo, không thuộc bảy lớp.*

Phân bố bảy lớp (số box): 64 có 2.597, 91 có 1.344, 89 có 1.611, 99 có 880, 51 có 1.008, 46 có 507, 10 có 1.653.

**Làm sạch và chia tập:**
- Phát hiện **26 cặp lỗi** (1 JPEG bị cắt đuôi, 25 nhãn có box vượt kích thước ảnh sau EXIF), đã đối chiếu với bản Kaggle gốc. Loại **cả ảnh lẫn nhãn** của 26 cặp, còn **9.476 cặp** hợp lệ. Dữ liệu gốc không bị sửa.
- Chia theo **nhóm chụp** (70/15/15), không rò rỉ nhóm: train 6.633 ảnh / 21.103 box; validation 1.421 / 5.794; test 1.422 / 5.810.
- **Nhãn 107** là "thuốc ngoài đơn" phụ thuộc ngữ cảnh đơn thuốc, không phải một ngoại hình cố định. Nhóm phát hiện điều này ngày 27/10 và loại 107 khỏi mọi phép đo thuốc lạ (xem mục 5.3).

![Bốn ảnh VAIPE với box nhãn gốc chuyển sang định dạng YOLOv7 một lớp](vaipe-yolov7-label-preview.jpg)

*Nhãn chuyển sang một lớp `pill` để huấn luyện detector. Ảnh VAIPE có nhiều kiểu nền (giấy, lòng bàn tay, thảm đỏ) và viên chồng lên nhau.*

### 2.2. PharmaVision: viên nguyên và viên lỗi

![Mẫu PharmaVision: hàng trên là viên nguyên, hàng dưới là viên lỗi (sứt, nứt, vỡ, nát)](pharmavision-samples.jpg)

*Viên lỗi gồm nhiều dạng khác nhau (sứt mép, vết nứt mảnh, vỡ vụn). Bộ này gộp tất cả vào một lớp `defective` nên hệ thống chỉ kết luận "có lỗi", không phân loại từng kiểu lỗi.*

### 2.3. Ảnh điện thoại tự chụp (19 ảnh)

![19 ảnh iPhone 13 của 5 loại thuốc, nhãn lấy từ tên file](captured-pilot-sheet.jpg)

*Viên chỉ chiếm 1,2–6% khung hình. Nền thay đổi giữa giấy ô ly và mặt bàn gỗ. `betahistin24at_x_08/09` là viên vỡ thành hai mảnh.* Chi tiết ở mục 7.

---

## 3. Tầng 1 — Phát hiện viên (detector)

**Mục tiêu:** tìm mọi viên trong ảnh bằng một lớp `pill`, cắt ROI cho các tầng sau. Ưu tiên Recall vì bỏ sót viên thì tầng sau không xử lý được.

**Đã làm:** huấn luyện **YOLOv7** (30 epoch, 640 px, khởi tạo từ trọng số detection) và **DINO/ResNet-50** (12 epoch) làm mốc chất lượng. Xuất dự đoán của cả hai ra COCO JSON và chấm cùng `pycocotools` trên **1.422 ảnh / 5.810 box test**.

![Đường học của YOLOv7: loss giảm đều, mAP@0.5:0.95 validation tăng dần đến epoch 29](../runs/detector/yolov7_pill_baseline_20261025_v2/results.png)

| Model | COCO AP@0.5 | AP@0.75 | AP@0.5:0.95 | AR@0.5:0.95 |
|---|---:|---:|---:|---:|
| **YOLOv7** | 98,92% | 86,92% | **74,22%** | 80,13% |
| DINO/ResNet-50 | 98,68% | 84,48% | 71,47% | **81,70%** |

Ở ngưỡng score 0,25: YOLOv7 TP 5.791, FP 32, FN 19 (Precision 99,45%, Recall 99,67%, IoU trung vị 0,897).

![Overlay ROI dự đoán (đỏ) và nhãn gốc (xanh) trên ảnh validation](pill-roi-preview.jpg)

*Hộp dự đoán bám viên tốt; còn vài viên chồng lấn và vài hộp thừa.*

**Quyết định và lý do:** dùng **YOLOv7** tạo ROI. Chọn theo AP validation (76,76% so với 73,31% của DINO), test chỉ xác nhận xu hướng. YOLOv7 cũng xuất ít hộp hơn (khoảng 4,5 hộp/ảnh sau NMS, DINO xuất 300 ứng viên/ảnh nên AR cao hơn nhưng không phản ánh quyết định ở một ngưỡng) và nhanh (khoảng 5,2 ms/ảnh trên RTX 5060 Ti, batch 8). DINO giữ vai trò mốc.

**Lưu ý:** đây là chất lượng phát hiện trên ảnh VAIPE, chưa phải trên camera máy.

---

## 4. Tầng 2 — Nhận diện 7 loại thuốc (closed-set)

**Đã làm:** ghép hộp YOLOv7 với nhãn gốc (IoU ≥ 0,5), crop lề 10%, ra **9.590 ROI** (train 5.782, validation 1.943, test 1.865). Huấn luyện **FGVC-PIM với ResNet-50**, 20 epoch; checkpoint tốt nhất epoch 17 (macro F1 validation 97,72%).

![Contact sheet ROI nhận diện sau khi cắt bằng YOLOv7](recognition-roi-contact-sheet.jpg)

| Chỉ số trên 1.865 ROI test | Kết quả |
|---|---:|
| Macro F1 | **97,79%** |
| Accuracy | **97,75%** |

F1 từng ID: 64 là 99,88%; 91 là 99,25%; 89 là 95,03%; 99 là 93,99%; 51 là 98,88%; 46 là 97,53%; 10 là 100%. Nhầm chính: 30 ROI ID 89 bị đoán thành 99.

**Giới hạn:** đây là **closed-set** (luôn chọn một trong bảy lớp). Nó chưa nói được viên có phải thuốc lạ hay không, nên không đủ để cho viên vào `ACCEPTED`. Đó là lý do cần tầng 3.

---

## 5. Tầng 3 — Open-set: phân biệt đúng mẫu và thuốc lạ

Đây là **tầng khó nhất và chưa đạt**. Phần này ghi từng lần cải tiến theo thứ tự: *kết quả trước → lý do đổi → việc làm → kết quả*.

### 5.1. Chỉ số theo dõi

Với mỗi mục tiêu, cần cổng **nhận đúng nhiều viên đúng loại** và **không để thuốc lạ lọt**. Báo cáo bằng: tỷ lệ known nhận đúng, và số ROI thuốc lạ lọt, trên phần đánh giá gồm thuốc lạ thuộc ID chưa thấy khi chọn ngưỡng. Mục tiêu khảo sát: thuốc lạ lọt ≤ 1%.

### 5.2. Các lần cải tiến trên giao thức ban đầu (có nhãn 107 trong thuốc lạ)

| Bước | Vì sao làm | Việc làm | Kết quả → quyết định |
|---|---|---|---|
| ArcFace / SupCon trên PIM đóng băng, temperature scaling | Closed-set luôn ép thuốc lạ vào một lớp | Học embedding trên 5.782 ROI known, chọn ngưỡng trên validation (FAR ≤ 1%) | SupCon chọn; test nhận đúng known **16,35%**, lọt **19/3.927 (0,48%)**. Khoảng 84% viên đúng bị từ chối → không dùng |
| Xem ảnh lỗi | 38 ROI unknown lọt validation, nhiều điểm gần 1,0 | Học bộ từ chối từ ví dụ âm, ID âm train tách khỏi ID unknown validation | Known **25,03%**, lọt 2/1.710, nhưng bốn ID known bị loại hết → chưa đủ |
| Verifier theo ID | Một ngưỡng chung loại sạch ID 99/51/46/10 | Bảy đầu xác minh theo ID | Known **39,75%**, lọt 14/1.710; ID 46 và 10 vẫn 0 mẫu được nhận |
| Fine-tune PIM với ArcFace | Embedding chưa tách lớp gần giống | PIM ArcFace cân bằng, train lại verifier | Closed-set F1 tăng 97,72% → 97,88% nhưng lọt tăng 14 → 29 → **không chọn** |
| Audit ID 46 và 10 | Cần biết lỗi ở classifier hay ở cổng | Xem điểm từng mẫu | PIM đúng **28/28** ID 46 và **38/38** ID 10; cổng loại vì điểm thuốc lạ chồng lấn điểm viên đúng |
| Thêm đặc trưng màu | Thuốc lạ giống ID 10 về hình/màu | HSV/RGB ghép embedding PIM | Lọt 14 → 3 nhưng known 39,75% → 29,30%; ID 46/10 vẫn 0 → không chọn |
| kNN, đầu tám trạng thái, outlier exposure, ResNet layer4, DINOv2 | Thử khai thác feature theo cách khác (trên GPU) | Nhiều biến thể | Không vượt mốc theo tiêu chí tổng hợp; feature không gian layer4 là ứng viên tốt nhất: known **41,27%**, lọt 11/1.916 |

Các phép chia unknown theo nhóm ảnh vẫn có thể lặp lại **cùng ID thuốc lạ** ở hai phía, nên nhóm đổi sang chia unknown theo **ID không giao nhau** (1.917 calibration / 1.916 ID lạ chưa thấy).

### 5.3. Đính chính nhãn 107 và đánh giá lại (27/10)

**Lý do:** đọc thể lệ VAIPE và mã các đội thi cho thấy 107 phụ thuộc đơn thuốc (mã Pill Gates biến ID dự đoán thành 107 khi ID đó không có trong đơn). Nhánh open-set trước đó đã gộp 107 vào "thuốc lạ", làm sai tập âm và tỷ lệ lọt.

**Việc làm:** loại 6.458 ROI 107 ở train unknown và 1.005 ở validation unknown, đánh giá lại trên **727 ROI known và 1.414 ROI thuốc lạ thuộc ID chưa thấy**.

| Cổng | Known nhận đúng | Thuốc lạ lọt |
|---|---:|---:|
| Cổng gốc | 55,57% | 26 (1,84%) |
| Cổng đặc trưng không gian | 53,23% | 25 (1,77%) |

Cả hai vượt mục tiêu 1% → **không chọn cổng mới**. Các nhánh thử thêm trên CPU (bảy đầu tuyến tính theo thuốc mục tiêu, mở rộng tập âm 62 ID, xoay ảnh, bilinear, MLP) đều không vượt: MLP tăng known 337 → 368/727 nhưng thuốc lạ lọt 24 → 25; mở rộng tập âm lọt 46/1.916 (2,40%). ID 46 luôn 0/28.

Từ đây mọi số liệu "known nhận đúng / thuốc lạ lọt" tính theo **bảy tình huống mục tiêu** trên 727 ROI known và 1.414 ROI unknown (9.898 phép so); tổng lỗi không phải tỷ lệ lỗi của một mẻ.

### 5.4. Các cải tiến mới (27–28/10)

**(a) Điểm OOD hậu kiểm, không train (CPU).** *Lý do:* chưa thử các phương pháp phổ biến. *Việc làm:* MSP, energy, Mahalanobis, relative Mahalanobis, kNN, ViM trên đặc trưng PIM đóng băng ([báo cáo](recognition-posthoc-ood-cpu-20261027.md)).

| Điểm | Known nhận đúng | Thuốc lạ lọt |
|---|---:|---:|
| MSP / energy / ViM | 16–21% | 36–41 |
| Mahalanobis | 25,72% | 26 |
| kNN k=1 / k=10 | 8,25% / 12,79% | 7 / 11 |
| Mahalanobis so với tâm thuốc lạ train | 28,47% | **3** |

*Kết quả:* không vượt cổng gốc về độ phủ. Dòng cuối an toàn hơn rõ nhưng chỉ phủ tốt ID 91/89. Một lần chạy đầu cho 60,66% known / 27 lọt, nhưng **tập âm chứa cùng ID với phía đánh giá (rò rỉ)** nên bị loại.

**(b) DINOv2 phân loại toàn bộ ID (GPU).** *Lý do:* theo Vaze et al. 2022, bộ phân loại closed-set mạnh trên nhiều danh tính có thể cho điểm open-set tốt hơn. *Việc làm:* fine-tune DINOv2 ViT-S/14 với CosFace trên 7 ID mục tiêu cộng ID âm, 12 epoch ([báo cáo](recognition-fullid-dinov2-gpu-20261027.md)).

| Lần chạy | Known nhận đúng | Thuốc lạ lọt |
|---|---:|---:|
| Tập âm chứa ID dùng chọn ngưỡng | 93–97% | **127–224** |
| `--strict`: loại mọi ID validation khỏi tập âm | 48,56% | 32 |

*Kết quả:* closed-set 7 ID đạt **98,76%**. Lần 1 có ngưỡng bị lỏng vì các ID thuốc lạ dùng chỉnh ngưỡng đã được học làm âm; lần 2 (trung thực) không vượt cổng gốc. *Rút ra:* model tách tốt thuốc lạ **đã có trong train**, nhưng không tổng quát sang loại lạ hoàn toàn mới.

**(c) So khớp với ảnh mẫu thuốc mục tiêu (Codex, CPU, 28/10).** *Lý do:* thay vì ép dự đoán một trong bảy ID rồi mới xác minh, đối chiếu thẳng ảnh viên với ảnh mẫu của thuốc mục tiêu (hướng ePillID, DINOv2). *Việc làm:* mạng so cặp PIM + DINOv2, và so khớp DINOv2 giữ tỷ lệ ROI (letterbox).

| Phương pháp | Nhận đúng / 727 | Thuốc lạ lọt (gộp 7 mục tiêu) |
|---|---:|---:|
| Cổng PIM gốc (mốc) | 337 | 24 |
| Mạng so cặp, chọn bằng calibration | 283 | 40 |
| Cosine PIM + DINOv2 với ảnh mẫu | 190 | 16 |
| **PIM gốc × độ giống DINOv2 CLS** | **346** | **16** |
| PIM gốc × so patch cục bộ | 287 | 18 |

*Kết quả:* PIM × CLS hơn mốc **+9 viên đúng, −8 lỗi** — cải thiện nhỏ, không đồng đều (ID 64/91/89 mất độ phủ, ID 99/51 tăng, ID 46 vẫn 0/28).

**(d) Vùng giữa viên cho ID 46 (GPU, 28/10).** *Lý do:* audit cho thấy ID 46 là viên tròn sáng, ảnh mờ, nền và viền có thể làm loãng đặc trưng. *Việc làm:* đặc trưng DINOv2 ở ba cửa sổ giữa ROI (100%, 70%, 50%), ghép với cổng gốc.

| Cách chấm | Nhận đúng / 727 | Thuốc lạ lọt |
|---|---:|---:|
| Cổng gốc (mốc) | 337 | 24 |
| PIM × CLS cửa sổ 70% | 343 | 14 |
| **PIM × CLS đa cửa sổ (chọn bằng calibration)** | **352** | **20** |

*Kết quả:* hơn mốc +15 viên nhưng lọt nhiều hơn bản (c) (20 so với 16), nằm trong mức dao động của tập validation đã xem nhiều lần. **ID 46 vẫn 0/28 ở mọi biến thể** → giả thuyết "nền/viền làm loãng" không được ủng hộ.

### 5.4b. Thử các đề xuất trong `CAI-TIEN-PIPELINE-AI.md` (CPU, 28/10)

*Lý do:* file đề xuất nêu kNN + NNDR + EVT không cần train, thay cho verifier học. *Việc làm:* kNN trên DINOv2-S/14 (không có trọng số ViT-L trên máy), bank từ train-known và âm train-unknown (0 ID trùng validation unknown), ngưỡng chọn trên calibration bằng hai quy tắc (`zero` và EVT).

| Điểm (DINOv2 thuần) | Ngưỡng | Nhận đúng / 727 | Thuốc lạ lọt |
|---|---|---:|---:|
| Cổng gốc (mốc) | zero | 337 | 24 |
| NNDR có thêm âm | zero | 153 | **5** |
| NNDR theo known | zero | 155 | 9 |
| NNDR có thêm âm | EVT | 411 | 179 |

*Kết quả:* NNDR an toàn hơn (lọt 5–9) nhưng chỉ nhận khoảng một nửa số viên của cổng gốc. **Ngưỡng EVT không đạt 1% danh nghĩa trên ID chưa thấy** (lọt khoảng 1,8–3,3%) vì đuôi ước lượng trên ID calibration không chuyển sang ID mới. Không cấu hình nào thắng cổng gốc cả về độ phủ lẫn lỗi → không chọn.

**PatchCore làm cổng danh tính thuốc (T3, CPU, 28/10).** *Lý do:* file đề xuất đưa PatchCore vào T3: chỉ học viên đúng của thuốc mục tiêu, không cần ảnh thuốc lạ. *Việc làm:* mỗi thuốc có bank từ 100 ROI train, chấm bằng khoảng cách patch gần nhất.

| Cách chấm | Nhận đúng / 727 | Known khác lọt | Thuốc lạ lọt |
|---|---:|---:|---:|
| Cổng gốc (mốc) | 337 | 0 | 24 |
| PatchCore max / top-10 | 45 / 58 | 6 / 9 | 2 / 2 |

*Kết quả:* thuốc lạ lọt rất ít nhưng chỉ nhận khoảng 6–8% viên đúng và còn cho lọt 6–9 viên thuốc đã biết khác. ID 89 và 46 vẫn 0. Ảnh VAIPE của cùng một ID thay đổi mạnh theo nền, ánh sáng và góc nên khoảng cách patch không ổn định → không chọn.

### 5.5. Biểu đồ kết quả theo từng bước

**Cách đọc các biểu đồ phân tán:** trục ngang là tỷ lệ viên đúng được nhận (**càng sang phải càng tốt**); trục dọc là số trường hợp thuốc lạ lọt (**càng xuống dưới càng tốt**). Mỗi hình ghi rõ tập đánh giá và chính sách chấm. Không ghép các giai đoạn có mẫu số hoặc định nghĩa thuốc lạ khác nhau thành một đường tiến bộ duy nhất.

#### Giai đoạn đầu: trước khi sửa nhãn 107

![Đánh đổi giữa nhận đúng và thuốc lạ lọt của MLP, verifier, fine-tune PIM và thêm màu trước khi sửa nhãn 107](figures-step-results/04-open-set-historical.png)

**Biểu đồ cho biết:** trên validation giữ riêng **727 known / 1.710 unknown**, MLP chỉ cho lọt 2 ROI lạ nhưng nhận 25,03% viên đúng. Verifier theo ID nhận 39,75% nhưng lọt 14. Fine-tune PIM nâng tỷ lệ nhận đúng lên 42,78% nhưng lọt 29; thêm màu giảm lọt còn 3 và giảm tỷ lệ nhận đúng xuống 29,30%. SupCon ở lần thử sớm hơn nhận **16,35% known, lọt 19/3.927 unknown trên test** nên không đặt chung vào hình vì khác split và mẫu số.

**Rút ra:** các thay đổi có đánh đổi giữa độ phủ và lỗi lọt. Unknown ở giai đoạn này **còn nhãn 107**, vốn là nhãn “ngoài đơn” theo ngữ cảnh, nên các kết quả chỉ dùng để hiểu quá trình thử nghiệm, không kết luận khả năng từ chối ID lạ.

#### Đánh giá lại sau khi loại nhãn 107

![Đánh đổi giữa tỷ lệ nhận đúng và số ID lạ lọt sau khi bỏ nhãn 107, gồm cổng gốc, OOD hậu kiểm và DINOv2 strict](figures-step-results/05-open-set-corrected.png)

**Biểu đồ cho biết:** cùng phía đánh giá **727 known / 1.414 ROI thuộc ID lạ chưa dùng chọn ngưỡng**, cổng gốc nhận **404/727 = 55,57%**, lọt **26/1.414 = 1,84%**. Cổng đặc trưng không gian nhận 387/727, lọt 25. Mahalanobis so tâm âm train chỉ lọt 3 nhưng nhận 28,47%; kNN chỉ lọt 7 nhưng nhận 8,25%. DINOv2 `strict` nhận 48,56%, lọt 32; nó dùng chính sách chấm khác nên là đối chứng nghiên cứu.

**Rút ra:** giảm mạnh lỗi lạ thường đi kèm việc loại quá nhiều viên đúng. Cổng gốc và cổng không gian đều vượt mục tiêu khảo sát **1% thuốc lạ lọt**. Không có điểm OOD hậu kiểm nào thắng rõ cổng gốc trên cả hai trục.

#### Các phương án xác minh theo thuốc mục tiêu

![Đánh đổi giữa nhận viên đúng và ID lạ lọt cho các cổng theo thuốc mục tiêu, gồm MLP, mạng so cặp, PIM CLS, NNDR và PatchCore](figures-step-results/06-target-verification.png)

**Biểu đồ cho biết:** cổng theo mục tiêu gốc nhận **337/727** viên đúng, lọt **24 trường hợp**; MLP nhận 368 nhưng lọt 25. Mạng so cặp nhận 283 và lọt 40. PIM × DINOv2 CLS nhận **346**, lọt **16**; đa cửa sổ nhận 352, lọt 20. NNDR và PatchCore cho ít trường hợp lạ lọt hơn, nhưng chỉ nhận lần lượt **153** và **58** viên đúng trong các biến thể được vẽ.

**Rút ra:** PIM × CLS là cải thiện nhỏ so với **cổng gốc cùng chính sách** (+9 viên đúng, −8 trường hợp lạ lọt), chưa đủ để thay cổng vận hành. Số lỗi trong hình là tổng của **bảy tình huống thuốc mục tiêu trên cùng 1.414 ROI lạ**; nó không phải tỷ lệ lỗi của một mẻ máy chỉ chọn một thuốc. Validation đã được xem nhiều lần, nên cần tập mới để xác nhận. `ACCEPTED` tự động vẫn khóa.

Các phương án và con số không nằm trong ba hình (ArcFace/SupCon, đầu tám trạng thái, outlier exposure, tăng âm train, EVT, PatchCore max) được ghi đầy đủ ở mục 5.2–5.4b và trong [báo cáo diễn giải theo giai đoạn](BAO-CAO-DIEN-GIAI-KET-QUA-TUNG-BUOC.md). Các hình có thể tái tạo bằng [script vẽ](../scripts/plot_report_step_results.py).

### 5.6. Vì sao ID 46 khó: phân tích bằng ảnh

PIM phân loại đúng 28/28 ảnh ID 46, nhưng điểm xác minh của một số viên khác còn cao hơn: trên calibration, ID 7 đạt khoảng **0,849** trong khi ID 46 cao nhất chỉ **0,834**, nên không có ngưỡng nào vừa nhận ID 46 vừa chặn hết mẫu âm.

![Toàn bộ 51 ROI ID 46 trên validation, kèm điểm xác minh](id46-audit-20261028/id46-validation-all.jpg)

![24 ROI ID 46 từ các nhóm chụp khác nhau trong tập train](id46-audit-20261028/id46-train-examples.jpg)

Quan sát (**đếm bằng mắt, không phải phép đo tự động**):
- ID 46 là viên tròn dẹt có ký tự khắc nổi giống chữ "5", rất nông, cùng màu viên.
- Chỉ khoảng **12–14/51** ROI validation và **8–9/24** ROI train thấy được ký tự; còn lại mờ, quá nhỏ (nhiều ảnh dưới ~100 px), chói hoặc chụp nghiêng.
- **Màu của chính ID 46 thay đổi rất mạnh** (trắng, hồng, xám, cam, xanh nhạt) theo ánh sáng và cân bằng trắng. Điều này giải thích vì sao thêm đặc trưng màu làm giảm độ nhận đúng.

**Quyết định:** không làm nhánh OCR trên VAIPE (chỉ khoảng một phần tư đến một phần ba ảnh đọc được). Với máy thật, buồng chụp cần **đèn chiếu chếch** để làm nổi chữ khắc, độ phân giải đủ lớn và khoảng cách camera cố định.

### 5.7. Kết luận tầng 3

Sau hơn 20 hướng thử (kể cả kNN/NNDR/EVT), **không hướng nào vượt cổng gốc một cách đáng tin** (khoảng 55% viên đúng được nhận, thuốc lạ lọt khoảng 1,8%). Validation VAIPE đã được xem quá nhiều lần nên cải thiện thêm trên đó rất dễ chỉ là khớp riêng với tập này. **Cổng danh tính vẫn khóa, `ACCEPTED` tự động chưa bật.** Bài toán VAIPE (ảnh tự do, hàng chục loại thuốc lạ) khó hơn nhiều so với demo (hộp che sáng, một mẫu chuẩn, 1–2 loại viên lạ biết trước), nên số liệu VAIPE không phản ánh độ chính xác thật của máy.

---

## 6. Tầng 4 — Kiểm tra viên nguyên và viên lỗi

### 6.1. Baseline đóng băng (CPU)

*Lý do:* nhánh `normal/defective` đã có dữ liệu PharmaVision nhưng chưa có model. *Việc làm:* ResNet-50 và EfficientNetV2-S ImageNet đóng băng, học đầu logistic, chọn ngưỡng theo F2 lớp lỗi trên validation.

| Model | Split | Recall lỗi | Viên tốt báo nhầm |
|---|---|---:|---:|
| ResNet-50 (chọn) | Validation | 30/30 | 24/30 |
| ResNet-50 | Test | 96/100 | 56/100 |
| EfficientNetV2-S | Test | 96/100 | 62/100 |

*Kết quả:* bỏ sót 4/100 viên lỗi và báo nhầm hơn nửa viên tốt → chỉ là mốc nghiên cứu.

### 6.2. Fine-tune block cuối

*Lý do:* xem ảnh sai trên validation, nhiều viên tốt màu xanh/trắng bị đánh dấu lỗi. *Việc làm:* fine-tune block 6–7 và classifier của EfficientNetV2-S trên CPU, ảnh 224 px, ngưỡng cố định 0,40, **không đọc test**.

| Model | Recall lỗi | Viên tốt báo nhầm | F2 lỗi |
|---|---:|---:|---:|
| EfficientNetV2-S đóng băng | 29/30 | 19/30 | 86,31% |
| **EfficientNetV2-S fine-tune (epoch 12)** | **30/30** | **8/30** | **94,94%** |

*Kết quả:* giảm 11 lần báo nhầm và bắt thêm 1 viên lỗi, nhưng đây là cải thiện **trên validation chỉ 60 ảnh đã dùng chọn checkpoint**.

### 6.3. Kiểm tra chuyển miền sang pillQC

*Lý do:* validation quá nhỏ và chưa có ảnh buồng chụp thật. *Việc làm:* chạy nguyên checkpoint và ngưỡng 0,40 trên pillQC (43 viên sứt, 149 viên bình thường), không fine-tune.

![Ảnh pillQC: hai viên bình thường (đầu hàng 1) và 43 viên sứt kèm xác suất lỗi dự đoán](defect-pillqc-cross-domain-20261027/errors.jpg)

| Chỉ số pillQC | Kết quả |
|---|---:|
| Recall lỗi `chip` | **26/43 = 60,47%** |
| Viên sứt bị nhận thành bình thường | **17/43** |
| Viên bình thường bị báo lỗi | 2/149 |

*Kết quả:* Recall lỗi giảm mạnh so với validation PharmaVision. Nhiều viên sứt rõ vẫn bị dự đoán bình thường. **Mô hình lỗi chưa đáng tin trên miền ảnh mới**, giữ ở trạng thái nghiên cứu. Không hạ ngưỡng theo pillQC vì bộ này vừa dùng để đánh giá độc lập.

### 6.4. Thử các đề xuất trong `CAI-TIEN-PIPELINE-AI.md` cho nhánh lỗi (CPU, 28/10)

*Lý do:* mô hình lỗi chỉ bắt 26/43 viên sứt trên pillQC. File đề xuất nêu BN-TTA với 19 ảnh pilot và PatchCore. Ghi chú: AnomalyCLIP, WinCLIP và `anomalib` cần mã/trọng số chưa có trên máy nên không chạy; PatchCore được cài đặt gọn bằng ResNet-50 có sẵn.

| Cách làm | Bắt viên sứt | Viên tốt báo lỗi | AUROC |
|---|---:|---:|---:|
| EfficientNetV2-S (mốc) | 26/43 | 2/149 | 0,936 |
| BN-TTA từ 19 ảnh pilot (thay hẳn / pha 50:50) | 18/43 / 23/43 | 0/149 / 0/149 | 0,896 / 0,954 |
| BN-TTA từ chính pillQC | 39/43 | **34/149** | 0,908 |
| PatchCore, bank 190 viên tốt PharmaVision | 39/43 | **57/149** | 0,883 |
| **PatchCore, bank 50 viên tốt pillQC** | 35/43 | 5/74 | **0,972** (6 cách chia: 0,969–0,988) |

*Kết quả:* **BN-TTA không cải thiện** (19 ảnh điện thoại là miền khác pillQC). **PatchCore few-shot cùng miền tách tốt hơn** model có giám sát (AUROC 0,97+ ổn định qua 6 cách chia), nhưng ngưỡng từ 25 ảnh tốt rất bất ổn: số viên sứt bắt được dao động **16/43 đến 38/43**. So sánh không cùng điều kiện (PatchCore thấy 50 viên tốt cùng miền) và pillQC chỉ có một sản phẩm với vết sứt lớn. Hướng này phù hợp với demo (một sản phẩm, thiết lập chụp cố định) và đáng tiếp tục khi có ảnh camera máy, với nhiều ảnh viên tốt hơn để chọn ngưỡng.

**Ổn định ngưỡng PatchCore (CPU, 28/10).** *Lý do:* số viên sứt bắt được dao động 16/43–38/43 vì ngưỡng "max của 25 viên tốt". *Việc làm:* thử điểm top-10 patch, ngưỡng EVT và ngưỡng chọn bằng vết sứt nhân tạo, lặp 6 cách chia (không dùng viên sứt thật để chọn ngưỡng).

| Điểm / ngưỡng | Bắt viên sứt /43 (TB, min–max) | Viên tốt báo lỗi /74 (TB) |
|---|---:|---:|
| max / max của 25 viên tốt (mốc) | 29,8 (16–38) | 1,7 |
| top-10 / EVT | 27,7 (20–39) | 1,2 |
| **top-10 / vết sứt nhân tạo** | **38,2 (37–39)** | 3,7 |

*Kết quả:* vết sứt nhân tạo làm ngưỡng **ổn định** và tăng độ bắt lên khoảng 89%, đổi lại báo nhầm 5% viên tốt. EVT không giúp và top-10 chỉ cải thiện AUROC rất ít (0,978 → 0,980). Lưu ý vết nhân tạo giống vết sứt thật của pillQC nên có thể lạc quan; recall 89% chưa đạt mục tiêu 95%; chưa thử trên ảnh camera máy.

---

## 7. Thử trên 19 ảnh điện thoại tự chụp

Nhãn lấy từ tên file, một phiên chụp, chưa có nhóm viên vật lý, nên đây chỉ là **chẩn đoán**.

- **Detector:** ở ngưỡng 0,25 có 17 ảnh một hộp, 2 ảnh hai hộp. Hai ảnh `betahistin24at_x_08/09` là viên vỡ thành hai mảnh, detector đặt hộp lên từng mảnh; logic hiện tại sẽ dừng ở `MULTIPLE_PILLS`. Không phải độ chính xác detector vì chưa có nhãn box.
- **Kích thước:** viên chỉ chiếm 1,2–6% khung hình (trung vị 2,9%). Camera máy cần ở gần hơn hoặc zoom.
- **Tách loại** (so leave-one-out với 18 ảnh còn lại, cắt theo box YOLOv7):

| Cách so | Đúng | Sai ở đâu |
|---|---:|---|
| DINOv2 | 17/19 | Pracetam800 và neuropyl800 nhầm lẫn (cùng viên thuôn có rãnh, khác màu vàng/cam) |
| Màu + kích thước (HSV, RGB, diện tích box) | 16/19 | modom's ×2 và Pracetam800_x_03 nhầm với betahistin24at (đều là viên trắng/kem) |

Hai cách sai ở chỗ khác nhau (DINOv2 kém phân biệt màu, màu không tách được viên trắng), nên nên kết hợp. Không báo số khi ghép vì chỉ 19 ảnh sẽ khớp riêng tập này.

- **Cảnh báo dữ liệu:** ảnh `x` nhiều khi nằm trên nền khác ảnh `o` (nguy cơ model học nền thay vì lỗi); `Pracetam800_x_02` nhìn không thấy hư hỏng rõ; chưa ghi phiên chụp và viên vật lý.

Không dùng 19 ảnh này để huấn luyện, đặt ngưỡng hay báo độ chính xác máy.

---

## 8. Chạy thử pipeline trên CPU (replay)

*Mục tiêu:* kiểm tra thứ tự xử lý từ ảnh đến quyết định trước khi có camera. Bốn đầu vào: ba ảnh VAIPE validation và một frame trống giả lập; YOLOv7 chạy thật, sau đó ROI → PIM → verifier → defect → `decision_simulator`. Cổng danh tính **cố định đóng**.

| Ảnh | Hộp | Quyết định | Thời gian CPU |
|---|---:|---|---:|
| `VAIPE_P_306_0` | 1 | `WRONG_DRUG` (danh tính chưa xác minh) | 528 ms |
| `VAIPE_P_102_14` | 1 | `WRONG_DRUG` | 384 ms |
| `VAIPE_P_1027_0` | 2 | `MULTIPLE_PILLS` | 307 ms |
| Frame trống giả lập | 0 | `EMPTY_FRAME` | 181 ms |

**0 lệnh thả, 0 lần tăng bộ đếm** (kiểm tra từ `events.jsonl`), 16/16 kiểm thử luồng quyết định đạt. Thời gian là trên laptop CPU, không phải Raspberry Pi 4.

---

## 9. Tổng hợp trạng thái

| Hạng mục | Kết quả chính | Trạng thái |
|---|---|---|
| Dữ liệu VAIPE/PharmaVision | 9.476 cặp hợp lệ, split theo nhóm, không rò rỉ | ✅ Xong |
| Detector YOLOv7 | AP@0.5:0.95 test 74,22%, Recall 99,67% ở ngưỡng 0,25 | ✅ Đạt (trên VAIPE) |
| Nhận diện closed-set 7 lớp | Macro F1 test 97,79% | ✅ Đạt (closed-set) |
| Open-set `WRONG_DRUG` | Khoảng 55% viên đúng được nhận, thuốc lạ lọt khoảng 1,8%, ID 46 là 0/28 | ❌ Chưa đạt |
| Phát hiện lỗi | PharmaVision val 30/30; pillQC chỉ 26/43 | ❌ Chưa đủ vận hành |
| Replay pipeline CPU | 0 lệnh thả, logic đúng | ✅ Logic; chưa đo trên Pi |
| Ảnh camera máy | Chưa có (19 ảnh điện thoại chỉ để chẩn đoán) | ⏳ Điểm nghẽn chính |
| Cơ khí, cảm biến, ThingsBoard | Chưa có code trong repo | ⏳ Chưa làm |

### Điều rút ra

1. **Nhãn 107 là ngữ cảnh đơn thuốc, không phải một viên lạ.** Phát hiện này sửa lại toàn bộ cách đo thuốc lạ.
2. **Mọi hướng cải tiến open-set trên VAIPE đã chạm trần.** Những cải thiện nhỏ nằm trong dao động của tập validation đã xem nhiều lần. Các lần có kết quả "đẹp" (60,66% và 93–97% known nhận đúng) đều là **rò rỉ ID thuốc lạ giữa tập âm và tập đánh giá**, và đã bị loại.
3. **Model tách tốt thuốc lạ đã có trong train, không tổng quát sang loại mới.** Demo chỉ có 1–2 loại viên lạ biết trước, nên có thể đưa chính các viên đó vào làm lớp âm.
4. **Chi tiết nhỏ (chữ khắc, rãnh) cần ảnh rõ.** Màu thay đổi mạnh theo ánh sáng, nên buồng chụp cần ánh sáng cố định và đèn chiếu chếch.
5. **Không có ảnh camera máy thì không kết luận được độ chính xác thật.**

### Việc nên làm tiếp (theo ưu tiên)

1. **Chụp ảnh bằng camera và buồng chụp của máy:** nền và ánh sáng cố định, viên chiếm phần lớn khung hình, mỗi loại 50–100 ảnh gồm viên nguyên, sứt, vỡ và chính các viên lạ dùng trong demo; ghi phiên chụp, viên vật lý và nguồn đối chiếu theo [hướng dẫn](../../data/captured/README.md) và [kế hoạch đánh giá](recognition-camera-evaluation-plan.md).
2. Huấn luyện lại hoặc fine-tune bằng ảnh thật; ghép DINOv2 với đặc trưng màu và kích thước; thêm đối chứng không AI bằng OpenCV; đánh giá trên **phiên chụp tách riêng**.
3. Viết code điều khiển trên Pi (máy trạng thái, MQTT/ThingsBoard), đo độ trễ và thử dừng trước khi thả trên cơ cấu thật.
4. Chỉ bật `ACCEPTED` tự động sau khi cổng danh tính và cổng lỗi qua tiêu chí trên ảnh thật.

---

*Mọi kết quả trên VAIPE, PharmaVision và pillQC **không chứng minh độ chính xác trên thuốc thật hoặc trên máy thật**. ID VAIPE chỉ là nhãn hình ảnh, không xác nhận hoạt chất. Bản demo chỉ dùng viên mô phỏng, không dùng để cấp phát thuốc cho bệnh nhân.*
