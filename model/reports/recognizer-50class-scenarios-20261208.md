# So sánh 3 kịch bản tầng Recognizer trên VAIPE 50 lớp (2026-12-08)

**Mục tiêu:** đánh giá lại ba kịch bản nhận diện đã đề xuất trong `de-xuat-toi-uu-pi4-20261205.ipynb` (vốn đo trên VAIPE 11 lớp) khi huấn luyện và kiểm thử trên **50 lớp VAIPE**.

> Đây là số liệu phục vụ báo cáo. **Không** đưa các model này vào gói Pi 4 (`deploy/pi4`, `deploy/pi4_ncnn`, `runs/pi4` không bị thay đổi).

## 1. Thiết lập

| Mục                | Giá trị                                                                                                                                                |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dữ liệu           | `data/processed/vaipe/recognition/yolov7_50class/` — 50 lớp, train 11.860 / validation 4.360 / test 4.477 ảnh crop ROI (không trùng `group_id`) |
| Chọn checkpoint    | Epoch có **validation Macro F1** cao nhất; tập test chỉ đánh giá một lần sau khi train xong                                               |
| Thống kê geometry | Tính lại trên tập train 50 lớp (6 chiều)                                                                                                           |
| Tốc độ           | ONNX Runtime CPU FP32 trên PC, `threads=4`, batch 1, trung vị 30 lần. **Chưa đo trên Raspberry Pi 4 thật**                                |
| Phần cứng train   | NVIDIA RTX 5060 Ti, bf16                                                                                                                                 |

### 1.1. Hai lần chạy

| Lần chạy                                             | Cách train                                                                                                                                                         | Thư mục kết quả                                |
| ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------- |
| **A. Căn chỉnh theo gói Pi 4 (bảng chính)** | Gọi trực tiếp code train của gói Pi 4: `train_small_encoders_geo.train` (DINOv2-S) và `train_lightweight_encoders_geo.train_vaipe11` (ConvNeXt). 20 epoch | `model/runs/recognition/rec50_aligned_20261208/` |
| B. Tự viết (tham khảo)                              | `compare_recognizers_50class.py`, 12 epoch, tăng cường ngẫu nhiên                                                                                            | `model/runs/recognition/rec50_compare_20261208/` |

Chi tiết lần A (giống gói Pi 4, chỉ đổi dữ liệu sang 50 lớp):

| Model                  | Ảnh vào | Epoch | Batch              | LR backbone / head | Ghi chú                                                                                                   |
| ---------------------- | --------- | ----: | ------------------ | ------------------ | ---------------------------------------------------------------------------------------------------------- |
| `dinov2_small`       | 336       |    20 | 8 × tích lũy 4  | 3e-5 / 3e-4        | Mở khóa 6 block cuối; CLS + mean + max pooling; 4 "view" tăng cường cố định, nhiễu geometry 0,03 |
| `convnext_nano_288`  | 288       |    20 | 16 × tích lũy 2 | 1e-4 / 3e-4        | `convnext_nano.in12k_ft_in1k`                                                                            |
| `convnext_femto_336` | 336       |    20 | 16 × tích lũy 2 | 1e-4 / 3e-4        | `convnext_femto.d1_in1k`; dùng làm tầng 1 của cascade                                                |

Cả ba dùng cùng kiến trúc với model trong gói Pi 4 (đã đối chiếu tên và shape từng lớp; chỉ `classifier.weight` khác: 50 lớp thay vì 11 lớp), cùng đầu vào `image` + `geometry [1,6]`, đệm vuông, resize bicubic, chuẩn hóa ImageNet.

## 2. Kết quả chính (lần A, 20 epoch)

| Kịch bản                                                                       |          ms / viên |           ONNX (MiB) | Val Acc / F1    | **Test Acc / F1**   | Test Top-5 | Lỗi test (/4.477) | Lớp F1 ≥ 99% (test) |
| -------------------------------------------------------------------------------- | ------------------: | -------------------: | --------------- | ------------------------- | ---------: | -----------------: | --------------------: |
| **1.** `dinov2_small` (336)                                              |                76,9 |                 85,5 | 94,66% / 92,22% | **93,41% / 88,51%** |     98,15% |                295 |                    18 |
| **2.** `convnext_nano_288`                                               |                17,5 |                 58,5 | 94,43% / 90,12% | **92,58% / 86,57%** |     98,03% |                332 |                    12 |
| *(tầng 1)* `convnext_femto_336`                                             |                 9,6 |                 19,4 | 93,99% / 89,97% | 91,98% / 85,61%           |     97,83% |                359 |                    16 |
| **3.** Cascade `convnext_femto_336 → dinov2_small`, `p < 0,95` (mean) | **18,0** (TB) | 2 file (19,4 + 85,5) | 95,60% / 92,47% | **93,66% / 87,91%** |         — |                284 |                    — |

Cascade: model nhẹ chạy trước; chỉ khi `max_prob < gate` mới gọi thêm `dinov2_small` và lấy **trung bình xác suất** hai model. Thời gian trung bình = `ms(femto) + tỷ lệ gọi × ms(dinov2_small)`.

### 2.1. Cascade theo ngưỡng

| Ngưỡng `p` | Tỷ lệ gọi `dinov2_small` (test) | ms TB | Test Acc / F1 (mean) | Test Acc / F1 (replace) | Lỗi test (mean) |
| -------------: | -----------------------------------: | ----: | -------------------- | ----------------------- | ---------------: |
|           0,90 |                                7,48% |  15,4 | 93,34% / 87,55%      | 93,48% / 88,10%         |              298 |
| **0,95** |                               10,92% |  18,0 | 93,66% / 87,91%      | 93,79% / 88,33%         |              284 |
|           0,98 |                               25,44% |  29,2 | 93,77% / 88,03%      | 93,77% / 88,08%         |              279 |

(`replace`: thay hẳn dự đoán bằng của `dinov2_small` khi gọi tầng 2.)

## 3. Biểu đồ tổng hợp

![Test Acc, Macro F1 và tốc độ](figures-rec50-20261208/01-test-acc-f1-latency.png)

![Cascade theo ngưỡng](figures-rec50-20261208/03-cascade-gate.png)

## 4. Kết quả theo từng lớp

![F1 theo từng lớp trên tập test](figures-rec50-20261208/02-f1-per-class.png)

Các lớp khó nhất (F1 test thấp nhất, theo `dinov2_small`): **47** (8,7%), **60** (16,6%), **90** (50,0%), **1** (55,8%), **46** (56,1%), **70** (64,1%), **40** (66,7%), **67** (73,0%). Phần lớn thuộc các cụm song sinh đã nêu trong `recognition-50class-vaipe-benchmark-20261111.md` (ví dụ 46/47, 1/60, 89/90/99).

## 5. Các lớp bị nhầm với nhau và ma trận nhầm lẫn 50 lớp

### 5.1. Cặp lớp bị nhầm nhiều nhất

![Ma trận nhầm lẫn (chỉ phần lỗi)](figures-rec50-20261208/04-confusion-errors.png)

![10 cặp lớp bị nhầm nhiều nhất](figures-rec50-20261208/05-top-confused-pairs.png)

Số ảnh nhầm theo chiều **lớp thật → lớp đoán** (trong ngoặc: tỷ lệ trên số ảnh thật của lớp đó):

| Lớp thật → đoán          |   `dinov2_small` | `convnext_nano_288` | Cascade `p<0,95` |
| ----------------------------- | -----------------: | --------------------: | -----------------: |
| 99 → 89 (270 ảnh)           | **40** (15%) |                    — |                 — |
| 89 → 99 (395 ảnh)           |                 — |               15 (4%) |            17 (4%) |
| 70 → 7 (100 ảnh)            | **38** (38%) |              35 (35%) |           39 (39%) |
| 47 → 46 (30 ảnh)            |           21 (70%) |              21 (70%) |           22 (73%) |
| 46 → 7 (79 ảnh)             |           21 (27%) |              17 (22%) |           26 (33%) |
| 104 → 40 hoặc 95 (164 ảnh) |     20 → 40 (12%) |        29 → 95 (18%) |     19 → 95 (12%) |
| 67 → 64 (40 ảnh)            |           16 (40%) |              20 (50%) |           33 (82%) |
| 60 → 1 (18 ảnh)             |           15 (83%) |              15 (83%) |           15 (83%) |
| 93 → 43 (47 ảnh)            |                 — |              20 (43%) |                 — |

Nhận xét:

- Lỗi tập trung ở **các cụm đã dự đoán là khó**: viên tròn trắng/kem `{7, 46, 47, 70, 59}`, bộ ba thuôn trắng có rãnh `{89, 90, 99}`, cặp `1/60`, cặp softgel tối `64/67`.
- **Cặp 47→46, 60→1 sai gần như hoàn toàn ở cả 3 kịch bản** (70–83%) nên không phải do chọn model; có thể do hai lớp gần như giống hệt hoặc ít mẫu test (30 và 18 ảnh).
- **Cascade làm xấu cặp 67→64** (82% so với 40% của `dinov2_small`): model nhẹ tự tin sai nên không được chuyển sang tầng 2. Đây là hạn chế của cách cascade theo độ tin cậy.
- Cascade giảm nhầm 89↔99 mạnh (còn 22 so với 41 của `dinov2_small`), nhưng 99 → 89 của `dinov2_small` ở đây là hướng nhầm chính.
- Số liệu đầy đủ: `model/runs/recognition/rec50_aligned_20261208/top_confusions.json`.

### 5.2. Ma trận nhầm lẫn đầy đủ 50 lớp

Màu theo tỷ lệ trên số ảnh thật của từng lớp; số ghi trong ô là số ảnh (đỏ: ảnh bị nhầm, chỉ ghi khi ≥ 3). Ma trận số nguyên lưu ở `model/runs/recognition/rec50_aligned_20261208/confusion_*.npy` (hàng = lớp thật, cột = lớp dự đoán, thứ tự lớp theo `selected_classes`).

**`dinov2_small`**

![Ma trận nhầm lẫn dinov2_small](figures-rec50-20261208/06-confusion-matrix-dinov2_small.png)

**`convnext_nano_288`**

![Ma trận nhầm lẫn convnext_nano_288](figures-rec50-20261208/06-confusion-matrix-convnext_nano_288.png)

**Cascade `convnext_femto_336 → dinov2_small` (`p<0,95`)**

![Ma trận nhầm lẫn cascade](figures-rec50-20261208/06-confusion-matrix-cascade_p095.png)

## 6. Model nào tốt nhất, và từng model mạnh/yếu ở đâu

Không có model thắng tuyệt đối; lựa chọn phụ thuộc mục tiêu.

| Mục tiêu | Model tốt nhất | Số liệu |
|---|---|---|
| Macro F1 cao nhất (đều giữa các lớp, kể cả lớp hiếm) | `dinov2_small` | 88,51% F1; 18 lớp F1 ≥ 99% |
| Acc cao nhất, ít lỗi nhất | Cascade `p<0,95` | 93,66% Acc; 284 lỗi (`dinov2_small`: 295) |
| Nhanh nhất | `convnext_femto_336` | 9,6 ms; nhưng F1 chỉ 85,61% |
| **Cân bằng tốt nhất** | **Cascade `p<0,95`** | Nhanh hơn `dinov2_small` 4,3 lần (18,0 so với 76,9 ms), kém 0,6 điểm F1 |

### 6.1. Mạnh và yếu theo từng model

| Model | Mạnh ở | Yếu ở |
|---|---|---|
| `dinov2_small` | Lớp ít ảnh (dưới 50 ảnh test): 89,2% (cascade 85,8%, `convnext_nano` 82,6%). Hơn `convnext_nano` ở các lớp 93, 95, 6, 92 | Chậm nhất. Nhầm 99→89 (40 ảnh), 104→40 (20 ảnh). Khi độ tin cậy < 0,5 chỉ đúng 36%; khoảng 0,5–0,95 đúng 60%; ≥ 0,95 đúng 96,9% |
| `convnext_nano_288` | Lớp đông ảnh (từ 200 ảnh test): 97,4% (`dinov2_small` 96,2%). Hơn `dinov2_small` ở lớp 90 và 40 (khoảng +23 điểm F1) | Lớp hiếm (82,6%); lớp 93 (43% ảnh bị nhầm sang 43), 95, 6, 92. Nhiều lỗi nhất trong 3 kịch bản chính (332) |
| Cascade `p<0,95` | So với `dinov2_small`: thắng 20 lớp, hòa 16, thua 14. Hơn rõ ở lớp 90 (+17 điểm F1) và 40 (+14) | Lớp 67 (−43 điểm F1; 82% ảnh bị nhầm sang 64), 95 (−17), 80 (−9): model nhẹ tự tin sai nên không được chuyển lên tầng 2 |
| `convnext_femto_336` | Nhẹ và nhanh nhất (19 MiB, 9,6 ms) | F1 thấp nhất (85,61%); chỉ nên làm tầng 1 của cascade |

### 6.2. Lưu ý khi diễn giải

- Mỗi cấu hình chỉ train một seed; chênh lệch dưới khoảng 0,5 điểm Acc (ví dụ cascade 93,66% so với `dinov2_small` 93,41%) chưa đủ chắc để kết luận.
- So sánh theo từng lớp dựa trên số ảnh test ít (ví dụ lớp 47: 30 ảnh, lớp 60: 18 ảnh) nên dao động lớn.
- Tốc độ đo trên CPU PC, chưa đo trên Raspberry Pi 4.

## 7. Nhận xét tổng hợp

1. **Độ chính xác giảm rõ so với 11 lớp.** Ở VAIPE 11 lớp, các model này đạt khoảng 97–98% Acc; ở 50 lớp chỉ còn khoảng 92–93% (test) và Macro F1 86–89%, do có nhiều cặp thuốc song sinh về màu và hình dạng.
2. **Cascade `p < 0,95` gần bằng `dinov2_small` nhưng nhanh hơn nhiều.** Ít hơn 11 lỗi (284 so với 295) và nhanh hơn khoảng 4,3 lần (18,0 so với 76,9 ms), nhưng Macro F1 thấp hơn 0,6 điểm (87,91% so với 88,51%). Không thể nói là vượt hẳn; ở 11 lớp thì cascade vượt `dinov2_small`.
3. **`convnext_nano_288`** kém `dinov2_small` khoảng 0,8 điểm Acc và 1,9 điểm F1 (test) nhưng nhanh hơn khoảng 4,4 lần.
4. **Lần A tốt hơn lần B** khoảng 0,3–0,6 điểm Acc và 0,5–1,6 điểm F1, chủ yếu do 20 epoch thay vì 12 epoch.
5. **Dùng số test để kết luận.** Epoch được chọn theo validation nên số validation hơi lạc quan.

## 8. Kết quả 5 lớp tự chụp (captured5) — model của gói Pi 4, không phải model 50 lớp

Các số này lấy từ các lần train có sẵn (VAIPE 11 lớp, sau đó thích nghi trên 5 thuốc tự chụp), **không** phải kết quả của lần train 50 lớp ở trên (5 thuốc tự chụp không nằm trong 50 lớp VAIPE nên model 50 lớp không dùng được cho tập này).

| Model                  | Ảnh vào | Train clean (34 crop) | 30 khung lịch sử (Acc / F1) | ms / viên | ONNX (MiB) |
| ---------------------- | --------: | --------------------- | ----------------------------- | ---------: | ---------: |
| `dinov2_small`       |       336 | 100%                  | 30/30 (100%)                  |      62,86 |       85,4 |
| `convnext_nano_288`  |       288 | 100%                  | 30/30 (100% / 100%)           |      20,97 |       58,4 |
| `convnext_femto_336` |       336 | 100%                  | 30/30 (100% / 100%)           |       9,94 |       19,3 |

Tập 5 lớp chỉ có 30 khung kiểm thử nên **đã bão hòa ở 100%**, không phân biệt được các model; vì vậy không vẽ biểu đồ riêng cho phần này.

## 9. Kết quả tham khảo (lần B, tự viết, 12 epoch)

| Kịch bản                  | ms / viên | Val Acc / F1    | Test Acc / F1   | Test Top-5 | Lỗi test |
| --------------------------- | ---------: | --------------- | --------------- | ---------: | --------: |
| `dinov2_small`            |       78,3 | 94,08% / 91,63% | 92,85% / 86,96% |     99,06% |       320 |
| `convnext_nano_288`       |       20,4 | 94,20% / 90,20% | 92,03% / 86,18% |     98,21% |       357 |
| `convnext_femto_336`      |        9,5 | 94,08% / 89,86% | 91,49% / 84,76% |     98,46% |       381 |
| Cascade `p < 0,95` (mean) |  20,7 (TB) | 95,46% / 92,72% | 93,23% / 87,15% |         — |       303 |

## 10. Hạn chế

- Tốc độ đo trên CPU PC, không phải Pi 4. Số tuyệt đối có sai số theo tải máy (`dinov2_small` đo được 76,9 ms; notebook 2026-12-05 ghi 62,86 ms trên VAIPE 11 lớp); nên so **tỷ lệ** giữa các model hơn là số tuyệt đối.
- Mỗi cấu hình chỉ train **một seed**, chưa có khoảng tin cậy; chênh lệch dưới khoảng 0,5 điểm không nên coi là chắc chắn.
- Gói NCNN hiện ship `convnext_femto` ở **288 px**; ở đây dùng femto **336 px** theo đề xuất cascade trong notebook.
- Không có cột `Cap5 30f` và `Multipill` như bảng 11 lớp, vì hai tập đó chỉ có nhãn 5 thuốc tự chụp.
- Ngưỡng cascade chọn trên cùng tập validation dùng để chọn checkpoint; kết quả test không tham gia chọn ngưỡng.

## 11. Tái lập

```bash
HF_HUB_OFFLINE=1 .venv/bin/python model/scripts/compare_recognizers_50class_aligned.py \
  --out model/runs/recognition/rec50_aligned_20261208
```

Script: `model/scripts/compare_recognizers_50class_aligned.py` (lần A), `model/scripts/compare_recognizers_50class.py` (lần B và hàm tính chỉ số/cascade dùng chung). Số liệu gốc: `results.json` và `*_logits.npz` trong từng thư mục kết quả.
