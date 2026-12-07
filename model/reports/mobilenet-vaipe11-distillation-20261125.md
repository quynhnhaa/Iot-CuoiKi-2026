# MobileNetV3-Large học VAIPE 11 lớp và so sánh DINOv2

Ngày thực hiện: 25/11/2026.

**Kết quả:** MobileNet CE-only đạt cùng accuracy test với DINOv2 nhưng macro F1 thấp hơn, đặc biệt ở ID 7/46/70. Distillation logits với T=4, alpha=0.5 trong lượt này không cải thiện kết quả tổng so với CE-only. Chưa thay model của gói Pi và chưa thích nghi captured5.

## Dữ liệu và giao thức

- Train: **6.984 ROI**, 539 nhóm; validation: **2.524 ROI**, 134 nhóm; test: **2.439 ROI**, 141 nhóm. Không trùng group ID giữa các split; kiểm tra độc lập thêm image ID và source path không trùng.
- Train/validation giữ đúng CSV 11 lớp của teacher. Test lấy 11 lớp tương ứng từ export ROI test 50 lớp, cùng ROI và geometry cho cả ba model. Đây là benchmark lịch sử đã dùng nghiên cứu, không phải test camera mới.
- Teacher: `dinov2_scale_aware_11class_v3/best.pt`, đóng băng. MobileNet dùng pretrained ImageNet, mean/max pooling, projection thị giác 512 chiều, nhánh hình học 6→64 và cosine classifier; hai student cùng khởi tạo.
- Hai student cùng 20 epoch, seed 20261125, sampler cân bằng nhẹ, CE có class weights/label smoothing, AdamW và cosine LR. Checkpoint chọn bằng macro F1 validation. Chỉ chấm test sau khi chọn xong cả hai student.
- KD = 0.5 × CE + 0.5 × T² × KL(teacher || student), T=4. Teacher logits cache theo bốn view augment cố định, quay vòng giữa các epoch; ảnh và geometry của teacher/student khớp nhau. Teacher không chạy hoặc cập nhật trong lúc student học.
- Teacher ảnh 336; student dùng cùng ảnh 336 đã augment/normalize rồi bilinear xuống 224, không antialias. Cần giữ chính xác preprocessing này khi export/deploy; không tự dùng trực tiếp transform PIL224 hoặc transform DINO336 của gói hiện tại.
- So sánh trực tiếp **không TTA**. Đây là một seed/cấu hình KD, chưa phải tìm kiếm tối ưu hoặc bằng chứng distillation luôn tốt/xấu.

## Kết quả

| Model | Tham số | Checkpoint MiB | Epoch chọn | Val accuracy | Val macro F1 | Test accuracy | Test macro F1 | PC CPU median ms/ROI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DINOv2 teacher | 87,774,017 | 334.89 | teacher có sẵn | 98.10% | 96.10% | 95.12% | 92.49% | 312.39 |
| MobileNet CE | 3,968,881 | 15.33 | 15 | 95.96% | 92.05% | 95.12% | 91.04% | 6.05 |
| MobileNet CE + KD | 3,968,881 | 15.33 | 16 | 95.80% | 91.46% | 94.34% | 90.52% | 5.79 |

**Thời gian trên PC CPU, không phải Pi 4:** PyTorch FP32 forward, batch 1, 4 threads, warm-up 5 lần và đo 20 lần với input synthetic theo đúng shape. Không gồm đọc ảnh, tiền xử lý, nạp model, detector hoặc defect. Máy vẫn chia sẻ tài nguyên với các tác vụ khác. Hai student cùng kiến trúc; chênh lệch thời gian CE/KD không phải bằng chứng KD làm graph nhanh hơn.

MobileNet giảm tham số **22.12 lần**. Cả teacher và CE đúng **2.320/2.439** ROI; KD đúng **2.301/2.439**. Cùng accuracy không có nghĩa cùng lỗi hoặc cùng chất lượng từng lớp.

![Test quality](figures-mobilenet-vaipe11-20261125/test-quality.png)

## F1 từng lớp trên test

| ID | Số ROI test | DINOv2 | MobileNet CE | MobileNet KD |
|---|---:|---:|---:|---:|
| 64 | 413 | 99.88% | 100.00% | 100.00% |
| 91 | 199 | 99.49% | 99.75% | 99.50% |
| 89 | 395 | 93.81% | 97.00% | 94.44% |
| 99 | 270 | 92.15% | 96.05% | 92.47% |
| 51 | 181 | 99.17% | 99.16% | 99.17% |
| 46 | 79 | 75.34% | 72.60% | 66.22% |
| 10 | 328 | 99.39% | 99.54% | 100.00% |
| 2 | 110 | 98.21% | 99.10% | 100.00% |
| 7 | 144 | 82.53% | 74.64% | 73.96% |
| 43 | 220 | 100.00% | 100.00% | 100.00% |
| 70 | 100 | 77.38% | 63.58% | 70.00% |

## Nhận xét để giữ chất lượng

- CE-only tốt hơn teacher ở một số lớp như 89/99, nhưng kém ở 7/46/70; không chọn model chỉ bằng accuracy tổng. ID70 recall: teacher 65%, CE 48%, KD 56%.
- KD giúp ID70 so với CE, nhưng giảm các lớp khác, đặc biệt ID46; tổng accuracy/macro F1 vẫn thấp hơn CE trong cấu hình này. Chưa có bằng chứng để tự thay CE bằng KD.
- Student là ứng viên để thử tiếp vì nhẹ hơn nhiều; chưa đạt chất lượng ngang teacher trên mọi lớp. Gói Pi captured5 hiện tại được giữ nguyên.
- Bước tiếp có thể đối chứng student 336 và/hoặc distillation thêm đặc trưng, chọn bằng validation; cần một test mới nếu tiếp tục dùng kết quả test này để định hướng tối ưu. Trước triển khai 5 thuốc cần thích nghi captured5, đánh giá ảnh camera mới và đo thật trên Pi 4.

## Tệp và tái lập

- [Script train](../scripts/train_mobilenet_vaipe_distillation.py), [6 test thuật toán](../tests/test_mobilenet_distillation.py).
- [Notebook theo dõi/so sánh](../notebooks/so-sanh-mobilenet-dinov2-vaipe11.ipynb).
- [Kết quả JSON](../runs/recognition/mobilenet_vaipe11_distillation_20261125/comparison.json), [cấu hình và hash dữ liệu/teacher](../runs/recognition/mobilenet_vaipe11_distillation_20261125/config.json), [môi trường/hash mã train](../runs/recognition/mobilenet_vaipe11_distillation_20261125/environment.json).
- [Checkpoint CE](../runs/recognition/mobilenet_vaipe11_distillation_20261125/ce_only/best.pt), [checkpoint KD](../runs/recognition/mobilenet_vaipe11_distillation_20261125/distilled/best.pt); history.json trong mỗi thư mục lưu đủ 20 epoch.

Lượt CE khoảng 13,69 phút, KD khoảng 13,80 phút, chưa tính cache teacher và đánh giá. Không ngắt các tác vụ GPU khác trong quá trình chạy.
