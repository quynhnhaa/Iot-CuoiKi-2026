# MobileNet CE 336 + feature distillation từ DINOv2

Ngày 25/11/2026. Sau phép đối chứng augmentation chưa cải thiện, thử riêng feature distillation trên baseline CE 336 bốn view. Cùng khởi tạo ImageNet, seed 20261125, sampler/classweights/smoothing, optimizer/LR/scheduler, batch 32, geometry/jitter và 20 epoch. Không kết hợp thay đổi augmentation hay logitKD.

Target teacher là vector 512 chiều sau GELU của visual projection trước dropout, teacher đóng băng/eval. Cache bốn view theo đúng row/view, cùng pixel 336 với student. Adapter tuyến tính 512→512 không bias, khởi tạo identity, chỉ dùng khi train. Loss=weighted smoothed CE+0.5×mean(1−cosine(adapter(student_visual),teacher_visual)). Adapter học LR1e-3, decay0.01; không nằm trong checkpoint suy luận. Đây là một lựa chọn loss/weight/seed, không đại diện mọi phương pháp feature KD.

6.984 ROI train / 2.524 validation, tách nhóm; chọn best bằng validation macro F1, không suy luận test. Mã teacher/base trainer và split hash được xác minh.

|Model|Epoch chọn|Validation accuracy|Validation macro F1|PC CPU median ms|
|---|---:|---:|---:|---:|
|dinov2_teacher|—|98.10%|96.10%|—|
|ce_4 views|8|95.92%|92.55%|9.89|
|feature_distilled|17|95.68%|91.29%|8.04|

## F1 từng lớp

|Model|7|46|70|51|89|99|
|---|---:|---:|---:|---:|---:|---:|
|dinov2_teacher|88.99%|87.04%|87.18%|99.78%|97.60%|96.72%|
|ce_4 views|82.20%|76.42%|77.33%|95.95%|94.79%|92.40%|
|feature_distilled|78.86%|75.20%|66.17%|96.88%|95.15%|92.37%|

## Clean train và khoảng cách validation

CE 336 baseline: train accuracy=99.64%, train macro F1=99.53%. Feature KD: train accuracy=99.96%, train macro F1=99.95%.

Feature KD chênh lệch **-1.26 điểm phần trăm macro F1 validation** so CE 336. Loss feature epoch 1=0.1675, epoch 20=0.0058. Giảm loss feature không tự chứng minh nhận diện tốt hơn, cần xem chất lượng từng lớp.

## Giới hạn và triển khai

- Student suy luận giữ 3.968.881 tham số, adapter training-only 262.144 tham số được lưu riêng; không dùng adapter để suy luận. Chưa export ONNX hay thay gói Pi/captured5.
- CPU là PC PyTorch FP32 forward-only, batch 1 / 4 threads, 5 warmup / 20 repetitions; không gồm loading/preprocess/detector/defect. Không coi là tốc độ Pi 4; dao động timing giữa các bản cùng graph có thể do tải máy.
- Validation đã được xem nhiều lần để phát triển và chỉ có một seed. Chưa có kiểm chứng camera/held-out mới; không kết luận chất lượng triển khai hay mọi cấu hình feature KD từ lượt này.
- Đây là distillation vector thị giác sau projection, không phải spatial patch/token distillation hay nhận diện chữ OCR.

## Bằng chứng

- [Comparison](../runs/recognition/mobilenet_vaipe11_336_featurekd_20261125/comparison.json)
- [Config](../runs/recognition/mobilenet_vaipe11_336_featurekd_20261125/config.json)
- [History](../runs/recognition/mobilenet_vaipe11_336_featurekd_20261125/feature_distilled/history.json)
- [Script](../scripts/train_mobilenet_feature_distillation.py)
- [Notebook](../notebooks/so-sanh-mobilenet-dinov2-vaipe11.ipynb)

## Kết luận của lượt này

Không chọn feature KD thay CE 336: macro F1 giảm 1,26 điểm, đặc biệt F1 lớp 70 giảm 77,33→66,17%. Clean train rất cao (99,95%) cùng validation thấp hơn củng cố dấu hiệu tổng quát hóa chưa tốt; không thể kết luận chỉ do một thành phần kiến trúc. Feature loss nhỏ không bảo đảm chất lượng validation.

Kiểm tra target teacher trên train view 0: dùng một hướng trung bình chung cho mọi ảnh có cosine loss 0,3853, còn hướng trung bình theo đúng lớp có loss 0,0069; cosine giữa tâm lớp 7/70=0,2729,46/51=0,3538,89/99=0,3181. Target có thông tin phân lớp, không đơn thuần một hướng chung. Đây là chẩn đoán teacher trên train, không phải đánh giá student/camera, không chứng minh nguyên nhân của lỗi validation. Số liệu: `teacher_feature_diagnostic.json` trong run.

Sau hai phép thử, CE 336 bốn view vẫn là student tốt nhất theo validation. Cần ưu tiên thêm dữ liệu nhóm khó, kiểm chứng regularization có đối chứng hoặc backbone nhẹ khác; không tự động thay model và không khẳng định thử tiếp chắc chắn tăng chất lượng.
