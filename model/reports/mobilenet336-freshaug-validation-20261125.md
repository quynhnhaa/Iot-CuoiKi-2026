# MobileNet CE 336: augmentation mới mỗi epoch

Ngày 25/11/2026. Phép đối chứng dùng nguyên trainer đã kiểm thử: chỉ thay lịch bốn view luân phiên bằng 20 view cho 20 epoch. Cùng ImageNet initialization, seed 20261125, sampler, class weights, LR/scheduler/optimizer, batch 32, ảnh 336 và geometry jitter 0,03. Mỗi row có một augmentation xác định theo seed/epoch; lấy lặp cùng row trong một epoch vẫn cùng view. Không thay biên độ augmentation. Không có logit/feature distillation trong lượt này.

6.984 ROI train / 2.524 validation, tách nhóm. Checkpoint chọn bằng validation macro F1; **không suy luận test**. Bốn epoch đầu khớp chính xác loss/accuracy/macro F1 của baseline; source và split hash đã đối chiếu trước khi chạy.

|Model|Epoch chọn|Validation accuracy|Validation macro F1|PC CPU median ms|
|---|---:|---:|---:|---:|
|dinov2_teacher|—|98.10%|96.10%|—|
|ce_4 views|8|95.92%|92.55%|9.89|
|ce_freshaug|6|96.24%|92.23%|10.16|

## Lớp dễ nhầm

|Model|7 F1|46 F1|70 F1|51 F1|89 F1|99 F1|
|---|---:|---:|---:|---:|---:|---:|
|dinov2_teacher|88.99%|87.04%|87.18%|99.78%|97.60%|96.72%|
|ce_4 views|82.20%|76.42%|77.33%|95.95%|94.79%|92.40%|
|ce_freshaug|81.63%|77.19%|69.12%|96.26%|96.34%|95.39%|

## Train và validation

|Model|Clean train accuracy|Clean train macro F1|Validation macro F1|
|---|---:|---:|---:|
|CE 336 4 view|99.64%|99.53%|92.55%|
|CE 336 augmentation mới|99.41%|98.91%|92.23%|

## Diễn giải

Chênh lệch macro F1 validation so baseline: **-0.32 điểm phần trăm**. Đây là một seed và validation đã dùng nhiều lần cho phát triển; không đủ suy ra chất lượng camera mới hoặc hiệu quả chung của mọi augmentation. Bốn view cũ đã có tác dụng tăng cường ảnh, thay 20 view chỉ thử tăng độ đa dạng, không thử regularization/augmentation mạnh hơn.

CPU là PyTorch FP32 forward-only trên PC, batch 1 / 4 threads, 5 warmup / 20 repetitions; không gồm loading/preprocessing/detector/defect, không phải Pi 4. Hai bản CE có cùng kiến trúc 3.968.881 tham số nên khác biệt timing giữa lượt đo có thể do tải máy. Không export ONNX, không đổi gói Pi hay captured5. Feature distillation là phép thử riêng, chưa thực hiện trong lượt này.

## Kết quả tái lập

- [Config](../runs/recognition/mobilenet_vaipe11_336_freshaug_20261125/config.json)
- [Comparison](../runs/recognition/mobilenet_vaipe11_336_freshaug_20261125/comparison.json)
- [History](../runs/recognition/mobilenet_vaipe11_336_freshaug_20261125/ce_freshaug/history.json)
- [Launcher](../runs/recognition/mobilenet_vaipe11_336_freshaug_20261125/run_experiment.py): chạy từ root, cần đổi biến out sang thư mục mới nếu chạy lại.

## Quyết định sau phép đối chứng

Augmentation mới mỗi epoch không cải thiện macro F1 trong lượt này: 92,23% so 92,55%. Lớp 89/99 tốt lên, nhưng lớp 70 F1 giảm 77,33→69,12%. Vì vậy chưa chọn checkpoint mới; kết quả không xác nhận giả thuyết chỉ tăng số view sẽ khắc phục khoảng cách chất lượng. Clean train F1 giảm 99,53→98,91%, khoảng cách train/validation vẫn lớn. Không suy ra augmentation mới luôn kém từ một seed.

Bước kế tiếp thực hiện riêng feature distillation trên cấu hình CE 3364 view gốc để tránh trộn hai thay đổi. Xem kế hoạch `model/notebooks/plans/2026-11-25-mobilenet336-feature-distillation.md`.
