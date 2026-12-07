# RepViT-M1.0 + geometry, nhiều tầng và attention chi tiết — VAIPE11

Ba cấu hình theo yêu cầu người dùng, mỗi bản 20 epoch. Backbone chính thức `repvit_m1_0.dist_450e_in1k` bỏ đầu ImageNet; ảnh 336 giữ tỷ lệ bằng pad/bicubic, cùng normalize và geometry 6 như mốc. Train 6.984 / validation 2.524 ROI, tách nhóm. Không suy luận test, không đổi model Pi/captured5.

## Thiết kế có kiểm soát

- Baseline: mean+max pooled final feature 448×11×11→512; geometry 6→64; fusion→cosine classifier 11.
- Multiscale: bổ sung mean+max của stride 8 (112×42×42) và stride 16 (224×21×21), linear từng tầng→512, cộng cùng final projection rồi chia sqrt3 trước LN/GELU/dropout.
- Detail: multiscale + spatial softmax attention trên stride 8, weighted pool 112→512; tổng bốn vector chia sqrt4. Attention học không phải hardcrop hay OCR, không bảo đảm nhìn đúng chữ khắc.
- Mỗi bản một lượt backbone/ảnh. Shared template lưu chung, tất cả common weights khởi tạo giống hệt. Cùng seed 20261125, batch 16, 4 view augmentation, sampler/classweights/labelsmoothing, LR backbone3e-4/head1e-3, AdamW decay .01 / cosine scheduler 20 epoch.
- MobileNet mốc dùng batch 32; so sánh giữa backbone vì vậy còn khác batch/BatchNorm/optimizer step count. Cấu hình RepViT chưa được chứng minh là lịch fine-tune tối ưu, không coi kết quả là giới hạn của kiến trúc.
- Chọn checkpoint riêng theo validation macro F1. Validation đã được dùng nhiều lần để phát triển, một seed; cần ảnh camera/held-out mới để kết luận cuối.

## Chất lượng checkpoint

|Model|Tham số graph train|Epoch chọn|Validation accuracy|Validation macro F1|Clean train macro F1|
|---|---:|---:|---:|---:|---:|
|dinov2_teacher|87,774,017|—|98.10%|96.10%|—|
|mobilenet_ce336|3,968,881|8|95.92%|92.55%|—|
|repvit_baseline|6,875,645|15|93.82%|88.89%|98.50%|
|repvit_multiscale|7,220,733|18|91.68%|86.50%|98.40%|
|repvit_detail|7,278,702|20|89.18%|82.56%|96.61%|

## F1 từng lớp khó

|Model|7|46|70|51|89|99|
|---|---:|---:|---:|---:|---:|---:|
|dinov2_teacher|88.99%|87.04%|87.18%|99.78%|97.60%|96.72%|
|mobilenet_ce336|82.20%|76.42%|77.33%|95.95%|94.79%|92.40%|
|repvit_baseline|77.25%|58.74%|70.92%|90.70%|92.86%|89.48%|
|repvit_multiscale|69.68%|53.59%|71.05%|91.08%|88.18%|79.83%|
|repvit_detail|62.44%|46.63%|56.52%|88.47%|84.20%|72.98%|

## Graph suy luận sau reparameterization

Dùng `backbone.fuse()` tại chỗ trên bản sao eval, không sửa checkpoint. Đối chiếu unfused FP32 với fused FP32 trên toàn bộ 2.524 validation ảnh. Các điểm chất lượng chính phía trên là evaluation mixed BF16 trên GPU; có thể khác nhẹ FP32. Không xuất ONNX hay upload.

|RepViT variant|Unfused PC median ms|Fused PC median ms|Fused params|Max abs logit diff FP32|Khác argmax FP32|Fused validation macro F1|
|---|---:|---:|---:|---:|---:|---:|
|baseline|26.14|38.77|6,833,953|7.84397e-05|0 /2524|89.04%|
|multiscale|28.63|25.24|7,179,041|3.29018e-05|0 /2524|86.56%|
|detail|30.27|26.91|7,237,010|3.40939e-05|0 /2524|82.49%|

CPU timing: PC PyTorch FP32 forward-only, batch 1 / 4 threads, 5 warmup / 20 repetitions, synthetic input 336; không gồm load/preprocess/detector/defect. Tải máy có thể dao động; **không phải số Pi 4**. Tham số train/unfused và fused khác vì hợp nhất BN / nhánh conv.

## Lỗi còn lại

- repvit_baseline: 99→89: 26, 51→46: 26, 70→7: 25, 89→99: 18, 7→46: 17.
- repvit_multiscale: 99→89: 59, 51→46: 29, 7→46: 28, 70→7: 28, 89→99: 25.
- repvit_detail: 99→89: 85, 7→46: 35, 70→7: 32, 51→46: 31, 89→99: 26.

## Nhánh chi tiết: cách xem bằng chứng

[Ảnh gốc và attention overlay](../runs/recognition/repvit_vaipe11_multiscale_detail_20261125/detail/attention-examples.jpg) chọn hai dòng validation đầu tiên của mỗi lớp 7/46/70/51/89/99. Không phải mẫu ngẫu nhiên, không phải bằng chứng nhân quả của dự đoán hay localization chữ. [Chi tiết lựa chọn và entropy](../runs/recognition/repvit_vaipe11_multiscale_detail_20261125/detail/attention-audit.json).

## Tệp kết quả

- [Notebook](../notebooks/so-sanh-repvit-da-tang-chi-tiet-vaipe11.ipynb)
- [Comparison](../runs/recognition/repvit_vaipe11_multiscale_detail_20261125/comparison.json)
- [Config và hash](../runs/recognition/repvit_vaipe11_multiscale_detail_20261125/config.json)
- [Fusion benchmark](../runs/recognition/repvit_vaipe11_multiscale_detail_20261125/fused-benchmark.json)
- [Mã train](../scripts/train_repvit_vaipe_experiments.py)

## Kết luận

Trong cấu hình 20 epoch đã thử, cả ba RepViT đều chưa vượt MobileNet CE336 hoặc DINOv2. Nhiều tầng và attention chi tiết giảm điểm so baseline, nên không chọn checkpoint mới để triển khai. Train macro F1 cao hơn validation cho thấy khoảng cách tổng quát hóa; bản detail cũng học train kém hơn và tốt nhất ở epoch20, vì vậy chưa thể kết luận kiến trúc vốn kém hoặc chỉ cần train thêm sẽ tốt hơn.

Ảnh attention đại diện có nhiều điểm tập trung ở mép/nền, chưa chứng minh nhánh này học chữ/rãnh cần thiết. Đây là quan sát hạn chế trên12ảnh, không phải định vị nhân quả. Pretrained đã được kiểm tra:699tensor ngoài đầuImageNet khớp chính xác shared initialization, không thiếu tensor. Xem `pretrained-provenance.json` trong run.

Các số thời gian phía trên đo khác thời điểm nên không dùng để khẳng định mức tăng tốc fusion. Đo bổ sung xen kẽ hai graph (đổi thứ tự mỗi lượt,20lượt/model) trên máy đang có tải chung:

|Variant|Unfused PC median ms|Fused PC median ms|
|---|---:|---:|
|baseline|54.08|47.53|
|multiscale|32.92|34.46|
|detail|30.65|25.73|

Kết quả dao động, đặc biệt baseline, nên chưa đủ xếp hạng latency hoặc dự đoán tốc độ Pi. [Toàn bộ mẫu đo xen kẽ](../runs/recognition/repvit_vaipe11_multiscale_detail_20261125/paired-latency.json). Không thay gói Pi, chưa đo trên phần cứng Pi4.
