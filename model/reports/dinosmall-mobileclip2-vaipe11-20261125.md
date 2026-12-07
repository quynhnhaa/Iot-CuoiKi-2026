# DINOv2-S/14 rồi MobileCLIP2-S0 + geometry — VAIPE11

Ứng viên theo yêu cầu người dùng, train lần lượt mỗi model 20 epoch. Train 6.984 / validation 2.524 ROI, tách group; geometry 6, seed 20261125, 4 augmentation view, sampler/classweights/smoothing như thí nghiệm trước. Không suy luận test/camera mới, không thay gói Pi.

## Hai cấu hình

- DINOv2-S/14 pretrained `timm/vit_small_patch14_dinov2.lvd142m`, input 336, pad/bicubic, normalize ImageNet, normalized CLS + mean/max patch→512, mở 6 blocks cuối + norm, geometry 6→64, cosine classifier 11.
- MobileCLIP2-S0 pretrained OpenCLIP `MobileCLIP2-S0/dfndr2b` từ `timm/MobileCLIP2-S0-OpenCLIP`, chỉ image encoder 512; native input 256/RGB0–1/bilinear, pad giữ tỷ lệ, không center crop. Finetune toàn image encoder; không text encoder trong model checkpoint. Projection512 vàgeometry 64 nhưheadcũ.
- Cả hai AdamW LR backbone 3e-5 / head 3e-4, decay .01, cosine 20 epoch, BF16 GPU. Microbatch 8 × accumulate 4, effective batch 32; weighted CE lấy trung bình từng microbatch, không giống weighted CE global chính xác; BN MobileCLIP thấy 8 mẫu. Không tương đương train batch 32, LR cũng khác MobileNet. Đây là candidate comparison, không phải ablation chỉ thay backbone.
- Chọn checkpoint bằng validation macro F1. Một seed / lịch fine-tune, validation đã dùng phát triển nhiều lần, cần held-out/camera mới và benchmark Pi trước quyết định triển khai.

## Chất lượng và kích thước

|Model|Parameters|Epoch chọn|Checkpoint MiB|Validation accuracy|Validation macro F1|Clean train macro F1|PC CPU median ms|
|---|---:|---:|---:|---:|---:|---:|---:|
|dinov2_base|87,774,017|—|—|98.10%|96.10%|—|—|
|mobilenet_ce336|3,968,881|8|15.33|95.92%|92.55%|—|9.89|
|dinov2_small|22,355,393|6|85.34|98.06%|95.70%|99.70%|201.27|
|mobileclip2_s0|11,683,009|15|45.04|97.39%|94.21%|99.79%|28.75|

## F1 / recall lớp khó

|Model|7|46|70|51|89|99|
|---|---:|---:|---:|---:|---:|---:|
|dinov2_base|88.99% / 93.52%|87.04% / 92.16%|87.18% / 77.27%|99.78% / 100.00%|97.60% / 97.86%|96.72% / 97.12%|
|mobilenet_ce336|82.20% / 89.81%|76.42% / 92.16%|77.33% / 65.91%|95.95% / 92.61%|94.79% / 94.92%|92.40% / 92.59%|
|dinov2_small|86.07% / 97.22%|92.16% / 92.16%|78.62% / 64.77%|99.78% / 100.00%|98.40% / 98.40%|97.96% / 98.77%|
|mobileclip2_s0|82.59% / 94.44%|87.62% / 90.20%|72.34% / 57.95%|99.57% / 99.57%|97.74% / 98.13%|96.91% / 96.71%|

## Thời gian và triển khai

CPU là PC PyTorch FP32 forward-only, batch 1 / 4 threads / 5 warmup / 20 repetitions, synthetic randn input (MobileCLIP timing không phải ảnh RGB thực). Không gồm loading/preprocess/detector/defect,không phải Pi 4; không suy ra tốc độ bằng parameter count. MobileCLIP graph chưa reparameterize/export/fuse.

Training provenance / initial checkpoint / hash được lưu theo encoder. DINOsmall dùng timm còn teacher Base dùng local torchhub; khác seed / lịch train, nên không quy mọi chênh lệch chất lượng thành size. Native MobileCLIP pad/no-centercrop là adaptation cho ROI thuốc, khác official shortest resize + center crop.

## Bằng chứng

- [Notebook](../notebooks/so-sanh-dinov2-small-mobileclip2-vaipe11.ipynb)
- [Comparison](../runs/recognition/dinosmall_mobileclip2_vaipe11_20261125/comparison.json)
- [Config](../runs/recognition/dinosmall_mobileclip2_vaipe11_20261125/config.json)
- [Script](../scripts/train_small_encoders_geo.py)
- [DINOv2 chính thức](https://github.com/facebookresearch/dinov2)
- [MobileCLIP2 chính thức](https://github.com/apple-aiml-research/ml-mobileclip)

## Kết luận lựa chọn

DINOv2-S là ứng viên nhỏ hơn có chất lượng tổng gần teacher nhất trong các model đã thử: macro F1 95,70%, kém Base khoảng 0,39 điểm và cao hơn MobileNet CE336 khoảng3,15điểm. Model tùy biến 22,36M tham số so Base 87,77M. Tuy vậy lớp 70 F1 giảm 87,18→78,62% và recall 77,27→64,77%; không tuyên bố tương đương teacher mọi lớp.

MobileCLIP2-S0 macro F1 94,21%, cao hơn MobileNet khoảng 1,66 điểm, model 11,68M tham số. Lớp 46 / cặp 89–99 tốt hơn MobileNet, nhưng lớp 70 F1 chỉ 72,34%, thấp hơn MobileNet 77,33%. Vì vậy không chọn chỉ theo tổng macro F1.

Đây là cải thiện có đo được trên validation đã dùng nhiều lần, chưa xác định nguyên nhân duy nhất: pretrained/kiến trúc/LR/microbatch/phạm vi fine-tune và preprocessing cùng khác giữa các cấu hình. Cần tập đánh giá mới và đo end-to-end trên Pi 4; chưa fine-tune captured5, chưa export/upload hay thay gói Pi. DINO-S nhẹ tham số không đồng nghĩa latency/RAM đạt yêu cầu Pi.

Đã cài `open_clip_torch==3.3.0`, `ftfy==6.3.1`, `regex==2026.11.24` vào .venv dự án để chạy MobileCLIP; torch/torchvision/timm hiện có được giữ nguyên.

Kiểm chứng cuối: **22 tests passed**, notebook thực thi thành công; cả hai best checkpoint strict-load, tham số và validation khớp JSON.
