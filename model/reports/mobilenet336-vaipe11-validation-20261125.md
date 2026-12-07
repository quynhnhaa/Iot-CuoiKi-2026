# MobileNet 336 so với 224 và DINOv2 — VAIPE11 validation

Ngày 25/11/2026. Thử nghiệm tăng ảnh student lên 336; hai arm CE và logit KD (alpha 0.5, T4), 20 epoch, cùng seed 20261125, khởi tạo ImageNet, sampler, optimizer và 4 paired augmentation views như lần 224. 6.984 ROI train và 2.524 ROI validation; các nhóm chụp không giao nhau. Chọn checkpoint theo validation macro F1. **Không chấm test trong lượt 336**.

|Model|Parameters|Epoch chọn|Validation accuracy|Validation macro F1|PC CPU median ms|
|---|---:|---:|---:|---:|---:|
|DINOv2 336|87,774,017|—|98.10%|96.10%|312.39|
|MobileNet 224 ce_only|3,968,881|15|95.96%|92.05%|6.05|
|MobileNet 224 distilled|3,968,881|16|95.80%|91.46%|5.79|
|MobileNet 336 ce_only|3,968,881|8|95.92%|92.55%|9.89|
|MobileNet 336 distilled|3,968,881|19|95.84%|91.64%|10.15|

## Các lớp khó

|Model|7 F1 / recall|46 F1 / recall|70 F1 / recall|
|---|---:|---:|---:|
|DINOv2 336|88.99% / 93.52%|87.04% / 92.16%|87.18% / 77.27%|
|MobileNet 224 ce_only|79.34% / 88.89%|78.57% / 86.27%|69.44% / 56.82%|
|MobileNet 224 distilled|79.34% / 88.89%|70.31% / 88.24%|71.43% / 56.82%|
|MobileNet 336 ce_only|82.20% / 89.81%|76.42% / 92.16%|77.33% / 65.91%|
|MobileNet 336 distilled|77.29% / 89.81%|76.92% / 88.24%|68.12% / 53.41%|

## Giao thức và giới hạn

- Student 336 nhận nguyên ảnh đã pad/bicubic 336, augmentation và normalize; student 224 downsample normalized tensor 336 bằng bilinear, không antialias. Chưa export ONNX; triển khai phải tái hiện đúng tiền xử lý.
- Validation đã được dùng nhiều lần cho phát triển; kết quả không phải phép kiểm chứng độc lập. Không diễn giải điểm validation thành chất lượng camera hoặc test.
- CPU là PyTorch FP32 forward-only trên PC, batch 1 / 4 threads, 5 warmup / 20 repetitions, không gồm đọc ảnh, preprocessing, loading, detector hay defect. Thời gian giữa lượt chạy có thể chịu ảnh hưởng tải máy. Chưa đo trên Pi 4.
- Bốn augmentation views cố định luân phiên; chỉ một seed. Cùng seed và cấu hình không bảo đảm tính toán GPU giống hệt từng bit giữa hai độ phân giải.
- Giữ nguyên gói captured5 Pi hiện tại. Chưa fine-tune 5 thuốc và chưa đề xuất thay model tự động.

## Kết quả gốc

- [comparison.json](../runs/recognition/mobilenet_vaipe11_336_20261125/comparison.json)
- [config.json](../runs/recognition/mobilenet_vaipe11_336_20261125/config.json)
- [Notebook](../notebooks/so-sanh-mobilenet-dinov2-vaipe11.ipynb)

## Nhận xét

CE 336 tăng 0,50 điểm phần trăm macro F1 so với CE 224, nhưng accuracy gần như không đổi (95,92% so với 95,96%). F1 lớp 7 tăng 2,86 điểm và lớp 70 tăng 7,89 điểm; lớp 46 giảm 2,15 điểm dù recall tăng. Vì vậy ảnh 336 có ích một phần, chưa giải quyết toàn bộ nhầm lẫn.

CE 336 vẫn thấp hơn DINOv2 khoảng 3,54 điểm macro F1; KD 336 thấp hơn CE 336 khoảng 0,91 điểm. Cấu hình logit KD hiện tại chưa mang lại lợi ích tổng thể. Không thể suy từ kết quả này rằng mọi cách distillation đều kém.

Ứng viên để tiếp tục nghiên cứu là CE 336, chưa đủ bằng chứng để thay teacher. Bước tiếp theo có thể thử distillation đặc trưng, chọn bằng validation, và cần dữ liệu đánh giá mới trước khi kết luận chất lượng triển khai. MobileNet 336 giữ 3.968.881 tham số; thời gian CPU PC tăng khoảng 1,63 lần so với CE 224 trong các lần đo này.
