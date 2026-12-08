# Captured5: thích nghi DINOv2-S và MobileCLIP2-S0 từ VAIPE11

Đã xác minh mã gốc của model đang trong gói Pi: `train_captured_5drugs_pipeline.py` dùng DINOv2 VAIPE11 (`dinov2_scale_aware_11class_v3/best.pt`), bỏ classifier 11, thay 5 lớp và train 34 ảnh normal. Hai model mới làm tương tự từ checkpoint VAIPE11 riêng, không khởi tạo lại backbone từ ngẫu nhiên.

## Nguồn và quy trình

- DINO-S source: `dinosmall_mobileclip2_vaipe11_20261125/dinov2_small/best.pt` (VAIPE validation macroF1 95,70%).
- MobileCLIP source: `dinosmall_mobileclip2_vaipe11_20261125/mobileclip2_s0/best.pt` (VAIPE validation macroF1 94,21%).
- Strict-load model 11 lớp rồi chỉ thay cosine classifier 576→5; mọi tensor khác trong captured initial được kiểm tra khớp bitwise source, ghi hash. Geometry mean/std giữ từ nguồn VAIPE11.
- Train chỉ 34 normal (13/4/7/7/3 theo thứ tự classes); loại 10 defective và toàn bộ test/video khỏi train. Mỗi ảnh lặp 12, balanced replacement sampling, randomflip/rotation 180 / color jitter, geo jitter 0,08, 6 epoch cố định, không dùng validation/test chọn checkpoint.
- LR backbone 2e-5 / head 5e-4, AdamW decay .01 / cosine, label smoothing .05, seed 20261125. Microbatch 8 × accum 2 hiệu dụng 16, khác BN so bản gốc batch 16.
- DINO-S mở 2 block cuối + norm, native 336 / normalize ImageNet. MobileCLIP mở stage cuối / final conv / image projection, native 256 / RGB 0–1; frozen BN giữ eval. Không thể hiểu “tương tự” thành hai kiến trúc có phạm vi fine-tune hoàn toàn giống nhau.
- Lưu **final.pt ở epoch 6 cố định**, không gọi là best validation. Train metrics không phải bằng chứng generalization.

## Kết quả

|Model|Parameters|Checkpoint MiB|Clean train accuracy|Historical frames đúng / đã phát hiện|Historical accuracy|Historical macro F1|PC forward ms|
|---|---:|---:|---:|---:|---:|---:|---:|
|dinov2_base|87,770,561|—|Không đo lại|30/30|100.00%|100.00%|247.46|
|dinov2_small|22,351,937|85.33|100.00%|30/30|100.00%|100.00%|70.28|
|mobileclip2_s0|11,679,553|45.03|100.00%|30/30|100.00%|100.00%|24.85|

### Số frame mỗi lớp

|Thuốc|Số frame|
|---|---:|
|0.pracetam800|11|
|1.haxium40|2|
|2.betahistin24at|8|
|3.neuropyl800|8|
|modom's|1|

## Cách đọc kết quả

- Cả 3 model nhận đúng 30/30 trên bộ frame lịch sử; không đủ chọn chất lượng model và không chứng minh 100% trên camera mới. Các frame lấy cùng một video và tương quan; nhãn đã được xem trước. Một số lớp ít frame nhưmodom's chỉ 1 frame.
- Chỉ chấm nhận diện tên thuốc, không đánh giá lại defect branch hoặc classcounts. YOLOv7 union tất cả box + 8% margin cho từng frame; không đại diện nhận diện từngmảnh trongruntime Pi nhiều đối tượng. Có thể có ảnh defective trongevaluation nhưng không train chúng.
- Cùng ROI cho cả 3 model, detector phát hiện 30/30 nên denominator là 30. Nếu detector bỏ sót, mã report accuracy trên detected frames và lưu misses riêng. ROI được lưu JPEG quality 100 / subsampling 0, không bit-identical với evaluator cũ crop trực tiếp; mốcDINO-B được chấm lại trên cùng ROI.
- CPU là PC PyTorch FP32 forward-only synthetic input, batch 1 / 4 threads / 5 warmup / 20 repetitions. Không gồm loading/preprocess/detector/defect, không phải Pi 4. Tải máy ảnh hưởng timing; Mobile graph chưa fuse/reparameterize.
- Chưa export ONNX, parity deploy, upload HF hay thay archive/runtime Pi. Detector và defect model giữ nguyên. Cần phiên camera mới tách riêng và benchmark Pi trước khi chọn triển khai.

## Checkpoint có thể sử dụng

- [DINOv2-S captured5 final.pt](../runs/recognition/captured5_small_encoders_20261125/dinov2_small/final.pt)
- [MobileCLIP2-S0 captured5 final.pt](../runs/recognition/captured5_small_encoders_20261125/mobileclip2_s0/final.pt)
- [Notebook](../notebooks/so-sanh-captured5-dinov2-small-mobileclip2.ipynb)
- [Comparison](../runs/recognition/captured5_small_encoders_20261125/comparison.json)
- [Config](../runs/recognition/captured5_small_encoders_20261125/config.json)
- [Nguồn/tensor/hash](../runs/recognition/captured5_small_encoders_20261125/additional-provenance.json)
- [Script](../scripts/train_captured_small_encoders.py)

Kiểm chứng cuối: **25 tests passed**, notebook captured5 thực thi thành công; cả hai checkpoint nạp strict, các tensor khởi tạo ngoài classifier khớp VAIPE11 tương ứng.
