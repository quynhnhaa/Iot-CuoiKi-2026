# Design: So sánh 3 model gọn–nhanh cho Recognizer và Defect (GPU)

**Date:** 2026-12-02  
**Branch:** `pipeline_v2`  
**Goal:** Tìm kiến trúc thay thế nhẹ và nhanh hơn cho Raspberry Pi 4 ở cả hai tầng Recognizer (so với `dinov2_small` 22,35M @ 336 px và `mobileclip2_s0` 11,68M @ 256 px) và Defect (so với `effnet_b2` 7,7M @ 256 px), giữ nguyên tính công bằng theo protocol hiện có của repo và **chưa ghi đè gói Pi 4 mặc định** trước khi có kết quả đối chiếu.

---

## 1. Tầng Recognizer

### 1.1. Ứng viên (từ `timm 1.0.30`)
1. `convnext_femto.d1_in1k` — 4,83M backbone, 224×224 (ConvNet hiện đại)
2. `mobilenetv4_hybrid_medium.e500_r224_in1k` — 9,79M backbone, 224×224 (MobileNet thế hệ mới có attention)
3. `efficientformerv2_s1.snap_dist_in1k` — 5,74M backbone, 224×224 (Hybrid ViT tối ưu độ trễ biên)

### 1.2. Kiến trúc & Protocol huấn luyện
- Kế thừa kiến trúc `SmallEncoderGeo`: `backbone(num_classes=0) → vis_proj(width→512, LayerNorm, GELU, Dropout 0.2)` ghép `geo_proj(6→64→64)` → `LayerNorm(576) + Dropout(0.25) + CosineClassifier(576, num_classes)`.
- **Giai đoạn 1 — VAIPE 11 lớp:**
  - Dữ liệu: `6.984` train / `2.524` validation ROI (`group_id` không rò rỉ), không mở test.
  - Tiền xử lý: `pad_to_square` giữ tỷ lệ + Resize `(224, 224)` bicubic + ImageNet mean/std, 4 paired augmentation views, seed `20261125`, 20 epoch, batch hiệu dụng 32 (`batch_size=16, accumulate=2`), AdamW (`backbone lr=3e-5`, `head lr=3e-4`), chọn `best.pt` theo validation macro F1.
  - Lưu tại `model/runs/recognition/lightweight_encoders_vaipe11_20261202/<encoder>/`.
- **Giai đoạn 2 — Fine-tune sang Captured 5 lớp:**
  - Khởi tạo từ `best.pt` VAIPE 11 lớp, thay `CosineClassifier(576, 5)`, train 6 epoch cố định trên 34 ảnh `normal` (repeat 12, balanced sampling, geo jitter 0.08).
  - Đánh giá hồi quy trên 30 frame lịch sử + đo PC CPU ONNX Runtime latency (batch=1) và kích thước ONNX FP32.
  - Lưu tại `model/runs/recognition/captured5_lightweight_20261202/<encoder>/`.

---

## 2. Tầng Defect

### 2.1. Ứng viên
1. `mobilenetv4_conv_small.e2400_r224_in1k` — 2,49M, 224×224
2. `convnext_atto.d2_in1k` — 3,37M, 224×224
3. `efficientnet_b0` — 4,01M, 224×224 (đã có trong `train_defect_student.py`)

### 2.2. Protocol huấn luyện & Đánh giá
- Mở rộng `model/scripts/train_defect_student.py` để hỗ trợ `mobilenetv4_conv_small` và `convnext_atto` qua `timm.create_model(..., pretrained=True, num_classes=2)`.
- Huấn luyện trên GPU với đúng cấu hình của `effb2_aug_nb25_s2_20261125` (chỉ đổi `--size 224 --batch-size 16`):
  - `--vaipe --epochs 25 --lr 3e-4 --size 224 --batch-size 16 --seed 2 --final --captured all --cap-repeat 4 --color-aug --neighbor-p 0.25 --synth-p 0.3 --crop-scale 0.8`.
- Xuất ONNX FP32 (opset 17, batch=1, `224×224`) ngay trong thư mục run tương ứng, đối chiếu parity PyTorch ↔ ONNX, rồi chấm giữ riêng ở ngưỡng `0.40` trên:
  - PharmaVision test (`200` ảnh)
  - pillQC `chip` vs `normal` (`192` ảnh)
  - VAIPE validation `normal` false alarm
  - PC CPU ONNX Runtime latency (ms/crop) và dung lượng file ONNX.

---

## 3. Tiêu chí nghiệm thu
- Unit tests cho script mới/sửa đổi (kiến trúc, forward, strict load, parity ONNX) đều pass.
- Toàn bộ run hoàn tất sạch trên GPU, không ghi đè bundle Pi 4 hiện tại (`model/runs/pi4/captured5_fp32/`).
- Tổng hợp bảng so sánh (tham số, dung lượng ONNX, PC CPU ms/crop, độ chính xác từng tập) vào báo cáo markdown trong `model/reports/`.
