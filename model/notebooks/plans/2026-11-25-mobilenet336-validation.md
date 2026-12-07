# MobileNetV3-Large 336 — VAIPE11

Thiết kế đã được người dùng duyệt qua yêu cầu “làm đi”: thử tăng ảnh MobileNet từ224 lên336 trước, đối chiếu validation với DINOv2 và MobileNet224. Không thay gói Pi.

- Giữ architecture, ImageNet initialization, seed20261125, 4 paired augmentation views, geometry, sampler, optimizer, batch32, 20 epochs như thí nghiệm224.
- Chạy hai arm CE và logit KD (alpha0.5,T4), chọn từng checkpoint bằng validation macroF1.
- Student336 nhận nguyên normalized teacher336 tensor; không interpolate224.
- Không chấm test trong thí nghiệm này. Validation đã dùng nhiều lần; kết quả là bằng chứng phát triển, chưa phải camera/Pi validation.
- Ghi per-class F1/recall, đặc biệt7/46/70, checkpoint, PC CPU forward latency.
- Kiểm thử: input336 trùng pixel/geometry teacher, giữ regression224; xác minh histories20 và confusion matrix2524.
- Kết quả lưu `model/runs/recognition/mobilenet_vaipe11_336_20261125`; cập nhật notebook so sánh và nhật ký sau chạy.

Hoàn tất: 2 arm × 20 epochs; CE best epoch8, KD best epoch19; 7tests pass; comparison.json xác minh đúng2524validation/không test. Notebook, báo cáo và nhật ký cập nhật.
