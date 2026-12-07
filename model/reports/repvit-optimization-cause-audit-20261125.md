# Đối chứng tối ưu pretrained RepViT — 25/11/2026

Cùng baseline RepViT-M1.0+geometry, shared initialization, batch16, seed20261125, dữ liệu train6984/validation2524, sampler/augmentation/optimizer/headLR và20epoch. Không suy luận test, không thay gói Pi.

|Cấu hình|Epoch chọn|Train macro F1|Validation accuracy|Validation macro F1|
|---|---:|---:|---:|---:|
|baseline|15|98.50%|93.82%|88.89%|
|frozen_backbone|19|93.48%|87.12%|81.35%|
|low_backbone_lr|12|74.51%|75.95%|71.05%|

## Kết luận

- Đóng băng toàn bộ backbone và giữ BN eval không tốt hơn fine-tune gốc; pretrained ImageNet cố định cộng head hiện tại chưa đủ. Kiểm tra mọi tensor backbone, gồm bufferBN, xác nhận bất biến. Đây là can thiệp cả gradient và chế độBN, không tách riêng hai yếu tố.
- Giảm riêng LR backbone từ3e-4 xuống3e-5, giữ head1e-3 và BN train, cũng không cải thiện trong20epoch. Vì vậy chưa có bằng chứng cho cách sửa đơn giản “LR gốc quá cao, giảm10lần sẽ hồi phục”. Không loại trừ lịch dài hơn, warmup hoặc LR khác.
- Hai kết quả không chứng minh fine-tune không bao giờ làm hỏng đặc trưng, và không xác định nguyên nhân duy nhất của khoảng cách với DINO. Đây là kiểm tra hai cấu hình cụ thể, một seed, validation đã được xem nhiều lần.
- Đường dữ liệu/pretrained đã được kiểm tra; BN recalibration chỉ giúp baseline nhẹ và làm giảm ba student khác. Bằng chứng còn lại mạnh nhất là lỗi theo nhóm ảnh/cặp thuốc gần giống và khoảng cách train–validation. Nguyên nhân nền/ánh sáng/góc chụp vẫn chưa được chứng minh bằng can thiệp có mask kiểm tra.

## Bước còn thiếu để xác định nguyên nhân

Cần tạo và duyệt mask viên trên tập ảnh đại diện, đặc biệt nhóm lỗi và nhóm đúng cùng lớp; sau đó thay nền mà không đổi viên, so dự đoán theo cặp. Nếu dự đoán thay mạnh khi chỉ đổi nền, đó mới là bằng chứng trực tiếp của phụ thuộc nền. Không dùng crop giữa ảnh thay cho mask vì có thể làm mất viên/chữ. Phép này chưa thực hiện.

Hướng tối ưu tiếp theo chỉ nên chọn sau đối chứng này hoặc một thiết kế head/fusion được kiểm chứng riêng. Chưa chọn model mới, chưa khẳng định đạt vượt trội.

## Tái lập

[Kết quả](../runs/recognition/repvit_optimization_audit_20261125/comparison.json) · [Mãaudit](../runs/recognition/repvit_optimization_audit_20261125/audit.py) · [Hash đối chiếu](../runs/recognition/repvit_optimization_audit_20261125/provenance-check.json). Mãaudit dùng local adapter để gọi trainer nguyên vẹn; frozen subclass khóa backbone/BN; lowLR adapter chỉ sửa optimizergroup0. Nguồnteacher/base/sharedtemplate khớp hash mốc.
