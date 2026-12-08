# Đối chứng BatchNorm — 25/11/2026

Giữ nguyên mọi parameter; reset thống kê BN và chạy một lượt ảnh train sạch, phân phối tự nhiên, batch16, cumulative momentum. Dropout giữ eval, không gradient/optimizer. Chỉ chấm validation, không đọc ảnh test. Đây là một cách recalibration cụ thể, không chứng minh mọi cách xử lý BN đều tương đương.

|Model|Trước macro F1|Sau macro F1|Thay đổi điểm %|
|---|---:|---:|---:|
|mobilenet|92.55%|91.49%|-1.07|
|baseline|88.89%|89.94%|+1.05|
|multiscale|86.50%|85.23%|-1.27|
|detail|82.56%|80.76%|-1.81|

## Kết luận có bằng chứng

Recalibration giúp RepViT baseline khoảng1,05 điểm, nhưng vẫn kém MobileNet gốc92,55% và DINOv296,10%. Ba cấu hình khác giảm điểm. Vì vậy thống kê BN có tác động, nhưng chưa phải lời giải chung hoặc nguyên nhân duy nhất của khoảng cách chất lượng. Không chọn bản recalibrated để triển khai.

Can thiệp này thay phân phối thống kê từ train có augmentation/balanced sampler sang ảnh sạch/natural sampling, nên không tách riêng từng yếu tố. BN cumulative stats là trung bình theo batch, batch cuối ít mẫu vẫn nhận trọng số một batch; ảnh được lấy theo thứ tự CSV. Không khẳng định loại trừ hoàn toàn BN.

Điều đã biết: khởi tạo pretrained RepViT khớp699tensor; MobileNet preprocess/labels đã đối chiếu; model học train tốt nhưng validation yếu, lỗi tập trung nhóm/cặp gần giống. Giả thuyết còn lại là nền/ngoại hình theo nhóm và cách fine-tune pretrained. Cần phép đối chứng riêng; chưa có bằng chứng nhân quả để hứa một backbone khác sẽ cải thiện.

Bước kiểm chứng nền phải có mask vùng viên được duyệt; cắt giữa ảnh hoặc segmentation tự động chưa kiểm tra có thể xóa chi tiết viên và gây kết luận sai. Bước tối ưu cần frozen-backbone/head-only và LRbackbone thấp với cùng dữ liệu, sampler và budget. Hai phép thử này chưa thực hiện trong auditBN.

[Số liệu](../runs/recognition/bn_diagnostic_20261125/summary.json) · [Mã tái lập](../runs/recognition/bn_diagnostic_20261125/audit.py). Mã lưu đường dẫn output cố định; đổi thư mục trước khi chạy lại để bảo toàn kết quả. Không đổi checkpoint gốc/góiPi.
