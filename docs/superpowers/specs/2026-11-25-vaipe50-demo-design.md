# Notebook trình diễn VAIPE 50 lớp

Bố cục được người dùng duyệt: mô tả dữ liệu và ảnh mẫu 50 lớp; chạy YOLOv7 trên ảnh gốc rồi Scale-Aware DINOv2 nhận diện; hiển thị bbox, ID, confidence; đánh giá bộ test và xem lỗi.

Dùng checkpoint gốc `model/runs/recognition/dinov2_scale_aware_50class/best.pt`. Không huấn luyện lại. Dữ liệu là ROI YOLOv7 khớp GT, có margin 10%, thuộc 50 ID VAIPE; không suy đoán tên thuốc từ ID. Dùng thứ tự lớp và thống kê hình học trong checkpoint. Test đầy đủ 4.477 ROI, horizontal-flip TTA theo benchmark. Demo detector trực tiếp trên ba ảnh test đầu theo ID (không chọn theo kết quả). Metrics crop không đại diện chất lượng detector toàn bộ ảnh gốc. Notebook lưu output ảnh, bảng, CSV và JSON riêng; không sửa notebook/model đang có.

Xác minh bằng thực thi tất cả cell, kiểm tra không có error, số mẫu và tổng confusion matrix đúng 4.477, đủ 50 lớp, kết quả detector có bbox hợp lệ. Kernel dùng Python từ `.venv` dự án.
