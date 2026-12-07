# Notebook nhận diện ảnh và video

Thiết kế đã được người dùng duyệt: notebook nhận đường dẫn ảnh/video hoặc frame BGR NumPy, chọn DINOv2 VAIPE 11/50 lớp và captured 5 lớp, YOLOv7 cắt từng hộp, bật/tắt EfficientNetV2-S kiểm lỗi, hiển thị và xuất ảnh/video/CSV. Mặc định captured5, GPU nếu có, CPU dự phòng. Không train lại và không thay đổi pipeline hiện có.

## Kế hoạch triển khai

- [x] Đọc kiến trúc, preprocessing, metadata và script inference hiện có.
- [x] Tạo `model/notebooks/nhan-dien-thuoc-anh-video.ipynb` với cấu hình, nạp model, hàm predict_frame, đọc ảnh/frame và xuất video/CSV.
- [x] Kiểm tra cú pháp toàn bộ code cells và chạy cả ba recognizer + defect trên ảnh thật.
- [x] Chạy đọc frame video và xuất hai frame kèm CSV; kiểm tra đầu vào sai.
- [x] Xác nhận notebook không có output thực thi lưu sẵn; bàn giao hướng dẫn chạy.

Kiểm chứng dùng môi trường `.venv`, checkpoint thật và ảnh/video trong data/captured. Kết quả kiểm thử xuất vào /tmp/pill-notebook-smoke. Không dùng kết quả smoke test để tuyên bố độ chính xác model.

Kết quả: tất cả code cells chạy mặc định trên GPU; cả ba recognizer + defect chạy được trên ảnh thật; đọc frame và xuất video hai frame/CSV thành công; đầu vào frame sai bị từ chối. Notebook bàn giao không lưu output. CPU chưa kiểm thử thực tế.
