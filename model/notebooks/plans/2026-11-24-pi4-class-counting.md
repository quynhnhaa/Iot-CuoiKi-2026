# Nhận diện nhiều đối tượng và đếm theo lớp

Yêu cầu đã duyệt: mọi bbox thuốc/mảnh rời phải được nhận diện, cộng class_counts theo lớp dự đoán, hiển thị từng nhãn và bảng tổng. Giữ count-only để đếm không phân loại. Không loại defective khỏi tổng. Model vẫn captured5; không đổi checkpoint/tiền xử lý.

- [x] Test trước: 3 đối tượng có nhãn A/B/B -> A=1 B=2 C=0; kiểm lỗi riêng; bỏ kiểm lỗi không bỏ nhận diện.
- [x] Runtime tái sử dụng batch-1 ONNX session theo tầng, giải phóng trước tầng sau; JSON objects recognition/defect + class_counts/ classified_count/unclassified_count.
- [x] Cập nhật annotation, README và mô tả trong notebook upload, giữ cơ chế đăng nhập hiện có.
- [x] Test toàn bộ + ONNX thật trên ảnh nhiều đối tượng và ảnh trống; kiểm tra ảnh kết quả.
- [x] Cập nhật báo cáo và đóng gói lại archive, kiểm tra notebook chấp nhận gói mới.

Đếm theo lớp là đếm nhãn dự đoán, chưa có nhận diện unknown hoặc nghiệm thu độ chính xác camera. Chưa đo tốc độ/RAM Pi 4.

Verification: 18 tests pass. Real ONNX mixed-class composite: haxium40=1, neuropyl800=1. Fragment sample: betahistin24at=2. Empty image all classes=0. Annotation visually checked.
