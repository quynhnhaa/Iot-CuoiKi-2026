# Đồng bộ đếm viên và mảnh rời cho Pi 4

Người dùng đã duyệt: đưa quy tắc của dem-vien-va-manh-vo.ipynb vào bản Pi, trả count, đánh số đối tượng, confidence mặc định 0.25. Mỗi viên/mảnh rời = 1; không lọc defect hoặc gộp bbox. Nhận diện/kiểm lỗi vẫn chỉ chạy khi một hộp. Thêm --count-only để tiết kiệm RAM/thời gian khi chỉ cần đếm.

- [x] Test trước cho count 0/1/3, ảnh lỗi, giữ viên defective, cấu hình NMS và bỏ nạp classifier khi chỉ đếm.
- [x] Cập nhật runtime, JSON và ảnh có số thứ tự; giữ trường detections/box_count tương thích.
- [x] Cập nhật README và quy tắc confidence/NMS.
- [x] Chạy tất cả test và smoke ONNX ảnh thật, ảnh trống, ảnh hai viên, mảnh vỡ.
- [x] Đóng gói lại archive, xác nhận runtime trong archive là bản mới.

Không thay checkpoint, không train lại, không điều khiển cơ cấu. Chưa có số đo trên Pi hoặc chứng minh độ chính xác camera.

Kết quả: 14 test qua; ONNX CPU đếm mẫu ảnh lành=1, ảnh ghép hai viên=2, ảnh trống=0, mẫu hai mảnh vỡ=2. Kiểm tra ảnh đánh số trực quan đã qua. Chưa đo trên Pi.
