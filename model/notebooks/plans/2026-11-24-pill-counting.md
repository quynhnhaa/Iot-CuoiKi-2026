# Đếm nhiều viên / mảnh rời theo ảnh

Quy tắc người dùng sửa và chốt: mỗi viên hoặc mỗi mảnh rời đều tính là 1; viên vỡ thành 2 mảnh rời tính 2. Không loại mảnh khỏi số đếm. Các viên có thể chạm nhau, ít chồng. Không cộng dồn video/tracking. Mục tiêu đề xuất >=99% ảnh đếm đúng hoàn toàn trên dữ liệu thực tế độc lập, chưa phải kết quả.

1. Viết test matching/metric; không để một FP và một FN triệt tiêu làm count đúng giả; mảnh vỡ vẫn tính như đối tượng.
2. Tạo module matcher một-một IoU>=0.5 và metrics exact-count, exact-object, thiếu/thừa, MAE.
3. Đo mốc YOLOv7 trên dự đoán VAIPE test có sẵn, cố định confidence .25; không chỉnh ngưỡng bằng test. VAIPE chưa đại diện mảnh vỡ/camera thực tế.
4. Tạo lệnh inference từng ảnh giữ riêng bbox và số lượng; không gom khung, không loại mảnh theo defect.
5. Kiểm kê ảnh nhóm, tạo draft annotation có session/split và bbox của TỪNG viên/mảnh; không sinh GT từ dự đoán. Dữ liệu đã fine-tune chỉ dùng chẩn đoán, không công bố test mới.
6. Tạo và thực thi notebook audit, bảng lỗi, ví dụ thiếu/thừa, biểu đồ. Chỉ huấn luyện bổ sung sau khi có nhãn multi-object camera độc lập.

Model fragment classifier không còn cần cho quy tắc đếm mới. Không thay pipeline máy trước khi bộ đếm được kiểm chứng. NMS có thể làm mất viên chạm nhau; chỉ chọn tham số trên validation, không tối ưu bằng test đã công bố.

## Kết quả triển khai

- Metric và CLI đếm từng ảnh đã viết, quy tắc hai mảnh = hai đối tượng được kiểm thử.
- Baseline VAIPE 1.422 ảnh / 5.810 GT: exact count 98,945%; exact objects 98,031%; thiếu 1 ảnh, thừa 14 ảnh; 13 ảnh đúng tổng nhưng sai vị trí đối tượng.
- Kiểm kê 131 ảnh captured vào draft chưa gán nhãn. Có gate đánh giá camera theo phiên và prior_use.
- Chạy ảnh thật: ba ảnh VAIPE ra 3 đối tượng/ảnh; hai ảnh vỡ ra 2 đối tượng/ảnh. Đây là minh họa, không phải nghiệm thu camera.
- Chưa có nhãn test camera độc lập; chưa fine-tune hoặc đổi model/pipeline máy.
