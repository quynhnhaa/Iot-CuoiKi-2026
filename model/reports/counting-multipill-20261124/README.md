# Đếm trên camera multipill — 24/11/2026

Nhãn số lượng lấy từ N-vien theo xác nhận của người dùng. 14 ảnh /139 đối tượng: 9-vien:5 ảnh, 10-vien:5 ảnh, 11-vien:4 ảnh. Chưa có bbox GT hoặc session độc lập.

| Cấu hình khóa trước | Đúng số lượng | Ảnh thiếu | Ảnh thừa | MAE |
|---|---:|---:|---:|---:|
| confidence .25 / NMS .45 | 92.86% (13/14) | 0 | 1 | 0.0714 |
| confidence .70 / NMS .45, chọn bằng VAIPE val | 71.43% (10/14) | 4 | 0 | 0.2857 |

Không đề xuất đổi mặc định sang .70 vì camera bỏ sót nhiều hơn. Không chọn lại threshold bằng 14 ảnh đánh giá này. Chưa đạt mục tiêu99% và bộ ảnh nhỏ/có tương quan không đủ nghiệm thu.

Ảnh mốc .25 đếm thừa là `9-vien/original 2026-11-24 162159CA80523E0C9E.JPG`: detection số10 (score≈.332) vào hạt trắng rất nhỏ gần bụi thuốc. Không phải hai bbox cùng đè lên một viên lớn. Người dùng đã xác nhận bỏ bụi/vụn li ti, vẫn đếm mảnh rõ. Bộ lọc phát triển được bổ sung riêng bên dưới, không sửa kết quả so sánh ban đầu.

Ảnh đánh số nằm trong `model/runs/counting/multipill_evaluation_20261124/`; notebook có ảnh lỗi và bảng từng ảnh. Count-only không đủ kết luận detector khớp từng vật thể: thiếu/thừa vẫn có thể triệt tiêu. Bước tiếp theo là bbox và nhãn tình huống chạm/mảnh nhỏ, sau đó mới train hoặc chọn hậu xử lý trên bộ development riêng, rồi test phiên mới.

## Bộ lọc vụn sau khi chốt quy tắc — DEVELOPMENT

Giữ confidence.25/NMS.45; median area của >=3 detection score>=.70; chỉ gắn cờ loại khi area<=.10 median và score<.50. Không tự xóa khi thiếu ngữ cảnh. Ứng viên bị loại vẫn lưu và đánh dấu cần review.

Trên chính14 ảnh đã dùng thiết kế: **14/14 đúng số lượng**, raw140→139 theo nhãn thư mục; chỉ1 ứng viên bị loại,1 ảnh cần review. Đây không phải test độc lập. VAIPE validation: bỏ sót giữ17, detection dư82→81; không dùng test để điều chỉnh rule.

CLI opt-in: `.venv/bin/python model/scripts/count_pills_image.py --input data/captured/multipill --suppress-dust`. Mặc định vẫn tắt. Cần phiên ảnh mới độc lập, có nhãn bbox/tình huống để kiểm tra mảnh nhỏ thật không bị loại nhầm.
