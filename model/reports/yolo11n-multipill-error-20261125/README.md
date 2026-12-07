# Vì sao YOLO11n chỉ đúng13/14 ảnh multipill? — 25/11/2026

## Ca lỗi đã xác định

Ảnh `data/captured/multipill/9-vien/original 2026-11-24 162155FC572D8D09FD.JPG` có nhãn9 theo thư mục người dùng xác nhận, nhưng model đếm8 ở confidence.25 và.30. Cả14 ảnh có139 đối tượng theo nhãn count; model chỉ đếm138.

Ảnh này khác ảnh YOLOv7 cũ đếm thừa vụn. Ở ca YOLO11n, **hai mảnh trắng sát nhau phía trái** bị gom trong một bbox lớn score≈.775; candidate khoanh riêng mảnh bên phải sau NMS chỉ≈.0781. Nó không vượt confidence.25 nên không được đếm. Bộ lọc vụn không loại detection nào trong ca này.

## Bằng chứng theo từng bước

1. Tái hiện inference đúng weights,640,conf.001,NMS.45 rồi đếm ở.25: kết quả8, khớp artifact gốc.
2. Kiểm tra trước NMS: các candidate khoanh riêng vùng mảnh bị thiếu (IoU>=.5 với proposal mảnh đã quan sát) có score cao nhất≈.1359, vẫn dưới.25. Vì thế đổi NMS riêng không giải quyết gốc thiếu candidate đáng tin tại ngưỡng đang dùng. NMS có thể ảnh hưởng lựa chọn các proposal yếu khi giảm confidence, không phải mọi ảnh hưởng NMS đều được loại trừ.
3. Tăng riêng ảnh toàn khung từ640 lên960, giữweights/conf.25/NMS.45: đếm9; hai bbox mảnh có score≈.637 và.688.
4. Chẩn đoán crop vùng `[200,850,950,1500]` từ ảnh3024×3024, đưa crop qua detector640 với cùng ngưỡng: nhận2 mảnh, score≈.894 và.871, bbox tách rõ. Crop này chọn bằng quan sát ảnh lỗi, **chưa phải thuật toán chọn ROI tự động**.

Các phép thử hỗ trợ kết luận: chi tiết/khả năng tách hai mảnh sát nhau ở đầu vào640 là điểm yếu của model trong ca này. Chúng không chứng minh chỉ một yếu tố ánh sáng, kích thước hay dữ liệu train là nguyên nhân duy nhất.

## Giảm confidence có đủ không?

Lọc lại detections đã lưu ở cùng NMS.45:

| Ngưỡng | Ảnh đếm đúng trên14 ảnh DEVELOPMENT | Tổng dự đoán |
|---|---:|---:|
| .25 |13/14|138|
| .30, chọn bằng VAIPE validation |13/14|138|
| .05, chỉ chẩn đoán sau khi xem lỗi |14/14|139|

Không dùng14/14 tại.05 để công bố chất lượng ngoài thực tế hoặc tự thay ngưỡng triển khai. Đây là bộ phát triển đã xem; confidence thấp có thể nhận thêm bụi/background ở ảnh mới. Số đếm đúng chưa chứng minh bbox đúng từng mảnh khi không có bbox GT.

## Hướng xử lý tiếp theo cho Pi4

Giữ weights và cấu hình mặc định trong bước điều tra này. Hai hướng đáng đối chứng trên development/validation riêng:

- Fine-tune nano với bbox từng mảnh và các cặp sát/chạm nhau, cùng ảnh bụi/vụn âm; không chỉ dùng nhãn số lượng thư mục.
- Phát hiện vùng không chắc rồi refine ROI cục bộ để giữ640 cho khung chính. Cần cơ chế tự chọn ROI, thay thế bbox cụm và tránh đếm trùng, chưa được triển khai trong lần chẩn đoán.

Chưa tự tăng toàn khung lên960 vì chi phí trên Pi4 cần đo; chưa tự hạ toàn cục xuống.05. Chưa đo FPS Pi4, chưa train lại hoặc sửa pipeline chính.

## Artifact

- `saved-evidence.json`: ảnh lỗi, detections gốc và phép thử ngưỡng count-only.
- `probe-results.json`: candidate trước NMS và phép thử960/ROI.
- `touching-fragments-zoom.jpg`: khung mạnh bao cụm, khung yếu ở mảnh bên phải.
- `resolution-roi-comparison.jpg`: so cùng vùng ở640,960 và crop cục bộ.
