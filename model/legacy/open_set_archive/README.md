# Lưu trữ các Script nghiên cứu Open-Set / Out-of-Distribution Verifier (Legacy)

Thư mục này lưu trữ các kịch bản thử nghiệm liên quan đến **Tầng 3 cũ (Open-Set Recognition / OOD Verifier)**:
- Phát hiện thuốc lạ ngoài danh mục (Unknown / Unseen Pill Classes).
- Huấn luyện verifier nhị phân theo từng lớp (class-conditioned verifier).
- Huấn luyện unknown head, pair verifier và các kỹ thuật từ chối OOD.

## Lý do lưu trữ & thay đổi kiến trúc

Theo yêu cầu và phạm vi thực tế của đề tài IoT máy đếm thuốc:
1. **Phạm vi Closed-Set:** Hệ thống hoạt động với tập thuốc cố định đã được đăng ký và huấn luyện trong cơ sở dữ liệu. Mọi loại thuốc mới khi đưa vào hệ thống đều phải qua bước chuẩn bị dữ liệu và huấn luyện trước, không tồn tại kịch bản cấp phát thuốc hoàn toàn lạ chưa biết.
2. **Loại bỏ tình trạng Fail-Closed:** Mô hình open-set verifier thử nghiệm trước đây có độ nhạy quá cao trên tập lạ, dẫn đến tỷ lệ từ chối sai (false reject) cao trên các loại thuốc quen thuộc (đặc biệt các lớp khó như ID 46, ID 10) và làm tắc nghẽn luồng quyết định tự động.
3. **Pipeline 3 tầng tinh gọn:**
   - **Tầng 1:** Detector (YOLOv7 / YOLO11) phát hiện vị trí viên và cắt ROI.
   - **Tầng 2:** Closed-set Recognition (FGVC-PIM / DINOv2) phân loại ROI vào danh mục thuốc và so khớp với `Target_ID` của mẻ. Khác Target ID hoặc confidence thấp $\to$ `WRONG_DRUG`.
   - **Tầng 3:** Defect Inspection (EfficientNetV2-S / Anomaly) kiểm tra bề mặt viên thuốc $\to$ `ACCEPTED` hoặc `DEFECTIVE`.

