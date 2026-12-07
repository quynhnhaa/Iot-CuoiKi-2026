# Kế hoạch thí nghiệm DINOv2 50 lớp

Mục tiêu: notebook tiếng Việt có thể chạy tuần tự, theo dõi loss, validation Macro F1, accuracy và từng lớp; giữ nguyên checkpoint và split cũ.

- [x] Viết kiểm thử loss Balanced Softmax, SupCon, mask geometry và kiểm tra tách group.
- [x] Tạo module thí nghiệm tái sử dụng dataset/model hiện có; cấu hình lịch train, cân bằng, độ phân giải, contrastive, attention và geometry.
- [x] Lưu cấu hình, hash manifest, history, best checkpoint và kết quả validation từng run; test chỉ chạy sau khi chốt bằng validation.
- [x] Tạo notebook giải thích, audit dữ liệu, bảng cấu hình, chạy train có log trực tiếp, biểu đồ và chọn winner.
- [ ] Chạy kiểm thử và smoke test forward/backward trên dữ liệu thật; chạy thí nghiệm GPU trong tài nguyên cho phép.

Thiết kế: các ablation đều khởi tạo từ cùng checkpoint 50 lớp; đây là fine-tune tiếp, không tái lập train từ đầu. Tách ảnh 448, loss và pooling thành từng cấu hình riêng. Thời gian train báo theo phép đo thực tế. Không hứa chỉ số cải thiện.

Đã kiểm chứng: 37 test qua; notebook 21 cell thực thi thành công; smoke GPU cho schedule, SupCon, 448 px và attention. Run schedule đầy đủ đang huấn luyện (12 epoch bổ sung); chưa có kết luận tăng chất lượng. Các ablation còn lại đã có cấu hình, chưa chạy benchmark đầy đủ.
