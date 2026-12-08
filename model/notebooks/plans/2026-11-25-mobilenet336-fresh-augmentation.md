# MobileNet 336: augmentation mới mỗi epoch

**Mục tiêu:** Kiểm tra liệu tăng độ đa dạng augmentation có cải thiện CE336 mà không tăng chi phí suy luận.

**Thiết kế đã được người dùng duyệt:** Giữ backbone/head, pretrained ImageNet, seed20261125, hình học/jitter0.03, optimizer/LR, sampler, batch32 và20epoch. Chỉ thay view=epoch%4 bằng view=epoch%20 trong trainer sẵn có. Epoch0–3 khớp4view cũ, epoch4–19 dùng view mới. Mỗi row/view có seed xác định; row lặp trong cùng epoch không sinh augmentation mới. Không thay biên độ augmentation. Không dùng KD trong phép đối chứng này.

**Tệp:** Trainer hiện có `model/scripts/train_mobilenet_vaipe_distillation.py` không sửa; launcher/config/history/checkpoint/comparison trong `model/runs/recognition/mobilenet_vaipe11_336_freshaug_20261125/`. Notebook và báo cáo cập nhật sau hoàn tất.

- [x] Kiểm tra GPU, source hash và cấu hình mốc; chạy7tests hiện có.
- [x] Tạo launcher tái lập, lưu config và hash; không đọc ảnh test.
- [x] Train20epoch, chọn checkpoint bằng validation macroF1.
- [x] Kiểm tra histories đủ20, checkpoint khớp best validation; so mốc CE3364view và DINO.
- [x] Đo clean train và PC CPU forward để đối chiếu; không gọi đây là benchmark Pi.
- [x] Cập nhật notebook, báo cáo và nhật ký; không thay gói Pi/captured5.

Feature distillation là phép thử tiếp theo riêng, chưa nằm trong lượt thay augmentation này. Validation đã dùng nhiều lần để phát triển; cần dữ liệu mới để kết luận cuối.

Kết quả: bestepoch6, validationmacroF1 92,23% (mốc92,55%); không chọn model mới.
