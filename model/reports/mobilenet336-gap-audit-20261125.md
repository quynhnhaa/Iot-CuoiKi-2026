# Vì sao MobileNet 336 CE chưa đạt DINOv2?

Phân tích ngày 25/11/2026 trên checkpoint CE336 epoch8 và cùng 2.524 ROI validation. Không huấn luyện, không chấm test, không sửa gói Pi. Đầu ra DINOv2 lấy từ cache validation của cùng run, theo đúng thứ tự CSV/class; student suy luận lại cho kết quả khớp comparison.json.

## 1. Khoảng cách nằm ở đâu?

DINOv2 sai48 ảnh; MobileNet sai103 ảnh. Có76 ảnh DINO đúng/Mobile sai,21 ảnh Mobile đúng/DINO sai,27 ảnh cả hai sai,2.400 ảnh cả hai đúng. Vì vậy DINO không tốt hơn ở mọi ảnh.

|Nhóm nhầm của MobileNet|Số ảnh|
|---|---:|
|70 → 7|25|
|89 → 99|19|
|99 → 89|17|
|51 → 46|14|
|7 → 46|7|

Năm hướng nhầm này chiếm82/103 lỗi (79,6%). Nhóm7/46/70 đóng góp khoảng70,0% chênh lệch macro F1 giữa teacher và student.

**Điểm cần sửa trong cách hiểu lớp46:** cả hai model đều nhận đúng47/51 ảnh thật lớp46 (recall92,16%). MobileNet có25 false positives cho46, teacher có10. F1 Mobile thấp chủ yếu do nhận nhầm lớp khác thành46, đặc biệt14 ảnh lớp51; không thể diễn giải là Mobile không nhìn thấy chữ “5” trên lớp46.

## 2. Bằng chứng mạnh nhất: khoảng cách tổng quát hóa

Suy luận checkpoint tốt nhất trên toàn bộ train, ảnh gốc không augmentation, model.eval và cùng preprocessing336:

|Tập|Accuracy|Macro F1|
|---|---:|---:|
|Train,6.984 ảnh|99,64%|99,53%|
|Validation,2.524 ảnh|95,92%|92,55%|

Ví dụ lớp70: train93 ảnh,F1=100%; validation88 ảnh,F1=77,33%. Lớp7: train259 ảnh,F1=99,03%; validation108 ảnh,F1=82,20%. Đây là dấu hiệu rõ về **khả năng tổng quát hóa của cấu hình student hiện tại**, không phải chỉ học chưa đủ20epoch. Training loss tiếp tục giảm0,346→0,322 từ epoch8 đến20 nhưng validation macro F1 giảm92,55→91,69%. Chưa có clean train metrics cho từng epoch hoặc train metrics của teacher trong audit này; không quy toàn bộ khoảng cách thành overfitting chỉ từ một phép đo.

Lỗi tập trung theo nhóm ảnh:305(16),873(16),560(15),451(15),1162(12),45(8), tổng82/103 lỗi nằm trong6nhóm. Đây là dấu hiệu cần kiểm tra biến thiên theo nhóm chụp/ngoại hình; group_id không tự chứng minh loại ánh sáng hoặc nền là nguyên nhân. Train/validation đã tách group; không có bằng chứng lỗi do rò rỉ split.

## 3. Dữ liệu ít và augmentation hạn chế

Train lớp70 chỉ93 ROI, lớp7 có259; lớp64 có1.828. Weighted sampler và class weights đã giảm mất cân bằng, nhưng lấy lặp lại mẫu không tạo ra thêm viên/mặt thuốc/điều kiện chụp mới.

Student dùng4 augmented views cố định luân phiên suốt20epoch, vì thiết kế so sánh CE/KD bằng teacher cache. Teacher ban đầu dùng augmentation ngẫu nhiên mỗi lần lấy mẫu; geometry jitter teacher0,08 so với student0,03. Hai bên cũng khác LR, seed và phần backbone được mở để fine-tune. Vì vậy đây là so sánh checkpoint triển khai, **chưa phải ablation chỉ thay backbone**. Sự hạn chế augmentation là một giả thuyết hợp lý cho tổng quát hóa, cần thí nghiệm đối chứng để xác nhận.

## 4. Khác biệt biểu diễn: cơ chế hợp lý nhưng chưa chứng minh nhân quả

MobileNet custom có3.968.881 tham số, dùng backbone pretrained ImageNet, final feature map960×11×11 tại input336, mean+max pooling. DINOv2 có87.774.017 tham số, patch grid24×24, CLS+mean+max pooling và pretrained tự giám sát DINOv2. Cùng kích thước input336 không đồng nghĩa cùng đặc trưng hoặc khả năng biểu diễn.

Các ảnh bất đồng có viên tròn trắng rất giống nhau, viên dài có rãnh, góc nghiêng, chói và một số chữ khắc thấy được. Chúng phù hợp với giả thuyết student chưa giữ đủ chi tiết/biến thiên hình dạng, nhưng nhìn montage không chứng minh model dùng hay bỏ qua chữ. Không thể kết luận chắc “do mất chữ ở tầng downsampling” chỉ vì11×11 so với24×24; receptive field CNN chồng lấn và kiến trúc khác nhau.

Nguồn về pretrained: [MobileNetV3 torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_large.html), [DINOv2 chính thức](https://github.com/facebookresearch/dinov2). Tác động riêng của pretrained, số tham số và kiến trúc chưa được tách bằng thí nghiệm này.

## 5. Đã kiểm tra hai giả thuyết dễ nhầm

- **Sai preprocessing/class mapping:** suy luận lại student khớp chính xác accuracy/macroF1 và confusion matrix đã lưu. Cả teacher/student336 dùng cùng RGB,pad,bicubic336,normalize và geometry. Kiểm thử paired input đã qua. Chưa thấy lỗi đường dữ liệu giải thích khoảng cách.
- **Thiếu thông tin kích thước:** student đã có cùng6geometry features. Khi thay geometry chuẩn hóa bằng0 (mean train), macroF1 giảm92,55→92,25%; lớp7/46/70 đều giảm nhẹ. Có tín hiệu hữu ích, nhưng ablation này chỉ là can thiệp inference, có thể lệch phân phối; không chứng minh model bỏ qua geometry hoặc geometry là nguyên nhân chính. Muốn kết luận cần huấn luyện image-only/geo-only hoặc thay fusion có đối chứng.

Binning theo kích thước ROI cũng chưa giải thích đơn giản “ảnh càng nhỏ càng lỗi”: nhóm min-side<64 chỉ75 ảnh, Mobile đạt98,67%, teacher97,33%; nhóm64–128 có76 ảnh,Mobile86,84%,teacher100%. Thành phần lớp và nhóm khác nhau nên không suy ra quan hệ nhân quả từ các bin.

## 6. Ưu tiên thử tiếp theo

1. **Kiểm tra tổng quát hóa trước:** CE336 với augmentation mới mỗi epoch, giữ sampler/optimizer/budget20epoch; thêm một seed nếu tài nguyên cho phép. Đối chiếu per-class và các nhóm lỗi, không đổi nhiều yếu tố cùng lúc. Đây chưa được chạy.
2. Nếu vẫn thiếu chất lượng, thử **distillation đặc trưng** với teacher, so cùng CE336. LogitKD hiện tại chưa tốt hơn CE, nên chưa có bằng chứng featureKD chắc chắn thành công.
3. Chỉ sau khi có kết quả mới xem xét lấy đặc trưng nhiều tầng/giảm downsampling hoặc tăng backbone. Mỗi cách cần cân chất lượng với latency/RAM trên Pi4.

Kết luận hiện tại: bằng chứng mạnh nhất là student rất tốt trên train nhưng yếu ở một số nhóm validation và các lớp gần giống; dữ liệu lớp khó ít, augmentation cố định và biểu diễn nhỏ hơn là các yếu tố cần kiểm chứng. Chưa có một nguyên nhân đơn lẻ đã được chứng minh bằng can thiệp huấn luyện. Validation này đã dùng nhiều lần cho phát triển, cần dữ liệu mới để kết luận cuối.

## Bằng chứng có thể xem lại

- [Ảnh DINO đúng / Mobile sai](../runs/recognition/mobilenet336_error_audit_20261125/teacher-correct-student-wrong.jpg): ảnh đại diện, không phải mẫu ngẫu nhiên; không có lớp46 vì không có ảnh thật46 mà DINO đúng/Mobile sai.
- [Số liệu đầy đủ](../runs/recognition/mobilenet336_error_audit_20261125/summary.json)
- [Dự đoán từng ảnh](../runs/recognition/mobilenet336_error_audit_20261125/records.csv)
- [Mã audit](../runs/recognition/mobilenet336_error_audit_20261125/audit.py), chạy từ thư mục gốc dự án bằng Python trong.venv.
