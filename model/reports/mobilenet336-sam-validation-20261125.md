# MobileNet CE 336 + SAM — VAIPE11 validation

Phép thử theo yêu cầu sau research: SAM không adaptive, rho 0,05, optimizer nền AdamW. Cùng model/init ImageNet/seed 20261125 / batch 32 / 4 view/sampler/classweights/smoothing/LR/cosine 20 epoch như CE 336 gốc. Backbone LR 3e-4/head1e-3, decay 0,01. Không KD hoặc thay dữ liệu.

Hai lượt forward/backward cùng ảnh/dropout mask. Perturb theo norm L2 toàn bộ gradient; reset gradient, gradient pass 2, restore parameters bằng clone rồi chỉ một AdamW step. BN training dùng batch stats cả hai, lưu buffer sau pass 1 và khôi phục sau backward pass 2. BF16 GPU, kiểm tra gradient hữu hạn. SAM tốn nhiều compute train hơn: **bằng 20 epoch/optimizersteps, không bằng FLOPs/thời gian train**. Không tăng kiến trúc suy luận.

Train 6.984 / validation 2.524 ROI tách nhóm. Chọn checkpoint theo validation macro F1, không suy luận ảnh test. Validation đã được dùng nhiều lần để phát triển, một rho/seed; không coi là camera/Pi verification hoặc hiệu quả chung của SAM.

|Model|Epoch chọn|Parameters|Validation accuracy|Validation macro F1|Clean train macro F1|
|---|---:|---:|---:|---:|---:|
|dinov2_teacher|—|87,774,017|98.10%|96.10%|—|
|ce336|8|3,968,881|95.92%|92.55%|99.53%|
|sam336|14|3,968,881|95.92%|92.06%|99.95%|

## F1 theo lớp

|Model|7|46|70|51|89|99|
|---|---:|---:|---:|---:|---:|---:|
|dinov2_teacher|88.99%|87.04%|87.18%|99.78%|97.60%|96.72%|
|ce336|82.20%|76.42%|77.33%|95.95%|94.79%|92.40%|
|sam336|80.50%|76.03%|72.22%|96.43%|95.06%|92.56%|

## Diễn giải

SAM chênh lệch **-0.49 điểm phần trăm macro F1 validation** so CE 336. Chọn epoch 14. Tổng thời gian 20 epoch: 20.96 phút, bao gồm validation và ảnh hưởng tải GPU chung.

PC CPU forward-only của SAM checkpoint: 9,07 ms, batch 1 / 4 threads / 5 warmup / 20 repetitions, synthetic input 336. Không gồm load/preprocess/detector/defect và không phải Pi 4. Graph giống CE nên không quy dao động timing thành lợi ích SAM.

## Kiểm chứng

- 4 unit tests SAM: perturb norm / exact restore, zero/no-grad, bảo toàn BN, hai lượt backward với BN và dropout với rho 0 khớp chính xác một bước AdamW. Kèm hồi quy model/featureKD/RepViT.
- History đủ 20 epoch, best macro F1 khớp checkpoint, mỗi validation confusion matrix đủ 2.524 mẫu, nguồn script/base/teacher/splits có hash.
- Chưa thay gói Pi/captured5, chưa export ONNX/upload. LDAM và các phương pháp KD mới chưa thực hiện trong lượt này.

## Bằng chứng

- [Comparison](../runs/recognition/mobilenet336_sam_20261125/comparison.json)
- [Config](../runs/recognition/mobilenet336_sam_20261125/config.json)
- [History](../runs/recognition/mobilenet336_sam_20261125/history.json)
- [Script](../scripts/train_mobilenet_sam.py)
- [Notebook mục 11](../notebooks/so-sanh-mobilenet-dinov2-vaipe11.ipynb)

## Kết luận

Không chọn SAM rho 0,05 thay CE 336: accuracy bằng nhau 95,92% nhưng macro F1 thấp hơn 0,49 điểm, đặc biệt lớp 70 giảm 77,33→72,22%. Clean train macro F1 vẫn rất cao 99,95%, nên cấu hình này chưa thu hẹp được khoảng cách chất lượng theo tiêu chí chọn. Không suy ra mọi cấu hình SAM đều vô ích hoặc mất cân bằng/nền là nguyên nhân đã được chứng minh.

Kết quả này bổ sung bằng chứng rằng đổi optimizer đơn lẻ theo cấu hình đã thử chưa đủ. LDAM-DRW và chuẩn hóa logits/DKD là các đối chứng khác, chưa chạy. Kiểm tra ảnh/nhãn/nhóm và đối chứng nền có mask được kiểm tra vẫn cần để xác định nguyên nhân; không tiếp tục hứa một phương pháp chắc chắn vượt teacher.

Kiểm chứng cuối: **19 tests passed**, notebook mục 11 đã thực thi không có lỗi.
