# MobileNet336: distillation đặc trưng

**Mục tiêu:** Thử hướng thứ hai đã được người dùng duyệt sau phép đối chứng augmentation. CE3364view vẫn là mốc tốt hơn, nên giữ4view và chỉ thêm feature loss.

**Thiết kế:** Teacher DINOv2 đóng băng/eval, cache đầu ra512 chiều sau GELU của visual projection, trước dropout, cho đúng4augmented views/geometry như student. Student MobileNet giữ nguyên architecture/initialization/seed/sampler/optimizer/LR/budget20epoch. Loss=CE có classweights/smoothing như mốc +0.5×mean(1−cosine(adapter(student_visual),teacher_visual)). Adapter tuyến tính512→512,biasFalse,identity init, học cùngheadLR1e-3, chỉ dùng khi train; checkpoint suy luận giữ nguyên3.968.881 tham số. Không thêm logitKD, không đổi augmentation.

**Giới hạn:** Đây là một cách featureKD/weight/seed, chưa đảm bảo tốt hơn; biểu diễn teacher và student khác nhau nên cần adapter. Không truyền spatial patch supervision. Không chấm test/camera/Pi và không thay gói đang dùng.

- [x] Kiểm thử loss cosine/detach/scale và ghép cache đúng view/row; 10tests pass gồm hồi quy.
- [x] Chạy cacheteacher4views và train20epoch; chọn best theo validationmacroF1.
- [x] Xác minh savedcheckpoint/ma trận2524validation/không test; adapter không trong modelcheckpoint.
- [x] So class7/46/70/51/89/99 và cleantrain, ghi đầy đủ kết quả kể cả không cải thiện.
- [x] Cập nhật notebook/báo cáo/nhật ký và review.

Mã: `model/scripts/train_mobilenet_feature_distillation.py`; tests: `model/tests/test_mobilenet_feature_distillation.py`; run: `model/runs/recognition/mobilenet_vaipe11_336_featurekd_20261125/`.

Hoàn tất: bestepoch17, valmacroF1 91,29%; không chọn thayCE336.
