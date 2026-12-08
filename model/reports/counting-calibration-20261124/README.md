# Hiệu chuẩn confidence/NMS cho đếm nhiều viên — 24/11/2026

Quy tắc: mỗi viên hoặc mỗi mảnh rời tính 1. Hai mảnh rời tính 2. Không loại đối tượng nhỏ bằng diện tích hoặc nhãn defect.

## Protocol

- YOLOv7 checkpoint gốc, field `model`, FP32, size640, EXIF-corrected.
- Cache candidates trước NMS, floor0.01. Score bằng objectness đúng native YOLOv7 nc=1, đã có regression test và đối chiếu runtime ảnh thật.
- 45 cấu hình trên validation1.421 ảnh / 5.794 đối tượng; ưu tiên exact objects, exact count, ít FP+FN, gần mặc định .25/.45.
- Khóa selection trước test1.422 ảnh / 5.810 đối tượng. Test chỉ so baseline/selected cùng raw cache và CPU NMS; không chọn lại theo test.
- Cấu hình chọn trên validation: **confidence 0.7, NMS IoU 0.45**.

## Test — cùng protocol

| Chỉ số | Mốc .25/.45 | Cấu hình validation chọn |
|---|---:|---:|
| Exact count | 96.8354% | 98.5232% |
| Exact objects | 95.9916% | 97.6793% |
| Ảnh đếm thiếu | 1 | 8 |
| Ảnh đếm thừa | 44 | 13 |
| Đối tượng bỏ sót | 17 | 24 |
| Detection dư | 71 | 32 |
| MAE/ảnh | 0.039381 | 0.016878 |

Có 30 ảnh chuyển từ sai đối tượng sang đúng, 6 ảnh chuyển từ đúng sang sai. Mọi thay đổi trong `changed-images.csv`.

Đây là thay đổi hậu xử lý, **chưa train lại weights**. Không so tuyệt đối với báo cáo cached cũ mà bỏ qua khác biệt export/NMS/FP32. Mặc định CLI vẫn .25/.45; pipeline máy cũ chưa đổi.

Thử cấu hình đã khóa bằng:

```bash
.venv/bin/python model/scripts/count_pills_image.py --input PATH --confidence 0.7 --nms-iou 0.45
```

## Camera, viên chạm và mảnh nhỏ

Đã nhận14 ảnh multipill có nhãn số lượng theo thư mục; chưa có bbox GT. Bộ.70/.45 chỉ đúng10/14, kém mốc.25/.45 đúng13/14, nên không đề xuất tăng confidence cho camera. Xem báo cáo counting-multipill-20261124 và mục11–12 notebook. `bbox_overlap_proxy` chỉ là khung giao nhau, không phải xác nhận viên chạm; `small_bbox_proxy` chỉ là bbox <0.16% ảnh, không phải xác nhận mảnh. Không dùng các proxy này thay nhãn tình huống.

Cần bbox từng viên/mảnh + session/split mới, và scene_tags được kiểm tra: touching, separate_fragments, small_objects, empty, foreign_objects. Công cụ `evaluate_camera_counting.py` báo riêng từng nhóm nhưng vẫn đếm mọi object bằng 1. Nếu thiếu/thừa vẫn cao ở các nhóm này mới fine-tune detector hoặc thử instance segmentation trên cùng dữ liệu đã khóa.

## Audit

Run v1 `calibration_20261124` dùng sai công thức score đã bị đánh dấu INVALID_PROTOCOL, không dùng. Kết quả hợp lệ ở `model/runs/counting/calibration_20261124_v2/`, có hash checkpoint, annotations, grid và lock. Chưa thay mô hình chính hoặc xác nhận đạt99% trên camera.
