# Mốc đếm từng ảnh — YOLOv7 (24/11/2026)

Quy tắc mới: mỗi viên hoặc mỗi mảnh rời tính 1; hai mảnh rời tính 2. Không loại mảnh bằng model defect.

Dùng dự đoán test đã export, confidence cố định 0.25, ghép một-một IoU >= 0.5. Không chọn ngưỡng trên test. NMS giữ theo export gốc.

| Chỉ số | Kết quả |
|---|---:|
| Ảnh | 1422 |
| Đối tượng GT | 5810 |
| Đếm đúng hoàn toàn | 98.9451% |
| Khớp toàn bộ đối tượng | 98.0309% |
| MAE / ảnh | 0.010549 |
| Ảnh thiếu / thừa | 1 / 14 |
| Bỏ sót / detection dư | 19 / 32 |
| Đúng tổng nhưng sai đối tượng | 13 |

Chưa đạt mục tiêu đề xuất 99% exact count. VAIPE chưa chứng minh chất lượng với mảnh vỡ, ảnh trống/vật lạ và camera của nhóm. Ảnh cùng phiên có tương quan, không diễn giải mỗi ảnh là một phép thử độc lập.

## Sản phẩm

- Notebook: `model/notebooks/dem-vien-va-manh-vo.ipynb`.
- Đếm ảnh mới: `model/scripts/count_pills_image.py --input PATH`.
- Đánh giá camera sau khi duyệt nhãn: `model/scripts/evaluate_camera_counting.py`.
- Bản nháp nhãn: `data/captured/counting/annotation_draft.json`; objects/gt_count chưa gán nhãn, không dùng prediction làm GT.

Chưa train thêm, chưa thay pipeline máy. Cần nhãn camera theo từng viên/mảnh và phiên chụp, chọn cấu hình trên validation trước khi nghiệm thu test mới.
