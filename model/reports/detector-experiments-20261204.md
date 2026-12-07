# Thử nghiệm các model và cấu hình tầng Detect (2026-12-04)

**Mục tiêu:** Kiểm tra xem có model hoặc cấu hình 1 lượt nào thay thế được `yolo11n_640 + refine_roi` (vốn sinh ra để xử lý ca viên/mảnh nằm sát nhau) mà vừa đếm đúng `14/14` ảnh `multipill`, vừa giữ chất lượng VAIPE cao và độ trễ thấp cho Pi 4 hay không.

---

## 1. Bảng so sánh toàn bộ tầng Detect

Đo trên cùng tập **VAIPE test (`1.422` ảnh / `5.810` box)**, **14 ảnh phát triển `multipill` (`139` đối tượng)** và **PC CPU ONNX Runtime FP32 (`threads=4`, batch 1)**:

| Model / Cấu hình | Input | Tham số | ONNX (MiB) | PC ORT (ms) | VAIPE AP@0.5:0.95 | VAIPE Exact Count (`conf=0,25`) | Multipill 14 ảnh (`1 lượt` / `+ROI`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`yolo11n_640` *(mặc định Pi 4)*** | 640 | 2,60M | 10,13 | **17,87 ms** *(1 lượt)*<br>**18,2 ms** *(median +ROI)* | 73,10% | 98,31% *(val sel: 98,45%)* | 13/14 (`138/139`) / **14/14 (`139/139`)** *(1 ROI call)* |
| `yolo11n_800` *(fine-tune 20 ep @ 800 px)* | 800 | 2,60M | 10,22 | 34,97 ms | **73,55%** | 98,24% *(val sel 0,50: **98,66%**)* | 12/14 (`137/139`) / 12/14 (`roi_calls=0`) |
| `yolov8n_640` *(train mới 30 ep)* | 640 | 3,16M | 12,16 | 23,84 ms | 73,06% | **98,52%** | 11/14 (`138/139`) / 11/14 (`roi_calls=0`) |
| `yolo12n_640` *(train mới 30 ep)* | 640 | 2,60M | 10,09 | 21,17 ms | 73,27% | 98,31% | 7/14 (`128/139`) / 7/14 (`roi_calls=0`) |
| `yolo26n_640` *(NMS-free, suite cũ)* | 640 | ~2,4M | **9,36** | **14,29 ms** | 72,56% | 93,81% | 10/14 (`134/139`) |
| `yolo11s_640` *(suite cũ)* | 640 | 9,41M | 36,1 | 46,5 ms | 73,09% | — | 12/14 (`137/139`) |
| `yolov7_640` *(cũ trong gói Pi 4)* | 640 | 36,5M | 141,99 | 185,72 ms | **74,22%** | 96,84% *(legacy: 98,95%)* | 13/14 (`140/139`, thừa 1) |

*(Phép thử không train lại trên trọng số `yolo11n_640` và `yolo11s_640`: đổi `imgsz` lên `800`/`960` hoặc đổi `nms_iou` lên `0,55` đều chỉ đạt `12–13/14` trên `multipill`, sửa ảnh này lại trượt ảnh khác.)*

---

## 2. Kết luận quan trọng

1. **`yolo11n_640 + refine_roi` vẫn là lựa chọn tốt nhất hiện tại cho Pi 4:**
   - Cả 3 model mới train trên VAIPE (`yolo11n_800`, `yolov8n_640`, `yolo12n_640`) đều cho AP/exact count tốt trên VAIPE (`73,06–73,55%` AP, `98,24–98,52%` exact count), **nhưng** đều chậm hơn `yolo11n_640` (`21,2–35,0 ms` so với `17,87 ms`) và khi chuyển sang ảnh camera `multipill` bị tụt xuống `7–12/14` (do tự tin gộp các mảnh sát nhau mà không tạo candidate yếu cho `refine_roi`).
   - Thực tế đo trên 14 ảnh `multipill`, **`refine_roi` của `yolo11n_640` chỉ kích hoạt đúng 1 lần trên cả 14 ảnh** (`roi_calls = 1/14`), nên thời gian trung vị vẫn giữ nguyên **18,2 ms** (tối đa **35,6 ms** ở đúng 1 ảnh có hai mảnh trắng sát nhau) mà đếm đúng **14/14 (`139/139`)**.
2. **Cách tối ưu thêm nếu muốn bỏ hẳn `refine_roi`:**
   - Để detector 1 lượt đạt `14/14` và tổng quát trên camera Pi 4 mà không cần `refine_roi`, không thể chỉ đổi kiến trúc (`v8n/v12n/v26n`) hay tăng độ phân giải trên bộ VAIPE — mà cần **fine-tune `yolo11n` thêm ~100–200 ảnh từ chính camera Pi 4 có gán nhãn bbox các cặp viên/mảnh sát nhau**.
   - Trong lúc chưa có bộ bbox camera đó, giữ **`yolo11n_640 + refine_roi: true`** (và có thể giới hạn `max_regions=1` hoặc `2` thay vì `3` để chặn chi phí tối đa khi gặp ảnh nhiều cụm nhiễu).
