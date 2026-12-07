# Bàn giao gói Raspberry Pi 4 (cập nhật 2026-12-02)

Dành cho phiên làm việc sau. Đọc file này trước, rồi đọc `README.md` (tài liệu cho người dùng gói) và `infer.py`.

## 1. Gói này là gì

Runtime độc lập chạy trên Pi 4, chỉ dùng ONNX Runtime CPU + numpy/OpenCV/PIL (không torch, không ultralytics). `infer.py` **không được import gì từ repo**.

Luồng: ảnh → detector → (ROI refine, YOLO11n) → lọc bụi tùy chọn → nhận diện lớp thuốc (5 lớp) + kiểm lỗi từng viên → cộng theo lớp → JSON + ảnh chú thích (có COUNT, trạng thái, FPS).

## 2. Cấu hình mặc định (`runtime-config.json`)

| Khóa | Mặc định | Lựa chọn khác |
|---|---|---|
| `detector` | `yolo11n` (+ `refine_roi: true`) | `yolov7` |
| `recognizer` | `dinov2_small` (336 px) | `mobileclip2_s0` (256 px), `dinov2_base` (336 px) |
| `defect_model` | `effnet_b2` (256 px) | `effnet_v2s` (224 px, `defect.onnx`) |
| `defect_crop_mode` | `margin` (hộp + lề 8%) | `mask_others`, `tight` |
| ngưỡng kiểm lỗi | 0,40 (đọc từ `metadata.json`, dùng chung cho cả 2 model kiểm lỗi) | — |

Mỗi tùy chọn đều có cờ CLI cùng tên (`--detector`, `--recognizer`, `--defect-model`, `--defect-crop-mode`, ...). Chạy liên tục: `--input-dir` / `--watch` dùng `Predictor` giữ session đã nạp.

## 3. Các file ONNX (trong `model/runs/pi4/captured5_fp32/`, git-ignored)

`detector_yolo11n.onnx`, `detector.onnx` (YOLOv7), `recognition_dinov2_small.onnx`, `recognition_mobileclip2_s0.onnx`, `recognition.onnx` (DINOv2-B), `defect_effnet_b2.onnx`, `defect.onnx` (V2-S), `metadata.json`, `parity-report.json`. Tổng ~725 MiB; 3 model mặc định ~125 MiB.

Nguồn checkpoint của model mặc định:
- Kiểm lỗi B2: `model/runs/defect/effb2_aug_nb25_s2_20261125/final.pt` (đã ghi đè bản seed 5 cũ; bản cũ không còn trong gói).
- Nhận diện: `model/runs/recognition/captured5_small_encoders_20261125/<encoder>/final.pt`.
- Detector YOLO11n: xem `export_yolo11n.py`.

## 4. Các script và test

- Xuất model: `export.py` (YOLOv7 + DINOv2-B + V2-S), `export_yolo11n.py`, `export_recognizers.py` (DINOv2-S, MobileCLIP2-S0), `export_defect_b2.py`. Mỗi script đối chiếu ONNX với PyTorch rồi ghi SHA-256 vào `metadata.json` / `parity-report.json`; từ chối ghi đè trừ khi `--force`.
- Đóng gói: `package.py` (`stage_folder`, `check_sync_folder`).
- Test: `PYTHONPATH=model .venv/bin/python -m pytest model/deploy/pi4 -q` (69 test qua ở lần chạy cuối).
- Notebook: `model/notebooks/thu-nghiem-goi-pi4.ipynb` (thử gói, đã chạy lại với B2 mới), `model/notebooks/upload-goi-pi4-huggingface.ipynb` (đóng gói + upload thư mục).

## 5. Hugging Face

Repo `quinha10/pi4-pill-counting-captured5`, thư mục `pill-ai-pi4/`. Upload dạng **thư mục**, không tar.gz (đã xóa tar.gz cũ). Bản mới nhất đã upload: commit Hub `e72e54869bad5926b137fcd616063cdd77d4407a` (ứng với git `c7e5935`).

Upload bằng cách chạy mọi ô code của notebook upload (cần đăng nhập Hugging Face của người dùng). Member cập nhật bằng cách chạy lại lệnh `hf download ... --include "pill-ai-pi4/*" --local-dir .`; chỉ file đã đổi được tải. Lệnh tải gọn 3 model mặc định nằm trong README.

## 6. Trạng thái dở dang

1. Mục "Tải gọn (chỉ 3 model mặc định)" trong `README.md` đã commit nhưng **chưa upload**: README của `pill-ai-pi4/` trên Hub là bản cũ. Chạy lại notebook upload để cập nhật.
2. Gói NCNN thử nghiệm: mã nguồn ở `model/deploy/pi4_ncnn/` (có `camera.py` frame-diff gating, ngân sách ROI mặc định 2, ConvNeXt, cascade kiểm lỗi). File model NCNN không nằm trong git; bản đầy đủ ở thư mục Hub `pill-ai-pi4-ncnn/`, upload thủ công. Chuyển đổi model: `convert.py`.
3. Các thay đổi khác trong repo (notebook, report, script ngoài gói Pi) chưa theo dõi; **không commit chung** với gói Pi trừ khi người dùng yêu cầu.

## 7. Việc có thể làm tiếp (chỉ làm khi người dùng yêu cầu)

- Thêm cờ `--defect-threshold` để đổi ngưỡng kiểm lỗi mà không sửa `metadata.json`. Hiện muốn thử 0,50 phải sửa `defect_threshold` trong `metadata.json`.
- Sửa nhỏ: trường `defect_input` trong `metadata.json` vẫn ghi `[1,3,224,224]` (do `export.py` cũ ghi cho V2-S), runtime không đọc nó; B2 dùng 256 px, ghi ở `defect_models.effnet_b2.image_size`.
- `export.py` không tự tạo B2/DINOv2-S/MobileCLIP2-S0/YOLO11n; dựng bundle từ đầu phải chạy thêm các script export tương ứng (README có hướng dẫn).
- Ô "kiểm tra đóng gói" trong notebook thử nghiệm so với `.tar.gz` cũ nên luôn báo "CẦN ĐÓNG GÓI LẠI"; có thể đổi sang `check_sync_folder`.

## 8. Chưa đo / không được khẳng định

- **Chưa đo gì trên Pi 4 thật**: tốc độ, RAM đỉnh, độ chính xác trên ảnh camera Pi. Mọi con số thời gian là từ PC CPU.
- Kiểm tra parity chỉ đối chiếu ONNX với `.pt`. Các ảnh captured dùng để thử nằm trong dữ liệu fine-tune nên chỉ là kiểm tra hồi quy, không chứng minh chất lượng trên ảnh mới.
- Chưa có nhãn từng viên cho ảnh nhiều viên, nên chưa biết model nhận diện hay kiểm lỗi nào đúng hơn trên cảnh nhiều viên. B2 nb25_s2 báo ít DEFECTIVE hơn B2 seed 5 (15 so với 21 trên 45 viên của 5 ảnh `9-vien`), chưa rõ là bớt báo nhầm hay bỏ sót.
- Ngưỡng 0,40 kế thừa từ lúc huấn luyện, chưa kiểm chứng lại trên camera Pi. Gói không điều khiển motor/servo/cổng thả; `NORMAL` không phải lệnh cho phép thả thuốc.

## 9. Quy ước làm việc với người dùng

- Người dùng nói tiếng Việt; trả lời và viết README bằng tiếng Việt.
- Chỉ commit/upload khi được yêu cầu; hỏi trước khi `git push`.
- Không thêm model hay tùy chọn mới mà không giữ lựa chọn cũ (người dùng luôn yêu cầu giữ bản trước).
- Commit kèm dòng `Co-Authored-By` theo hướng dẫn của harness.
