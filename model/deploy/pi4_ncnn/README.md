# Gói Pi 4 chạy NCNN (bản thử nghiệm)

Cùng luồng xử lý với gói ONNX chỉ thay ONNX Runtime bằng NCNN.
`infer.py` trong gói này **khác gói ONNX** ở ngân sách ROI (xem mục "Ngân sách ROI").

| Tầng | Model trong gói | Tham số |
|---|---|---|
| Phát hiện | YOLO11n + ROI | mặc định |
| Nhận diện | DINOv2-S (336 px) | mặc định |
| Nhận diện | ConvNeXt-Femto (288 px) | `--recognizer convnext_femto` |
| Nhận diện | ConvNeXt-Nano (288 px) | `--recognizer convnext_nano` |
| Kiểm lỗi | EfficientNet-B2 | mặc định |
| Kiểm lỗi | EfficientNetV2-S | `--defect-model effnet_v2s` |
| Kiểm lỗi | Cascade B2 → V2-S | `--defect-model cascade_b2_v2s` |

Hai model ConvNeXt và tuỳ chọn cascade chỉ có trong gói NCNN và được đăng ký trong `infer_ncnn.py`, nên phải chạy bằng
`infer_ncnn.py` (hoặc `import infer_ncnn` rồi gọi `infer_ncnn.use_ncnn()` trước khi dùng `infer.Predictor`).
Có thể đặt `"recognizer": "convnext_femto"` trong `runtime-config.json`. Chọn `--detector yolov7`,
`mobileclip2_s0` hay `dinov2_base` sẽ báo thiếu file model.

## Tải gói

```bash
python3 -m venv download-venv
download-venv/bin/python -m pip install 'huggingface_hub>=0.34,<2'
download-venv/bin/hf download quinha10/pi4-pill-counting-captured5 --include "pill-ai-pi4-ncnn/*" --local-dir .
cd pill-ai-pi4-ncnn
```

Gói đầy đủ khoảng 284 MiB và không đụng tới thư mục `pill-ai-pi4/` (gói ONNX).

## Cài và chạy trên Pi 4

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python infer_ncnn.py --image anh.jpg --output ket-qua.json --annotated ket-qua.jpg
.venv/bin/python infer_ncnn.py --input-dir anh/ --output-dir ket-qua/
```

Tham số giống gói ONNX. `NCNN_FP16=1` bật tính FP16 (mặc định tắt, dùng FP32).

## Camera / video với frame-diff gating (`camera.py`)

Chỉ chạy AI khi cảnh **thay đổi rồi đứng yên**; khung đang chuyển động hoặc không đổi được bỏ qua.

```bash
.venv/bin/python camera.py --source 0 --output-dir ket-qua-camera/          # webcam USB, dừng bằng Ctrl+C
.venv/bin/python camera.py --source video.mp4 --output-dir ket-qua-video/
```

Mỗi lần chạy AI ghi `frame_<số>.json`, `frame_<số>.jpg` và một dòng vào `events.jsonl` (`trigger` là
`first`, `changed` hoặc `refresh`). Thư mục kết quả cũ bị ghi đè `events.jsonl`. Giữa hai lần chạy,
kết quả gần nhất là kết quả hiện hành. Nhận `--recognizer`, `--defect-model`, `--count-only`;
các tham số khác lấy từ `runtime-config.json`.

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `--pixel-threshold` | 25 | Điểm ảnh (khung thu nhỏ 160×120) lệch quá mức xám này là đã đổi |
| `--change-fraction` | 0.001 | Tỉ lệ điểm ảnh đổi so với lần xử lý trước để chạy lại (khoảng 19 điểm) |
| `--settle-fraction` | 0.001 | Mức đổi tối đa vẫn coi là đứng yên |
| `--settle-frames` | 5 | Số khung đứng yên tối thiểu |
| `--settle-seconds` | 0.5 | Thời gian đứng yên tối thiểu |
| `--refresh-seconds` | 30 | Chạy lại định kỳ khi cảnh đứng yên; 0 là tắt |
| `--no-gate` | tắt | Chạy AI trên mọi khung |
| `--no-annotated`, `--max-frames` | | Không ghi ảnh; dừng sau N khung |

Rung nhẹ của camera (tới 8 điểm ở khung 160×120) và thay đổi độ sáng đều toàn khung được bù trước khi so.

Giới hạn:
- Viên rất nhỏ trong khung, màu gần nền, có thể không vượt ngưỡng; khi đó chờ lần refresh.
- Khay chỉ có một viên mà viên đó bị xê dịch rất ít có thể bị coi là camera rung (số đếm không đổi).
- Bóng đổ cục bộ vẫn có thể kích hoạt thừa. Tay đứng yên quá 0,5 giây sẽ bị chụp.
- `--source <số>` dùng OpenCV: đã nhắm tới webcam USB; camera module CSI (libcamera) chưa được thử.

Đã thử trên PC với một video cầm tay 67 giây (4032 khung, 2160×2160, 60 fps): AI chạy 24 lần.
Trên ảnh nhiều viên, xoá giả lập từng viên (bằng inpaint): gate nhận ra 139/139.
Các ngưỡng được chọn trên chính dữ liệu này, cần kiểm lại trên camera thật. Chưa đo trên Pi 4.

## So tốc độ với gói ONNX

Chạy cả hai gói với `--input-dir` trên cùng một thư mục ảnh, rồi so `timing_ms` trong các file JSON
(bỏ ảnh đầu vì có thời gian nạp model).

## Đã kiểm tra (trên PC x86, chưa phải Pi)

14 ảnh nhiều viên (139 viên), so với gói ONNX: số đếm, hộp, nhãn lớp và nhãn NORMAL/DEFECTIVE trùng hết;
lệch xác suất lớn nhất khoảng 0,00001 (FP32) và 0,0001 (FP16). Các ảnh này thuộc dữ liệu đã dùng
fine-tune nên chỉ chứng minh NCNN khớp ONNX, không chứng minh độ chính xác trên ảnh mới.

Trên PC, NCNN **chậm hơn** ONNX Runtime (trung vị 1,36 s so với 0,93 s mỗi ảnh, 4 luồng).
Tốc độ và RAM trên Pi 4 **chưa đo**.

### Hai model ConvNeXt (trên PC, 139 viên)

| Nhận diện | Lệch nhãn NCNN so với ONNX | Giống nhãn của DINOv2-S |
|---|---|---|
| ConvNeXt-Femto 288 | 0 | 130/139 |
| ConvNeXt-Nano 288 | 0 | 123/139 |

"Giống DINOv2-S" không phải độ chính xác: các viên này không có nhãn từng viên.
Checkpoint: `captured5_convnext_femto_288_lr1e4_20261203` và `rec_v2_convnext_nano_288_cap5_20261204`.

## Cascade kiểm lỗi (`--defect-model cascade_b2_v2s`)

B2 chấm trước. Nếu `p1 < 0,25`: NORMAL. Ngược lại gọi thêm V2-S, DEFECTIVE khi `(p1+p2)/2 >= 0,45`.
Hai ngưỡng cố định trong `infer_ncnn.py` (không đọc `defect_threshold` của `metadata.json`).
JSON mỗi viên có `p_stage1`, `p_stage2` (null nếu không gọi tầng hai); `p_defect` là trung bình khi có tầng hai,
ngược lại là `p1`. Kết quả chung có `defect_cascade.stage2_calls` và `timing_ms.defect_stage2`.

Trên 14 ảnh nhiều viên (139 viên, PC, chưa có nhãn lỗi từng viên):

| Kiểm lỗi | Viên báo DEFECTIVE | Lệch nhãn NCNN so với ONNX |
|---|---|---|
| B2 (mặc định) | 57 | 0 |
| V2-S | 49 | 0 |
| Cascade | 51 (gọi tầng hai 63/139 viên) | 0 |

Riêng Betahistin cascade vẫn báo 41/50 viên, bằng B2. Cascade chậm hơn B2 đơn lẻ.

## Ngân sách ROI (`--roi-max-regions`, mặc định 2)

Gói ONNX chính cho tối đa 3 vùng nghi ngờ mỗi ảnh theo thứ tự phát hiện. Gói này mặc định **2**
(tối đa 3 lần gọi detector mỗi ảnh) và xử lý trước vùng có ứng viên yếu điểm cao nhất.
Ảnh có nhiều hơn 2 cụm viên dính nhau thì các cụm còn lại không được tách, có thể đếm thiếu
(`roi.budget_exhausted` trong JSON là `true`). Đặt `3` để nới, `1` để chặn thời gian chặt hơn.
Khi so tốc độ/số đếm với gói ONNX, nhớ hai gói khác luật này ở ảnh có nhiều cụm.
