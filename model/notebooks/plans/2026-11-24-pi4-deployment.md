# Raspberry Pi 4 single-image deployment

Người dùng đã yêu cầu triển khai và xác nhận cơ cấu có thể giữ viên đứng yên. Luồng: chụp ảnh, YOLOv7 tìm hộp, chỉ phân loại khi đúng một hộp, DINOv2 captured5 nhận diện, EfficientNetV2-S kiểm lỗi tùy chọn. Xuất JSON/ảnh, không điều khiển cơ cấu. Raspberry Pi OS 64-bit, ONNX Runtime CPU; chưa hứa thời gian thực.

## Implementation plan

- [x] Test first: geometry/crop parity, normalization, letterbox coordinate restoration, NMS, multiple/zero-box gate, input validation using small deterministic arrays.
- [x] Add standalone `model/deploy/pi4/infer.py` without torch/torchvision, supporting trusted local FP32 ONNX bundles, input image path, JSON and annotated image output, one session at a time to limit peak RAM.
- [x] Add `model/deploy/pi4/export.py` for PC-side export of detector, captured5 and defect; explicit two-input recognition metadata, strict weight loading, numerical ONNX/PyTorch parity validation on a real image.
- [x] Export and validate FP32 bundle in `model/runs/pi4/captured5_fp32`; provide runtime dependency files and README with exact copy/install/run commands.
- [x] Run unit tests, real-image export parity and standalone subprocess inference; record PC-only timings and untested Pi hardware limitation.

INT8/model replacement is deferred until Pi latency and accuracy are measured. No hardware motion changes. Existing unrelated work remains untouched.

Verification: 8 focused tests pass; real normal/defective images and empty/multiple-box gates pass on PC CPU. ONNX FP32 parity max abs errors: detector 0.004639 (rtol/atol 1e-3 passed), recognition 3.815e-6, defect 7.629e-6. Pi hardware RAM/latency remains unmeasured.
