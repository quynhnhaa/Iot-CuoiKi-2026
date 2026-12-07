# Pi 4 package: YOLO11n + ROI detector option

## Intent
Pi 4 package currently detects with YOLOv7 ONNX. User wants YOLO11n + automatic ROI refinement (from `model/notebooks/dem-thuoc-yolo11n-roi.ipynb`, `model/src/common/counting_roi.py`, `model/scripts/count_pills_nano.py`) as a selectable detector, default `yolo11n` + ROI. YOLOv7 stays available.

## Goals
- Same ONNX-Runtime-CPU-only runtime; no torch/ultralytics on Pi.
- One bundle with both `detector.onnx` (YOLOv7) and `detector_yolo11n.onnx`.
- Config keys `detector` (`yolo11n` default | `yolov7`) and `refine_roi` (default true) in `runtime-config.json`; CLI `--detector`, `--no-refine-roi`.
- Downstream (dust filter, recognition, defect, class counts) unchanged. JSON adds `baseline_count` and ROI events.

## Non-goals / anti-goals
- No Pi latency/accuracy claims (unmeasured). No auto upload/Pi sync. No retraining.

## Approaches
1. **Numpy re-implementation in `infer.py` + ONNX export of YOLO11n (chosen).** Matches existing standalone-Pi design (as `filter_dust`), with parity tests against `src/common/counting_roi.py`.
2. Install ultralytics on Pi: rejected (heavy, breaks ONNX-only design).
3. Replace YOLOv7 entirely: rejected (user wants it kept as option).

## Design
- `export.py`: export YOLO11n `best.pt` to fixed 640 ONNX, check equivalence vs `.pt`.
- `infer.py`: YOLO11n decode (`[1,5,N]`, no objectness, conf .05 candidates, NMS .45); ROI refinement (policy copied from `counting_roi.py`, max 3 crops, crop failure keeps original); feed final boxes into existing flow.
- `package.py` / bundle validation / README / tests / both notebooks updated.
- Verify ONNX YOLO11n vs `.pt` counts on multipill images.

## Left to builder
Exact ONNX export args, test fixtures, README wording.
