# Plan: Huấn luyện & đánh giá 3 model gọn–nhanh cho Recognizer và Defect

**Spec:** `docs/superpowers/specs/2026-12-02-lightweight-recognizer-defect-design.md`

## Steps

1. **Extend Defect trainer & add unit test**
   - Add `mobilenetv4_conv_small` and `convnext_atto` to `build_student()` and CLI `--student` choices in `model/scripts/train_defect_student.py`.
   - Add a lightweight test in `model/tests/test_defect_student_arches.py` verifying forward shapes `(B, 2)` and ONNX export compatibility for the new architectures (with `pretrained=False`).
   - Run pytest on the new test.

2. **Create Recognizer trainer + evaluation script & unit test**
   - Create `model/scripts/train_lightweight_encoders_geo.py` supporting `convnext_femto`, `mobilenetv4_hybrid_medium`, and `efficientformerv2_s1` (VAIPE 11-class 20 epochs, validation-only selection, plus `--adapt-captured5` mode for 6-epoch `captured5` adaptation + 30-frame historical evaluation + ONNX export & PC CPU ORT latency).
   - Add `model/tests/test_lightweight_encoders_geo.py` verifying `pretrained=False` construction, forward shapes, `captured5` classifier swap & strict load, and ONNX parity.
   - Run pytest on the new test.

3. **Run Defect experiments on GPU & evaluate**
   - Train `mobilenetv4_conv_small`, `convnext_atto`, and `efficientnet_b0` with `train_defect_student.py` using the `effb2_aug_nb25_s2` recipe (`size=224`, `seed=2`, `--final`, `--captured all`, `--vaipe`, `--color-aug`, `--neighbor-p 0.25`, `--synth-p 0.3`).
   - Export each `final.pt` to ONNX FP32 inside its run directory, verify PyTorch ↔ ONNX parity, and evaluate on PharmaVision test (200), pillQC (192), VAIPE val false alarm, and PC CPU ORT latency.

4. **Run Recognizer experiments on GPU & evaluate**
   - Train `convnext_femto`, `mobilenetv4_hybrid_medium`, and `efficientformerv2_s1` on VAIPE 11-class (`20` epochs, `224 px`).
   - Adapt all 3 to `captured5` (`6` epochs), export ONNX FP32 inside `captured5_lightweight_20261202/`, verify parity, evaluate on the 30 historical frames, and measure PC CPU ORT latency.

5. **Compile comparison report**
   - Write `model/reports/lightweight-recognizer-defect-20261202.md` comparing all new models against current Pi 4 baselines (`dinov2_small`, `mobileclip2_s0`, `effnet_b2`) on params, ONNX size, PC CPU latency, and accuracy/recall/false-alarm metrics.
