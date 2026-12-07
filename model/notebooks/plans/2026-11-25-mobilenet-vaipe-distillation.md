# MobileNetV3-Large on VAIPE 11 classes

User requests training on VAIPE first and comparing quality with existing DINOv2. Use same 6,984 train and 2,524 validation ROI/geometry records and teacher class order. Compare ImageNet-initialized MobileNetV3-Large with geometry fusion, CE-only and CE+KD, matched initialization/sampling/budget. Teacher is frozen dinov2_scale_aware_11class_v3, not captured5. Do not change current Pi bundle or captured5 weights.

- [x] Tests first: KD gradients/no teacher gradients, group split leakage, class mapping, deterministic augmentation/cache alignment, confusion metrics and student forward/checkpoint roundtrip.
- [x] Implement deterministic multi-view teacher-logit cache to keep GPU usage bounded; student 224, teacher 336, shared augmented field of view and geometry. CE+KL(T=4, alpha=.5) vs same student CE-only. 20 epochs, best checkpoint by validation macro-F1; no TTA in direct comparison.
- [x] Train both experiments on GPU with conservative memory allocation; existing GPU jobs must not be interrupted. Save progress/checkpoints and complete the fixed budget without selecting by test.
- [x] Evaluate best students and teacher on identical group-disjoint VAIPE test ROIs (11-class subset of existing 50-class test export, 2,439 ROIs); evaluate test only after checkpoint selection. Historical reused benchmark, not new camera evidence.
- [x] Compare accuracy, macro F1, each class and difficult pairs; model parameter/file size and PC CPU batch-1 latency, not Pi performance. Deliver report and reproducible notebook.

Reject duplicate group IDs across splits and do not use video/camera data for this stage. GPU memory is already in use by other jobs; use small teacher batches and CPU cache, free teacher before student training. Distillation is a hypothesis, not guaranteed to beat CE/teacher.

Completed: both arms trained 20 epochs; CE selected15, KD16. Test teacher95.12% accuracy/92.49% macro-F1; CE95.12%/91.04%; KD94.34%/90.52%. 6 tests passed; completed notebook executed; independent review passed. Current Pi package unchanged.
