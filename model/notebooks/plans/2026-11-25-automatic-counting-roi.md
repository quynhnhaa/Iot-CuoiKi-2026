# Automatic ROI refinement for per-frame pill counting

User approved implementation after the YOLO11n 640 camera diagnostic. Keep original weights and defaults; expose --refine-roi in a separate nano counting CLI.

- Base pass at 640, count confidence .25, NMS .45. Candidates .05–.25 only propose crops, never count directly.
- Propose a padded ROI when a weak smaller box lies mostly inside an accepted box with an offset center. No image filenames, ground-truth counts or manual crop coordinates enter inference.
- At most three crop passes. Require at least two confident, distinct boxes, bounded area ratios and sufficient exact union coverage of the original box.
- Replace the cluster rather than add detections to it. Check containment and IoU against retained detections. Failures retain original boxes and an audit event.
- Optional existing dust rule remains independent; camera experiment uses no dust filtering.
- Tests: coordinate mapping, preserved neighbors, duplicate/contained boxes, overlapping coverage, budget, crop exceptions, EXIF and weak-candidate exclusion.
- Evaluate all 14 multipill development images and fixed VAIPE validation. Do not claim independent camera accuracy or Raspberry Pi FPS. Update notebook and journal with evidence.
