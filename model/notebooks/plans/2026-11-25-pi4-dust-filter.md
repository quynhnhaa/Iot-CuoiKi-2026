# Optional dust suppression on Raspberry Pi 4

User approved: keep .25 confidence/.45 NMS and dust suppression disabled by default. If enabled, apply the shared context_dust_v1_development policy after NMS and before recognition. Retain raw detections/count and excluded candidates, show orange DUST? boxes and needs_dust_review, classify/count only retained objects. Do not retrain/re-export ONNX. Repackage local tar.gz and update upload notebook; no live upload in this task.

- [x] Reproduce missing behavior with tests; parity against shared filter including boundaries and random fixtures.
- [x] Add standalone policy, CLI --suppress-dust, pre-classification filter and JSON before/after values.
- [x] Real ONNX camera smoke and shared/runtime tests; check annotation.
- [x] Update README and both upload cells' model card; keep user's privacy/repo/auth settings.
- [x] Independent review; refresh reports and archive, validate new archive in upload notebook.

Heuristic is development-only, not a trained dust classifier; historical 14/14 fit is not independent validation. Pi hardware RAM/latency and camera deployment accuracy remain unverified.

Verification: 26 tests pass. Camera development smoke raw10 -> kept9 + one review candidate, 2 fragments retained; actual CLI and annotation checked. Reviewer found no blockers. Archive/runtime + notebook validation checked. No live Hub upload.
