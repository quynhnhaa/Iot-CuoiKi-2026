# Shared-runtime trial notebook and reproducible package refresh

User requested an ipynb equivalent to Pi package, with processing/algorithm changes reflected in rebuilt package. Design: import/reload exact infer.py, use CPU ONNX, display per-object and per-class outputs, optional dust comparison, source/config/model sync check, explicit tested rebuild and separate existing Hugging Face upload.

- [x] Test source snapshot packaging and persisted runtime config before implementation.
- [x] Add package.py allowlist/atomic archive/source manifest, runtime-config.json and CLI defaults/overrides.
- [x] Create thu-nghiem-goi-pi4.ipynb with shared code loading, image/folder tests, comparisons and rebuild cells.
- [x] Update README and uploader model card to reflect packaged settings.
- [x] Run tests, execute notebook on real image, compare with CLI, build and run from extracted archive.
- [x] Review and deliver artifact; no live Hub upload.

Changing a notebook display does not change inference. Algorithm changes belong in infer.py; ONNX model changes still require export/parity checks. PC timings are not Pi hardware benchmarks. Package creation is explicit after experimentation.

Verification: notebook-to-CLI per-object outputs identical on real image; dust comparison 10->9; actual notebook build executed; full archive extracted and runtime config/defaults/CLI overrides tested outside repo. Reviewer found no blockers. Missing explicit config now rejected; uploader requires config+manifest. No live Hub upload.
