# Chọn thuốc khi tạo yêu cầu train — kế hoạch

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Popup chọn loại thuốc (kèm ảnh mẫu) trước khi tạo job train; job chỉ dùng các loại đã chọn.

**Architecture:** Job lưu `target_ids_json`; một hàm lọc dùng chung cho claim, dataset.zip và kiểm tra nhãn khi nộp gói. Hai API ảnh mẫu mới. Frontend thêm `TrainTargetsDialog` và `ImageViewerDialog`.

**Tech Stack:** FastAPI + SQLAlchemy + pytest; React + TypeScript + CSS thuần.

**Spec:** `docs/superpowers/specs/2026-12-10-train-chon-thuoc-design.md`

## Global Constraints

- `NULL` trong `target_ids_json` = mọi loại có ảnh (hành vi cũ). Job từ popup luôn lưu danh sách tường minh.
- Nhãn lớp = `recognition_label.strip()`, trống thì `code.strip()`; điều kiện ≥ 2 nhãn khác nhau.
- `target_ids` tối đa 500 phần tử, bỏ trùng, giữ thứ tự id tăng dần khi lưu.
- Không sửa `model/`, `hardware-pi4/`, `device/`. Commit tiếng Việt, không chữ ký AI.

## Review Focus

- Loại thuốc bị xoá ảnh/xoá hẳn giữa lúc tạo và lúc worker nhận: claim/dataset chỉ bỏ loại đó, không lỗi 500.
- Hai loại trùng `recognition_label`: tính 1 nhãn, chọn đúng 2 loại này phải bị từ chối.
- Ảnh tải lên sau khi worker nhận job: không vào dataset (mốc `started_at` giữ nguyên).
- `image_id` thuộc loại khác, hoặc file mất trên đĩa: 404, không lộ đường dẫn.
- Popup: lỗi server (version trùng…) hiện trong popup, giữ lựa chọn; Esc ở ảnh lớn không đóng popup chọn thuốc.

---

### Task 1: Backend — lưu và lọc theo danh sách thuốc

**Files:** Modify `web/backend/app/models/training_job.py`, `app/schema_upgrade.py`, `app/schemas/training_job.py`, `app/api/training_jobs.py`. Test: `web/backend/tests/test_training_target_selection.py`.

**Interfaces — Produces:**
- `TrainingJob.target_ids_json: Mapped[str | None]` (Text).
- `TrainingJobCreate.target_ids: list[int] | None = Field(default=None, max_length=500)`.
- `TrainingJobTarget(BaseModel)`: `id: int, code: str, label: str`; `TrainingJobRead.targets: list[TrainingJobTarget] | None`.
- `job_target_ids(job) -> list[int] | None` (đọc JSON; hỏng/không phải list số → `None`… không: hỏng → `[]` để không train nhầm tất cả).
- `target_label(target) -> str`.

- [ ] Test: tạo job với `target_ids=[a,b]` (2 nhãn) → 201, `targets` đúng; claim chỉ trả a,b; dataset.zip chỉ có ảnh a,b; complete với gói `supported_targets` chỉ gồm nhãn a,b → 200 (loại c không bị đòi).
- [ ] Test 422: id không tồn tại; loại không có ảnh; 1 nhãn; 2 loại cùng `recognition_label`; danh sách rỗng.
- [ ] Test tương thích: không gửi `target_ids` → `targets is None`, claim gồm mọi loại có ảnh.
- [ ] Test: xoá ảnh của b sau khi tạo → claim chỉ còn a, không 500.
- [ ] Cài đặt; chạy toàn bộ `tests/` qua; commit.

### Task 2: Backend — API ảnh mẫu

**Files:** Modify `web/backend/app/api/targets.py`, `app/schemas/target.py`. Test: `tests/test_target_images.py` (thêm ca).

**Interfaces — Produces:** `GET /api/targets/{id}/images` → `list[TargetImageRead{id, original_name, created_at}]` (theo id tăng); `GET /api/targets/{id}/images/{image_id}` → `FileResponse` với `content_type` đã lưu. Quyền `require_reader`.

- [ ] Test: liệt kê đúng thứ tự; tải đúng bytes; image của loại khác → 404; file mất → 404; target không có → 404; chưa đăng nhập → 401.
- [ ] Cài đặt (kiểm tra đường dẫn nằm trong `target_images_dir`); chạy test; commit.

### Task 3: Frontend — popup chọn thuốc và xem ảnh lớn

**Files:** Create `web/frontend/src/components/TrainTargetsDialog.tsx`, `ImageViewerDialog.tsx`. Modify `src/lib/api.ts`, `src/pages/TargetsPage.tsx`, `src/styles/components.css`.

**Interfaces — Consumes:** Task 1, 2. **Produces:** `api.listTargetImages(id)`, `api.targetImagePath(targetId, imageId)`, `createTrainingJob({..., target_ids})`, type `TrainingJob.targets`.

- [ ] Nút "Chọn thuốc & train…" (khoá khi chưa nhập phiên bản) mở popup; popup gửi job, thành công thì đóng, reset form, toast như cũ; lỗi thì hiện trong popup.
- [ ] Bảng lịch sử: dưới tên model hiện mã các loại (hoặc "Tất cả" khi `targets === null`).
- [ ] `npm run build` qua (tsc + vite); thử trên trình duyệt với DB thật; commit.

### Task 4: Kiểm tra cuối

- [ ] Toàn bộ test backend, build frontend; thử luồng thật: tạo job 2 loại → worker nhận → dataset đúng lớp (xem log worker). Review cả nhánh bằng reviewer độc lập.
