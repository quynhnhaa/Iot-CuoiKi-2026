# Thử nghiệm các model Recognizer mới và Logic xử lý kết hợp (2026-12-04)

**Mục tiêu:** Tìm kiếm kiến trúc và logic suy luận cho tầng **Recognizer** vừa nhanh hơn nhiều so với `dinov2_small` (`62,86 ms` PC ORT), vừa đạt hoặc vượt độ chính xác của `mobileclip2_s0` / `dinov2_small` trên VAIPE 11 lớp (`2.524` ROI validation) và `captured5` (`30` frame test + `139` crop từ `14` ảnh `multipill`).

---

## 1. So sánh các model Recognizer đơn lẻ

| Model | Input | Tham số (cap5) | ONNX (MiB) | PC ORT (ms) | VAIPE11 Val Acc / F1 | Cap5 30f | Multipill đồng thuận Base / Small (139) |
|---|---|---:|---:|---:|---|---:|---|
| `dinov2_base` *(trong gói Pi)* | 336 | 87,77M | 335,0 | ~247,5 *(PyTorch)* | 98,10% / 96,10% | 30/30 | 139 / 119 |
| `dinov2_small` *(mặc định Pi)* | 336 | 22,35M | 85,39 | 62,86 | 98,06% / 95,70% | 30/30 | 119 / 139 |
| `mobileclip2_s0` *(nhẹ sẵn Pi)* | 256 | 11,68M | 44,76 | 14,11 | 97,39% / 94,21% | 30/30 | 116 / 128 |
| **`convnext_nano`** *(288 px, mới)* | 288 | 15,29M | 58,40 | **20,97** | **97,46% / 95,20%** | 30/30 | **121** / 123 |
| **`dinov2_small_224`** *(224 px, mới)* | 224 | 22,35M | 84,90 | 31,67 | 97,46% / 94,60% | 30/30 | 115 / 125 |
| **`convnext_femto`** *(336 px, mới)* | 336 | **5,04M** | **19,29** | **9,94** | 96,91% / 94,42% | 30/30 | 114 / 126 |
| **`convnext_femto`** *(288 px, `lr=1e-4`)* | 288 | **5,04M** | **19,29** | **6,92** | 97,23% / 94,17% | 30/30 | 118 / **130** |
| `convnext_femto` *(224 px, `lr=3e-5`)* | 224 | 5,04M | 19,29 | 4,43 | 96,95% / 93,73% | 30/30 | — |
| `mobilenetv4_hybrid_medium` | 224 | 10,46M | 39,90 | 4,49 | 95,52% / 91,34% | 30/30 | — |
| `efficientformerv2_s1` | 224 | 5,86M | 22,35 | 4,68 | 93,78% / 89,60% | 28/30 | — |

---

## 2. Kết quả thử các Logic xử lý kết hợp (VAIPE 11 validation, `2.524` ROI)

### A. TTA 2 góc (`orig + hflip`) & 4 góc (`orig + hflip + vflip + rot180`)
- TTA **không mang lại lợi ích rõ rệt** ở tầng Recognizer (ví dụ `convnext_femto_288` tta1 `94,60%` vs tta2 `94,16%` / tta4 `94,50%`; `convnext_nano_288` tta1 `95,10%` vs tta4 `94,95%`; chỉ `dinov2_small_224` nhích nhẹ `94,83% → 94,91%` ở tta2) trong khi làm chậm 2–4×. Không khuyến nghị bật TTA cho Recognizer.

### B. Cascade 2 bước (`Model nhẹ → dinov2_small_336` khi `max_prob < gate`)
Chỉ gọi `dinov2_small_336` (`62,86 ms`) cho các mẫu mà model nhanh dự đoán chưa đủ chắc chắn (`p_max < 0,95`), còn lại ~92–97% viên chỉ chạy model nhanh:

| Cấu hình Cascade | Tỷ lệ gọi `dinov2_small` | PC ORT trung bình ước tính | VAIPE11 Acc | VAIPE11 Macro F1 | So với `dinov2_small` (98,06% / 95,70%) |
|---|---:|---:|---:|---:|---|
| **`convnext_femto_288 → dinov2_small_336`** (`p < 0,95`, mean) | 7,57% | **~11,7 ms** *(nhanh 5,4×)* | 98,02% | 95,50% | Gần ngang `dinov2_small` |
| **`convnext_femto_336 → dinov2_small_336`** (`p < 0,95`, mean) | 6,58% | **~14,1 ms** *(nhanh 4,5×)* | **98,10%** | **95,92%** | **Vượt `dinov2_small`**, gần `dinov2_base` |
| **`convnext_nano_288 → dinov2_small_336`** (`p < 0,95`, replace) | **5,59%** | ~24,5 ms *(nhanh 2,6×)* | **98,42%** | **96,56%** | **Vượt cả `dinov2_base` (96,10%)** |
| **`mobileclip2_s0 → dinov2_small_336`** (`p < 0,95`, replace, *sẵn trong gói Pi*) | **2,93%** | **~16,0 ms** *(nhanh 3,9×)* | 97,78% | 95,13% | Tăng +0,92 F1 so với `mobileclip2_s0` đơn lẻ |

---

## 3. Đề xuất cho tầng Recognizer
1. **Nhanh nhất, nhẹ nhất (1 model):** **`convnext_femto` (288 px hoặc 336 px)** — chỉ **19,29 MiB** ONNX, **6,92–9,94 ms** PC ORT (**nhanh hơn 6,3–9,1×** `dinov2_small`), đạt 94,17–94,42% F1 VAIPE11 và 30/30 `captured5`.
2. **Đơn lẻ chất lượng tiệm cận DINOv2-S:** **`convnext_nano` (288 px)** — **97,46% acc / 95,20% F1**, đồng thuận cao nhất với `dinov2_base` trên `multipill` (`121/139`), chạy **20,97 ms** (nhanh hơn 3,0× `dinov2_small`).
3. **Dùng ngay không cần thêm file ONNX mới:** **`Cascade(mobileclip2_s0 → dinov2_small_336, p < 0,95)`** — tăng F1 lên `95,13%` với chỉ `2,93%` số viên phải gọi `dinov2_small`.
4. **Chất lượng đỉnh vượt cả `dinov2_base`:** **`Cascade(convnext_femto_336 → dinov2_small_336)`** (`95,92% F1`, ~14,1 ms TB) hoặc **`Cascade(convnext_nano_288 → dinov2_small_336)`** (`96,56% F1`, ~24,5 ms TB). *(Lưu ý RAM Pi 4 nếu giữ đồng thời 2 session ONNX trong `Predictor`.)*
