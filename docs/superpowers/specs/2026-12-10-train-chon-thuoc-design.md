# Chọn thuốc khi tạo yêu cầu train

## Mục đích

Hiện bấm "Gửi lệnh Train" thì job lấy mọi ảnh mẫu của mọi loại thuốc. Người dùng muốn chọn
loại thuốc nào được train, nhìn được ảnh mẫu trước khi gửi, và mặc định vẫn là tất cả.

## Phạm vi

- Có: popup chọn thuốc mở từ nút train hiện có; job lưu danh sách thuốc đã chọn; dataset,
  thông tin job gửi worker và kiểm tra nhãn khi worker nộp gói đều theo danh sách đó;
  xem ảnh mẫu lớn.
- Không: sửa `train_worker.py`, code train, Pi, OTA. Không chọn từng ảnh (chỉ chọn theo loại).
- Phải tránh: model bị chặn xuất bản vì kiểm tra nhãn vẫn đòi đủ mọi loại; job cũ đổi nghĩa.

## Cách làm đã chọn

Làm ngay ở nút train hiện có (đổi tên "Chọn thuốc & train…"), không thêm nút thứ hai:
một nút là trường hợp "chọn tất cả" của nút kia, hai nút chỉ gây phân vân. Lọc ở phía web
(dataset.zip và thông tin claim), vì worker và code train đã đọc lớp từ `dataset_manifest.json`.

## Thiết kế

**Dữ liệu.** `training_jobs.target_ids_json TEXT NULL` (thêm qua `schema_upgrade.ADDED_COLUMNS`,
tự bổ sung khi backend khởi động). `NULL` = mọi loại có ảnh (job cũ, hoặc client gọi API không
gửi trường mới). Job tạo từ popup luôn lưu danh sách tường minh, kể cả khi chọn hết: thuốc thêm
sau khi bấm train không lọt vào job mà người dùng không thấy.

**Tạo job** (`POST /api/training-jobs`, trường mới `target_ids: list[int] | None`):
- Bỏ trùng; tối đa 500 id.
- Mỗi id phải tồn tại và có ít nhất 1 ảnh, không thì 422 nêu mã thuốc.
- Số nhãn khác nhau (`recognition_label`, trống thì `code`) của các loại được chọn phải ≥ 2,
  không thì 422. Lý do: code train từ chối dưới 2 lớp; báo sớm tốt hơn để job chạy rồi lỗi.
- Kiểm tra số ảnh tối thiểu (`min_target_images`) tính trên các loại được chọn.

**Lọc theo job** (một hàm dùng chung): thông tin claim (`targets`), `dataset.zip`, và
`_required_job_target_labels` khi worker nộp gói. Mốc `started_at` giữ nguyên.

**Đọc job.** `TrainingJobRead.targets`: danh sách `{id, code, label}` của các loại đã chọn
(`null` = tất cả). Loại đã bị xoá sau đó không hiện. Bảng lịch sử hiện các mã thuốc dưới cột Model.

**Ảnh mẫu** (quyền như xem danh sách mẫu chuẩn):
- `GET /api/targets/{id}/images`: `[{id, original_name, created_at}]`.
- `GET /api/targets/{id}/images/{image_id}`: trả file ảnh; ảnh không thuộc loại đó thì 404;
  đường dẫn phải nằm trong thư mục ảnh mẫu.

**Giao diện.** Popup (dialog gốc của trình duyệt như popup nhật ký):
- Đầu popup: phiên bản, model; "Đã chọn x/y loại · n ảnh"; nút "Chọn tất cả", "Bỏ chọn tất cả".
- Mỗi loại một hàng: ô chọn, ảnh đại diện (ảnh đầu tiên), mã, tên, nhãn AI, số ảnh. Loại chưa
  có ảnh hiện mờ, không chọn được. Bấm cả hàng để chọn hoặc bỏ; bấm ảnh thì mở ảnh lớn.
- Ảnh lớn: popup riêng, nút trước/sau và phím mũi tên qua các ảnh của loại đó, Esc chỉ đóng ảnh.
- Ghi chú: model mới chỉ nhận các loại được chọn; xuất bản xuống Pi thì loại bỏ chọn không còn
  nhận ra được.
- Nút "Train n loại" bị khoá khi dưới 2 nhãn, kèm lý do. Lỗi từ server hiện trong popup, không đóng.

## Để người làm quyết

Bố cục CSS, cách tải ảnh đại diện (song song khi mở popup), chữ trong thông báo lỗi.
