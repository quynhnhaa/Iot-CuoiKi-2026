# Hai notebook sử dụng captured5

Đã thực hiện theo yêu cầu: mỗi encoder một notebook, ảnh/PIL EXIF/frameNumPyBGR/video, YOLOv7 residentCPU + classifier residentCPU/GPU; native preprocessing từ CapturedDataset. Nhận diện mọi box, counts theo5lớp, xuấtPNG/JSON vàMP4/JSONL.

- [x] Kiểm thử crop/geometry/counts/FPS vàcleanup.
- [x] Helper `model/scripts/infer_captured_small_encoders.py` dùng chung, không nhân bản thuật toán trong notebooks.
- [x] Tạo `su-dung-dinov2-small-captured5.ipynb`, `su-dung-mobileclip2-s0-captured5.ipynb`.
- [x] Cảhai thựcthi trên ảnhthật; smoke ảnh9viên mỗi model9boxes/countsum9; video2frames xuất/đọc lại2frames, JSONLindices0/2.
- [x] InvalidFPS được báo lỗi, validFPS/zero-detection video đã kiểmtra;10tests liênquan đạt; reviewkhôngblocker.

Không tracking/unique pill total, không defectclassifier hoặcunknown gate. Notebook phụthuộcrepo/checkpoints, chưa phảiONNXPi. GóiPi/Hub không đổi. MP4oddsize padding là cải tiến tùy chọn chưa thực hiện.
