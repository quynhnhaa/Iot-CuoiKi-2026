# Hiệu chuẩn confidence/NMS cho đếm ảnh

Được thực hiện theo yêu cầu giảm đếm thừa và xử lý viên chạm nhau/mảnh nhỏ.

1. Test NMS giữ mảnh nhỏ, lọc khung trùng, chọn cấu hình chỉ từ validation.
2. Xuất candidates trước NMS từ model YOLOv7 hiện tại (weights field=model, size640), floor .01, lưu NPZ không pickle, metadata hash checkpoint/annotations. Tọa độ chưa clip để NMS không đổi IoU ở biên ảnh.
3. Grid confidence .10,.15,.20,.25,.30,.40,.50,.60,.70 và NMS .35,.45,.55,.65,.75 trên validation1421ảnh. Chọn lexicographic exact_objects, exact_count, ít FP+FN, gần mặc định .25/.45. Không train weights trong bước này.
4. Khóa selection.json rồi đánh giá test1422ảnh: chỉ baseline .25/.45 và cấu hình đã chọn; cùng cache/model/protocol, không chọn lại bằng test. Lưu report từng ảnh và các thay đổi baseline/selected.
5. Cập nhật notebook đếm với grid, params và kết quả mới; không đổi mặc định CLI/pipeline máy nếu chưa thấy lợi ích rõ.
6. Kiểm kê ca nhỏ/chồng bbox chỉ làm proxy chẩn đoán; camera cần nhãn thật để nói về viên chạm/mảnh nhỏ. Không tự train segmentation khi chưa có nhãn tương ứng.
