# So sánh YOLO11n / YOLO26n cho Raspberry Pi 4

Người dùng yêu cầu chạy cả hai sau khi so với YOLOv7 tiêu chuẩn. Huấn luyện trên đúng split VAIPE one-class cũ, không dùng multipill train.

1. Kiểm tra group/image leakage và source hashes. Tải pretrained nano chính thức, giữ nguyên model cũ.
2. Smoke mỗi model: 32 ảnh train,16 val từ split gốc,1 epoch. Smoke không dùng báo chất lượng.
3. Full lần lượt mỗi model30 epoch,640,batch8,workers4,seed20261125,AdamW lr.001,patience0. YOLO26 dùng nms=False để chọn one-to-one; Ultralytics8.4.190 có API quantize/nms, không dùng half/end2end legacy args.
4. Best checkpoint do validation mAP của trainer chọn. Xuất predictions validation conf.001, chọn confidence từ grid định trước bằng exact_objects/exact_count; khóa trước test. YOLO11 NMS.45, YOLO26 native NMS-free.
5. Test VAIPE báo AP và đếm ở conf.25 và confidence validation chọn. Camera multipill14 là DEVELOPMENT đã xem trước; báo raw và dust heuristic, không coi là independent deployment test.
6. Export ONNX FP32 batch1 size640, shape/ORT-load smoke. Chuẩn bị NCNN nếu converter có sẵn; nếu chưa có ghi rõ chưa xuất. Không suy FPS Pi4 từ GPU hay CPU máy train.
7. Notebook riêng đọc suite-status, CSV train, validation/test/camera/export và so với YOLOv7. Chạy tuần tự, dừng nếu fail; có log và run manifests để resume.

## Trạng thái triển khai

Đã tải pretrained chính thức11n/26n; smoke cả hai qua train/inference/ONNX/ORT. Full suite đang chạy YOLO11n, sau đó tự đánh giá/export rồi YOLO26n. Notebook riêng đã thực thi.

Code review phát hiện edge resume sau final epoch/strip optimizer; đã xác minh với Ultralytics cục bộ, bổ sung resume_strategy và regression test, giữ nguyên tiến trình train đang chạy.
