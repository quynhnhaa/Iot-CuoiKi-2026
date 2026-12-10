"""Tăng tương phản cục bộ (CLAHE trên kênh độ sáng) cho ảnh đưa vào YOLO: viên nằm lẻ ở vùng trên khay
(tối, ít gặp khi train) bị chấm điểm rất thấp, chỉnh sáng theo từng ô thì nhận được, YOLO vẫn chạy 1 lần.

Bọc quanh phiên chạy detector nên gói model giữ nguyên; nhận diện và kiểm lỗi vẫn cắt từ ảnh gốc."""
from pathlib import Path

import cv2
import numpy as np

CLIP_LIMIT = 2.0
GRID = (8, 8)


def enhance(tensor):
    """tensor [1, 3, H, W] RGB 0..1 (đầu vào YOLO) -> cùng dạng, đã tăng tương phản."""
    rgb = (tensor[0].transpose(1, 2, 0) * 255).round().astype(np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    lab[:, :, 0] = cv2.createCLAHE(CLIP_LIMIT, GRID).apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255


class ClaheSession:
    def __init__(self, session):
        self.session = session

    def run(self, feed):
        return self.session.run({k: enhance(v) for k, v in feed.items()})


def install(infer):
    """Gọi sau khi infer.open_session đã là bản NCNN."""
    opener = infer.open_session

    def open_session(path, threads):
        session = opener(path, threads)
        return ClaheSession(session) if Path(path).stem == "detector_yolo11n" else session

    infer.open_session = open_session
