"""Nguon su that duy nhat (single source of truth) cho tien xu ly anh Recognition (FGVC-PIM).

Dung chung giua:
  - `model/scripts/train_recognition_pim.py` (train/validation PyTorch)
  - `model/scripts/run_train_and_export.py` (ghi giao uoc `recognition.preprocess` vao `config.json`)
  - `model/scripts/generate_onnx_smoke_tests.py` (sinh tensor `.npy` chuan xac cho smoke test ONNX)

Khong phu thuoc PyTorch o top-level de chay nhe tren CPU export va Raspberry Pi.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

DEFAULT_IMAGE_SIZE = 320
EVAL_RESIZE_SCALE = 1.125  # 320 * 1.125 = 360, khop chinh xac transforms.Resize((360, 360))
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def parse_input_size(raw: Any) -> tuple[int, int]:
    """Chuan hoa kich thuoc anh dau vao thanh (height, width) nguyen duong.

    Ho tro:
      - int: 320 -> (320, 320)
      - chuoi: "320", "320x320", "320,320" -> (320, 320)
      - list/tuple 2 phan tu: [320, 320] -> (320, 320)
    """
    if isinstance(raw, bool):
        raise ValueError(f'input_size khong hop le: {raw!r}')
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f'input_size phai > 0, nhan: {raw}')
        return raw, raw
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2 or any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in raw):
            raise ValueError(f'input_size dang mang phai gom 2 so nguyen duong [H, W], nhan: {raw!r}')
        return int(raw[0]), int(raw[1])
    if isinstance(raw, str):
        text = raw.strip().lower()
        if not text:
            raise ValueError('input_size rong')
        for sep in ('x', ','):
            if sep in text:
                parts = [p.strip() for p in text.split(sep)]
                if len(parts) != 2:
                    raise ValueError(f'input_size khong hop le: {raw!r} (vd: 320 hoac 320x320)')
                h, w = int(parts[0]), int(parts[1])
                if h <= 0 or w <= 0:
                    raise ValueError(f'input_size phai > 0, nhan: {raw!r}')
                return h, w
        size = int(text)
        if size <= 0:
            raise ValueError(f'input_size phai > 0, nhan: {raw!r}')
        return size, size
    raise ValueError(f'input_size khong hop le: {raw!r}')


def compute_eval_resize_hw(
    height: int,
    width: int,
    resize_scale: float = EVAL_RESIZE_SCALE,
) -> tuple[int, int]:
    """Tinh kich thuoc resize truoc khi center-crop (voi 320x320 -> 360x360)."""
    if height <= 0 or width <= 0:
        raise ValueError(f'Kich thuoc anh phai > 0, nhan: ({height}, {width})')
    if resize_scale < 1.0:
        raise ValueError(f'resize_scale phai >= 1.0, nhan: {resize_scale}')
    return int(round(height * resize_scale)), int(round(width * resize_scale))


def build_eval_preprocess_config(
    input_size: int | tuple[int, int] | None = None,
    *,
    resize_scale: float = EVAL_RESIZE_SCALE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> dict[str, Any]:
    """Tao khoi `recognition.preprocess` chuan de ghi vao `config.json`."""
    spec: dict[str, Any] = {
        'resize_scale': float(resize_scale),
        'crop': 'center',
        'color_space': 'RGB',
        'mean': [float(v) for v in mean],
        'std': [float(v) for v in std],
    }
    if input_size is not None:
        h, w = parse_input_size(input_size)
        rh, rw = compute_eval_resize_hw(h, w, resize_scale=resize_scale)
        spec['input_size'] = [h, w]
        spec['resize_size'] = [rh, rw]
    return spec


def preprocess_image_to_nchw(
    image_path: Path,
    height: int,
    width: int,
    *,
    resize_scale: float = EVAL_RESIZE_SCALE,
    resize_hw: tuple[int, int] | None = None,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
):
    """Tien xu ly 1 anh RGB thanh tensor float32 NCHW (1, 3, H, W) giong het validation cua PIM."""
    import numpy as np  # type: ignore[import-not-found]
    from PIL import Image, ImageOps  # type: ignore[import-not-found]

    resize_h, resize_w = resize_hw if resize_hw is not None else compute_eval_resize_hw(height, width, resize_scale)
    if resize_h < height or resize_w < width:
        raise ValueError(
            f'resize_size ({resize_h}x{resize_w}) nho hon input_size ({height}x{width})'
        )

    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw).convert('RGB')
        img = img.resize((resize_w, resize_h), Image.Resampling.BILINEAR)
        left = (resize_w - width) // 2
        top = (resize_h - height) // 2
        img = img.crop((left, top, left + width, top + height))
        arr = np.asarray(img, dtype=np.float32) / 255.0

    mean_arr = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean_arr) / std_arr
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)  # (1, 3, H, W)
