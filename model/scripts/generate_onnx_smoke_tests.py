"""Tu dong sinh smoke_tests.json va tep dau vao mau .npy cho goi model ONNX.

Chay suy luan thuc bang onnxruntime tren 1-N anh mau (tu tap kiem thu co dinh hoac
danh sach anh truyen vao), luu tensor da tien xu ly ra `<export_dir>/smoke/*.npy` va
ghi `<export_dir>/smoke_tests.json` khop 100% voi hop dong cua:
  - `device/self_test.py`
  - `web/backend/app/services/quality_gate.py`
  - `model/scripts/package_model_bundle.py`

Vi du:
    python model/scripts/generate_onnx_smoke_tests.py \
      --export-dir model/runs/export_v1 \
      --dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv \
      --num-samples 2
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
import csv
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _find_recognition_onnx(export_dir: Path, explicit_model: str | None) -> str:
    root = export_dir.resolve()
    if explicit_model:
        rel = explicit_model.strip()
        candidate = (export_dir / rel).resolve()
        if root not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(f'Khong tim thay tep model ONNX trong EXPORT_DIR: {rel}')
        if candidate.suffix.lower() != '.onnx':
            raise ValueError(f'Smoke test chi ho tro model .onnx, nhan: {rel}')
        return candidate.relative_to(root).as_posix()

    config_path = export_dir / 'config.json'
    if config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding='utf-8'))
        rec = cfg.get('recognition')
        if isinstance(rec, dict) and isinstance(rec.get('file'), str):
            rel = rec['file'].strip()
            candidate = (export_dir / rel).resolve()
            if root in candidate.parents and candidate.is_file() and candidate.suffix.lower() == '.onnx':
                return candidate.relative_to(root).as_posix()

    for pattern in ('*recognition*.onnx', '*.onnx'):
        matches = sorted(p for p in export_dir.rglob(pattern) if p.is_file())
        if matches:
            return matches[0].resolve().relative_to(root).as_posix()

    raise FileNotFoundError(
        f'Khong tim thay tep .onnx nao trong {export_dir} de sinh smoke_tests.json'
    )


def _resolve_manifest_image_paths(manifest_path: Path, limit: int) -> list[Path]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Khong tim thay manifest anh mau: {manifest_path}')

    found: list[Path] = []
    seen_classes: set[str] = set()
    fallback: list[Path] = []
    with manifest_path.open('r', newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            raw_path = str(row.get('image_path') or row.get('crop_path') or '').strip()
            if not raw_path:
                continue
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                for base in (manifest_path.parent, REPO_ROOT):
                    if (base / candidate).is_file():
                        candidate = (base / candidate).resolve()
                        break
            if not candidate.is_file():
                continue

            cls_key = str(row.get('class_id') or row.get('target_code') or row.get('recognition_label') or '')
            if cls_key and cls_key not in seen_classes:
                seen_classes.add(cls_key)
                found.append(candidate)
                if len(found) >= limit:
                    return found
            else:
                fallback.append(candidate)

    for candidate in fallback:
        if len(found) >= limit:
            break
        found.append(candidate)
    return found


def _preprocess_image_to_nchw(image_path: Path, height: int, width: int):
    import numpy as np  # type: ignore[import-not-found]
    from PIL import Image, ImageOps  # type: ignore[import-not-found]

    with Image.open(image_path) as raw:
        img = ImageOps.exif_transpose(raw).convert('RGB')
        # Giong tien xu ly danh gia cua train_recognition_pim.py: resize nho hon mot chut roi center-crop
        resize_h = int(round(height * 1.125))
        resize_w = int(round(width * 1.125))
        img = img.resize((resize_w, resize_h), Image.Resampling.BILINEAR)
        left = max((resize_w - width) // 2, 0)
        top = max((resize_h - height) // 2, 0)
        img = img.crop((left, top, left + width, top + height))
        arr = np.asarray(img, dtype=np.float32) / 255.0

    mean = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)
    arr = (arr - mean) / std
    arr = np.transpose(arr, (2, 0, 1))  # HWC -> CHW
    return np.expand_dims(arr, axis=0).astype(np.float32)  # (1, 3, H, W)


def _infer_hw_from_onnx_input(shape: list[Any], default_size: int = 320) -> tuple[int, int]:
    if len(shape) == 4:
        h, w = shape[2], shape[3]
        if isinstance(h, int) and h > 0 and isinstance(w, int) and w > 0:
            return h, w
    return default_size, default_size


def generate_smoke_tests(
    *,
    export_dir: Path,
    model_rel: str | None = None,
    sample_images: list[Path] | None = None,
    dataset_manifest: Path | None = None,
    num_samples: int = 2,
    output_path: Path | None = None,
    runner: Callable[[Path, Any], Any] | None = None,
) -> list[dict[str, Any]]:
    """Sinh `smoke/*.npy` va `smoke_tests.json` tu model ONNX that va anh mau."""
    import numpy as np  # type: ignore[import-not-found]

    if num_samples < 1:
        raise ValueError('num_samples phai >= 1')

    resolved_model_rel = _find_recognition_onnx(export_dir, model_rel)
    model_path = (export_dir / resolved_model_rel).resolve()

    images: list[Path] = []
    if sample_images:
        for path in sample_images:
            if not path.is_file():
                raise FileNotFoundError(f'Khong tim thay anh mau smoke test: {path}')
            images.append(path.resolve())
    if not images and dataset_manifest is not None:
        images = _resolve_manifest_image_paths(dataset_manifest, limit=num_samples)
    if not images:
        raise ValueError(
            'Can truyen --sample-images hoac --dataset-manifest chua anh hop le de sinh smoke_tests.json'
        )
    images = images[:num_samples]

    if runner is None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                'Can cai dat onnxruntime va numpy de sinh smoke_tests.json tu model ONNX'
            ) from error
        session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        inp = session.get_inputs()[0]
        height, width = _infer_hw_from_onnx_input(list(inp.shape))

        def _ort_runner(_mpath: Path, tensor):
            outputs = session.run(None, {inp.name: tensor})
            if not outputs:
                raise RuntimeError(f'Model {resolved_model_rel} khong tra ve dau ra nao')
            return outputs[0]

        run_fn = _ort_runner
    else:
        height, width = 320, 320
        run_fn = runner

    smoke_dir = export_dir / 'smoke'
    smoke_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    for index, image_path in enumerate(images):
        tensor = _preprocess_image_to_nchw(image_path, height, width)
        primary_output = run_fn(model_path, tensor)
        npy_rel = f'smoke/recognition_sample_{index}.npy'
        np.save(export_dir / npy_rel, tensor)
        cases.append(
            {
                'model': resolved_model_rel,
                'input': npy_rel,
                'expected_shape': [int(dim) for dim in primary_output.shape],
                'expected_class_index': int(np.argmax(primary_output)),
            }
        )

    out = output_path or (export_dir / 'smoke_tests.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return cases


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Tu dong sinh smoke_tests.json va tep .npy mau cho goi model ONNX.'
    )
    parser.add_argument('--export-dir', type=Path, required=True, help='Thu muc chua .onnx da xuat')
    parser.add_argument('--model', default=None, help='Duong dan tuong doi tep .onnx trong EXPORT_DIR')
    parser.add_argument(
        '--dataset-manifest',
        type=Path,
        default=None,
        help='Tep CSV tap test/train (co cot image_path hoac crop_path) de chon anh mau',
    )
    parser.add_argument(
        '--sample-images',
        type=Path,
        nargs='*',
        default=None,
        help='Danh sach tep anh mau truc tiep de tao .npy',
    )
    parser.add_argument('--num-samples', type=int, default=2, help='So ca smoke test can sinh (mac dinh 2)')
    parser.add_argument('--output', type=Path, default=None, help='Duong dan smoke_tests.json dau ra')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cases = generate_smoke_tests(
        export_dir=args.export_dir,
        model_rel=args.model,
        sample_images=args.sample_images,
        dataset_manifest=args.dataset_manifest,
        num_samples=args.num_samples,
        output_path=args.output,
    )
    out = args.output or (args.export_dir / 'smoke_tests.json')
    print(f'[SMOKE-GEN] Da sinh {len(cases)} ca smoke test tai {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
