"""Kiem thu kho (self-test) mot goi model OTA truoc khi cho chay that tren Raspberry Pi.

Kiem tra 3 lop:
  1. Toan ven tep: manifest.json hop le, du tep, khop SHA-256 tung tep.
  2. Nap model: kiem tra cu phap JSON va thu khoi tao onnxruntime.InferenceSession.
  3. Smoke test suy luan (neu manifest.json co muc `smoke_tests`): chay suy luan
     tren tep input mau (.npy) dong goi kem va assert nhan / hinh dang dau ra khop
     ky vong. Neu sai -> tra ma loi de ota_updater.py chan kich hoat / rollback.

Chay:
    python device/self_test.py --model-dir /opt/pill-counter/models/releases/v1.0.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
EXIT_BUNDLE_INVALID = 10


class BundleValidationError(RuntimeError):
    """Loi xac dinh cua goi model (sai SHA-256, thieu tep, ONNX hong hoac smoke test lech nhan)."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_safe(model_dir: Path, rel_name: str) -> Path:
    target = (model_dir / rel_name).resolve()
    root = model_dir.resolve()
    if root != target and root not in target.parents:
        raise BundleValidationError(f'Duong dan khong an toan trong manifest: {rel_name}')
    return target


def _run_onnx_smoke_test(model_dir: Path, case: dict) -> None:
    model_rel = str(case.get('model', '')).strip()
    input_rel = str(case.get('input', '')).strip()
    if not model_rel or not input_rel:
        raise BundleValidationError('Moi muc trong smoke_tests phai co "model" va "input"')

    model_path = _resolve_safe(model_dir, model_rel)
    input_path = _resolve_safe(model_dir, input_rel)
    if not model_path.is_file():
        raise BundleValidationError(f'Smoke test thieu model: {model_rel}')
    if not input_path.is_file():
        raise BundleValidationError(f'Smoke test thieu input mau: {input_rel}')

    if model_path.suffix.lower() != '.onnx':
        raise BundleValidationError(
            f'Smoke test chi ho tro model .onnx (khong the bo qua lang le "{model_rel}")'
        )
    if input_path.suffix.lower() != '.npy':
        raise BundleValidationError(f'Smoke test input phai la tep .npy: {input_rel}')

    try:
        import numpy as np  # type: ignore[import-not-found]
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError as error:
        raise RuntimeError(
            'Goi co smoke_tests cho .onnx nhung may chua cai onnxruntime/numpy'
        ) from error

    try:
        session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        input_name = session.get_inputs()[0].name
        arr = np.load(input_path, allow_pickle=False)
        outputs = session.run(None, {input_name: arr})
    except (MemoryError, OSError):
        raise
    except Exception as error:  # noqa: BLE001
        raise BundleValidationError(f'Smoke test {model_rel} khong chay duoc suy luan: {error}') from error

    if not outputs:
        raise BundleValidationError(f'Model {model_rel} khong tra ve dau ra nao')

    primary = outputs[0]
    if 'expected_shape' in case:
        expected_shape = tuple(case['expected_shape'])
        if tuple(primary.shape) != expected_shape:
            raise BundleValidationError(
                f'Smoke test {model_rel}: shape {tuple(primary.shape)} != {expected_shape}'
            )
    if 'expected_class_index' in case:
        predicted = int(np.argmax(primary))
        expected_idx = int(case['expected_class_index'])
        if predicted != expected_idx:
            raise BundleValidationError(
                f'Smoke test {model_rel}: du doan lop {predicted} != ky vong {expected_idx}'
            )


def verify_model_dir(model_dir: Path) -> str:
    manifest_path = model_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise BundleValidationError(f'Thieu manifest.json trong {model_dir}')

    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise BundleValidationError(f'manifest.json khong phai JSON UTF-8 hop le: {error}') from error
    if not isinstance(manifest, dict):
        raise BundleValidationError('manifest.json phai la doi tuong JSON')

    version = str(manifest.get('version', '')).strip()
    if not VERSION_RE.match(version):
        raise BundleValidationError('manifest.json thieu hoac sai dinh dang truong version')

    declared_files = manifest.get('files')
    if not isinstance(declared_files, dict) or not declared_files:
        raise BundleValidationError('manifest.json khong co danh sach files hop le')

    expected_resolved: set[Path] = {manifest_path.resolve()}
    for rel_name, expected_hash in declared_files.items():
        target = _resolve_safe(model_dir, rel_name)
        expected_resolved.add(target)
        if not target.is_file():
            raise BundleValidationError(f'Thieu tep {rel_name} trong goi model')
        expected = str(expected_hash).removeprefix('sha256:').strip().lower()
        actual = sha256_file(target)
        if actual != expected:
            raise BundleValidationError(f'Sai SHA-256 cho tep {rel_name}: cho {expected}, nhan {actual}')

        if target.suffix == '.json':
            try:
                json.loads(target.read_text(encoding='utf-8'))
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise BundleValidationError(f'Tep JSON {rel_name} bi hong: {error}') from error
        elif target.suffix == '.onnx':
            _try_load_onnx(target)

    actual_files = {p.resolve() for p in model_dir.rglob('*') if p.is_file() or p.is_symlink()}
    extra_files = sorted(str(p.relative_to(model_dir.resolve())) for p in (actual_files - expected_resolved))
    if extra_files:
        raise BundleValidationError(
            f'Thu muc model chua tep khong khai bao trong manifest.json: {", ".join(extra_files[:5])}'
        )

    smoke_tests = manifest.get('smoke_tests')
    if smoke_tests is not None:
        if not isinstance(smoke_tests, list):
            raise BundleValidationError('smoke_tests trong manifest.json phai la mang')
        for case in smoke_tests:
            if not isinstance(case, dict):
                raise BundleValidationError('Moi phan tu smoke_tests phai la doi tuong JSON')
            _run_onnx_smoke_test(model_dir, case)

    return version


def _try_load_onnx(onnx_path: Path) -> None:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    except (MemoryError, OSError):
        raise
    except Exception as error:  # noqa: BLE001
        raise BundleValidationError(f'Khong nap duoc model ONNX {onnx_path.name}: {error}') from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Kiem thu kho goi model OTA truoc khi kich hoat.')
    parser.add_argument('--model-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        version = verify_model_dir(args.model_dir)
    except BundleValidationError as error:
        print(f'SELF-TEST THAT BAI: {error}', file=sys.stderr)
        return EXIT_BUNDLE_INVALID
    except Exception as error:  # noqa: BLE001
        print(f'SELF-TEST LOI MOI TRUONG: {error}', file=sys.stderr)
        return 1
    print(f'SELF-TEST DAT: v{version} ({args.model_dir})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
