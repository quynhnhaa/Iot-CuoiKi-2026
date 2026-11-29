"""Kiem thu kho (self-test) mot goi model OTA truoc khi cho chay that tren Raspberry Pi.

Chay:
    python device/self_test.py --model-dir /opt/pill-counter/models/releases/v1.0.0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_dir(model_dir: Path) -> str:
    manifest_path = model_dir / 'manifest.json'
    if not manifest_path.is_file():
        raise RuntimeError(f'Thieu manifest.json trong {model_dir}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    version = str(manifest.get('version', '')).strip()
    if not version:
        raise RuntimeError('manifest.json thieu truong version')

    declared_files = manifest.get('files')
    if not isinstance(declared_files, dict) or not declared_files:
        raise RuntimeError('manifest.json khong co danh sach files hop le')

    for rel_name, expected_hash in declared_files.items():
        target = (model_dir / rel_name).resolve()
        if not str(target).startswith(str(model_dir.resolve())):
            raise RuntimeError(f'Duong dan khong an toan trong manifest: {rel_name}')
        if not target.is_file():
            raise RuntimeError(f'Thieu tep {rel_name} trong goi model')
        expected = str(expected_hash).removeprefix('sha256:').strip().lower()
        actual = sha256_file(target)
        if actual != expected:
            raise RuntimeError(f'Sai SHA-256 cho tep {rel_name}: cho {expected}, nhan {actual}')

        if target.suffix == '.json':
            json.loads(target.read_text(encoding='utf-8'))
        elif target.suffix == '.onnx':
            _try_load_onnx(target)

    return version


def _try_load_onnx(onnx_path: Path) -> None:
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return
    ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Kiem thu kho goi model OTA truoc khi kich hoat.')
    parser.add_argument('--model-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        version = verify_model_dir(args.model_dir)
    except Exception as error:  # noqa: BLE001
        print(f'SELF-TEST THAT BAI: {error}', file=sys.stderr)
        return 1
    print(f'SELF-TEST DAT: v{version} ({args.model_dir})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
