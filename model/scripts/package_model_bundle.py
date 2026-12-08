"""Dong goi model AI thanh mot tep .tar.gz chuan de phat hanh OTA cho Raspberry Pi.

Vi du su dung:
    # Dong goi thu muc chua trong so (.onnx/.pt) va config.json:
    python model/scripts/package_model_bundle.py \
        --version 1.0.0 \
        --input-dir model/runs/export_v1 \
        --targets MC-064,MC-091 \
        --notes "Ban model dau tien"

    # Tao nhanh goi mau (demo) de kiem thu luong OTA truoc khi co trong so that:
    python model/scripts/package_model_bundle.py --version 1.0.0 --demo
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / 'model' / 'runs' / 'bundles'


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def validate_version(version: str) -> str:
    cleaned = version.strip()
    if not VERSION_RE.match(cleaned):
        raise ValueError(
            f'Phien ban "{version}" khong hop le. Chi dung chu, so, dau cham, gach ngang, gach duoi.'
        )
    return cleaned


def _validate_archive_relpath(name: str) -> str:
    if not name or name.startswith('/') or '\\' in name or ':' in name or name == 'manifest.json':
        raise ValueError(f'Ten tep trong goi khong hop le: {name!r}')
    pure = PurePosixPath(name)
    if pure.is_absolute() or '..' in pure.parts or any(part in ('', '.') for part in pure.parts):
        raise ValueError(f'Ten tep trong goi khong hop le: {name!r}')
    return pure.as_posix()


def collect_input_files(input_dir: Path) -> dict[str, Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f'Khong tim thay thu muc dau vao: {input_dir}')

    files: dict[str, Path] = {}
    root = input_dir.resolve()
    for path in sorted(input_dir.rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Khong chap nhan symlink trong thu muc model: {path}')
        if not path.is_file():
            continue
        resolved = path.resolve()
        if root not in resolved.parents:
            raise ValueError(f'Tep nam ngoai thu muc dau vao: {path}')
        rel = path.relative_to(input_dir).as_posix()
        if rel in ('manifest.json', 'evaluation.json', 'smoke_tests.json'):
            continue
        files[_validate_archive_relpath(rel)] = path

    if not files:
        raise ValueError(f'Thu muc {input_dir} khong co tep nao de dong goi.')
    return files


def build_demo_files(version: str, targets: list[str]) -> dict[str, bytes]:
    """Tao bo file gia lap nhe de kiem thu toan bo luong OTA tren PC va Pi."""
    config = {
        'bundle_kind': 'demo',
        'version': version,
        'detector': {'file': 'detector.stub', 'img_size': 640, 'conf_threshold': 0.25},
        'recognition': {'file': 'recognition.stub', 'targets': targets or ['MC-064', 'MC-091']},
        'defect': {'file': 'defect.stub', 'threshold': 0.40},
    }
    return {
        'config.json': (json.dumps(config, ensure_ascii=False, indent=2) + '\n').encode('utf-8'),
        'detector.stub': f'demo-detector-weights-{version}\n'.encode('utf-8'),
        'recognition.stub': f'demo-recognition-weights-{version}\n'.encode('utf-8'),
        'defect.stub': f'demo-defect-weights-{version}\n'.encode('utf-8'),
    }


def _ncnn_stem(name: str) -> str | None:
    for suffix in ('.ncnn.param', '.ncnn.bin'):
        if name.endswith(suffix) and len(name) > len(suffix):
            return name[: -len(suffix)]
    return None


def _validate_smoke_tests(smoke_tests: list[dict], available_files: set[str]) -> list[dict]:
    if not isinstance(smoke_tests, list):
        raise ValueError('smoke_tests phai la mang cac doi tuong JSON')
    validated: list[dict] = []
    for index, case in enumerate(smoke_tests):
        if not isinstance(case, dict):
            raise ValueError(f'Phan tu smoke_tests[{index}] phai la doi tuong JSON')
        model_rel = str(case.get('model', '')).strip()
        input_rel = str(case.get('input', '')).strip()
        runtime = str(case.get('runtime') or 'onnx').strip().lower()
        if runtime == 'ncnn':
            stem = _ncnn_stem(model_rel)
            if stem is None:
                raise ValueError(f'smoke_tests[{index}].model phai la tep .ncnn.param/.ncnn.bin hop le')
            for half in (stem + '.ncnn.param', stem + '.ncnn.bin'):
                if half not in available_files:
                    raise ValueError(f'smoke_tests[{index}] thieu tep NCNN trong goi: {half}')
        elif runtime == 'onnx':
            if not model_rel or not model_rel.lower().endswith('.onnx'):
                raise ValueError(f'smoke_tests[{index}].model phai la tep .onnx hop le')
        else:
            raise ValueError(f'smoke_tests[{index}].runtime khong ho tro: {runtime!r}')
        if not input_rel or not input_rel.lower().endswith('.npy'):
            raise ValueError(f'smoke_tests[{index}].input phai la tep .npy hop le')
        if model_rel not in available_files:
            raise ValueError(f'smoke_tests[{index}] tro toi model khong co trong goi: {model_rel}')
        extra = case.get('extra_inputs') or []
        if not isinstance(extra, list):
            raise ValueError(f'smoke_tests[{index}].extra_inputs phai la mang')
        npy_refs = [input_rel, *[str(item).strip() for item in extra]]
        if case.get('expected_output'):
            npy_refs.append(str(case['expected_output']).strip())
        for ref in npy_refs:
            if not ref.lower().endswith('.npy'):
                raise ValueError(f'smoke_tests[{index}] tep du lieu phai la .npy: {ref}')
            if ref not in available_files:
                raise ValueError(f'smoke_tests[{index}] tro toi input khong co trong goi: {ref}')
        validated.append(case)
    return validated


def package_bundle(
    *,
    version: str,
    files: dict[str, bytes | Path],
    output_path: Path,
    targets: list[str] | None = None,
    notes: str | None = None,
    min_agent_version: str = '1.0.0',
    bundle_kind: str = 'production',
    deployment_scope: str = 'academic_experiment_only',
    evaluation: dict | None = None,
    smoke_tests: list[dict] | None = None,
) -> dict:
    version = validate_version(version)
    if bundle_kind not in ('production', 'demo'):
        raise ValueError(f'bundle_kind khong hop le: {bundle_kind!r}')
    output_path.parent.mkdir(parents=True, exist_ok=True)

    file_hashes: dict[str, str] = {}
    normalized_files: dict[str, bytes | Path] = {}
    for raw_name, content in sorted(files.items()):
        name = _validate_archive_relpath(raw_name)
        normalized_files[name] = content
        if isinstance(content, Path):
            file_hashes[name] = sha256_file(content)
        else:
            file_hashes[name] = sha256_bytes(content)

    validated_smoke_tests: list[dict] | None = None
    if bundle_kind != 'demo' and smoke_tests is not None:
        validated_smoke_tests = _validate_smoke_tests(smoke_tests, set(normalized_files))

    manifest: dict[str, object] = {
        'schema_version': 1,
        'version': version,
        'bundle_kind': bundle_kind,
        'deployment_scope': deployment_scope,
        'created_at': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        'min_agent_version': min_agent_version,
        'supported_targets': targets or [],
        'notes': notes or '',
        'files': file_hashes,
        'evaluation': None if bundle_kind == 'demo' else evaluation,
    }
    if validated_smoke_tests is not None:
        manifest['smoke_tests'] = validated_smoke_tests
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf-8')

    with tarfile.open(output_path, 'w:gz') as archive:
        manifest_info = tarfile.TarInfo(name='manifest.json')
        manifest_info.size = len(manifest_bytes)
        archive.addfile(manifest_info, io.BytesIO(manifest_bytes))

        for name in sorted(normalized_files):
            payload = normalized_files[name]
            if isinstance(payload, Path):
                archive.add(payload, arcname=name, recursive=False)
            else:
                info = tarfile.TarInfo(name=name)
                info.size = len(payload)
                archive.addfile(info, io.BytesIO(payload))

    return {
        'version': version,
        'output_path': str(output_path),
        'size_bytes': output_path.stat().st_size,
        'sha256': sha256_file(output_path),
        'file_count': len(normalized_files),
        'manifest': manifest,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Dong goi model AI thanh tep .tar.gz chuan OTA.')
    parser.add_argument('--version', required=True, help='Phien ban goi, vi du: 1.0.0')
    parser.add_argument('--input-dir', type=Path, default=None, help='Thu muc chua file model va config.json')
    parser.add_argument('--output', type=Path, default=None, help='Duong dan file .tar.gz dau ra')
    parser.add_argument('--targets', default='', help='Danh sach ma thuoc ho tro, cach nhau bang dau phay')
    parser.add_argument('--notes', default='', help='Ghi chu phien ban')
    parser.add_argument('--min-agent-version', default='1.0.0', help='Phien ban OTA agent toi thieu tren Pi')
    parser.add_argument(
        '--eval-report',
        type=Path,
        default=None,
        help='Duong dan evaluation.json sinh boi evaluate_recognition_bundle.py de nhung vao manifest.json',
    )
    parser.add_argument(
        '--smoke-tests',
        type=Path,
        default=None,
        help='Duong dan smoke_tests.json (mang cac ca smoke test ONNX + .npy de nhung vao manifest.json)',
    )
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Tao goi demo nhe (khong can trong so that) de kiem thu luong OTA',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    version = validate_version(args.version)
    targets = [item.strip() for item in args.targets.split(',') if item.strip()]

    evaluation: dict | None = None
    smoke_tests: list[dict] | None = None
    if args.demo:
        bundle_kind = 'demo'
        files: dict[str, bytes | Path] = build_demo_files(version, targets)
    else:
        bundle_kind = 'production'
        if args.input_dir is None:
            raise SystemExit('Can truyen --input-dir hoac dung --demo.')
        files = collect_input_files(args.input_dir)
        eval_path = args.eval_report or (args.input_dir / 'evaluation.json')
        if eval_path.is_file():
            evaluation = json.loads(eval_path.read_text(encoding='utf-8'))
        smoke_path = args.smoke_tests or (args.input_dir / 'smoke_tests.json')
        if smoke_path.is_file():
            smoke_tests = json.loads(smoke_path.read_text(encoding='utf-8'))

    output_path = args.output or (DEFAULT_OUTPUT_DIR / f'pill-model-v{version}.tar.gz')
    result = package_bundle(
        version=version,
        files=files,
        output_path=output_path,
        targets=targets,
        notes=args.notes,
        min_agent_version=args.min_agent_version,
        bundle_kind=bundle_kind,
        evaluation=evaluation,
        smoke_tests=smoke_tests,
    )
    print(f'Da dong goi thanh cong: {result["output_path"]}')
    print(f'Phien ban : {result["version"]}')
    print(f'Kich thuoc: {result["size_bytes"]} bytes ({result["file_count"]} tep + manifest.json)')
    print(f'SHA-256   : {result["sha256"]}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
