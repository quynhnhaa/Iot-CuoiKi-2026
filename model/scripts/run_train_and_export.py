"""Script cau noi giua train_worker.py va nhanh train/export trong model/.

Nhan dung giao uoc bien moi truong ma `model/scripts/train_worker.py` truyen vao:
  - DATASET_DIR    : thu muc chua `dataset_manifest.json` va anh mau da tai tu Web
  - EXPORT_DIR     : thu muc dich de ghi trong so (.onnx/.pt) va `config.json`
  - TARGET_VERSION : phien ban model can xuat (vd: 1.2.0)

Cach dung:
  # 1. Dung truc tiep lam --train-cmd cho train_worker.py (co du co eval + auto smoke_tests + giao uoc config.json):
  python model/scripts/train_worker.py \
    --server-url http://192.168.1.20:8000 \
    --api-key "<TRAINER_API_KEY>" \
    --train-cmd "python model/scripts/run_train_and_export.py --weights-dir model/runs/exported_onnx --recognition-file recognition.onnx --detector-file detector.onnx --defect-file defect.onnx --input-size 320 --class-order 64,91,89,99,51,46,10 --eval-predictions model/runs/exported_onnx/eval_predictions.csv --eval-dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv --eval-dataset-id vaipe_golden_val --auto-smoke-tests"

  # 2. Hoac goi kem 1 lenh train tuy chinh xuat .onnx vao EXPORT_DIR (script nhan PREPARED_MANIFEST_CSV, EXPORT_DIR, TARGET_VERSION):
  #    Luu y: `train_recognition_pim.py` hien chi chay cho 7 lop VAIPE co dinh va yeu cau `--run-name` (khong tu doc PREPARED_MANIFEST_CSV / xuat ONNX),
  #    nen chi truyen script train hoac export phu hop giao uoc EXPORT_DIR, hoac dung --weights-dir kem cac tep .onnx da xuat san.
  python model/scripts/run_train_and_export.py \
    --trainer-cmd "python path/to/custom_train_and_export_onnx.py" \
    --weights-dir model/runs/exported_onnx \
    --recognition-file recognition.onnx \
    --detector-file detector.onnx \
    --defect-file defect.onnx \
    --input-size 320 \
    --class-order 64,91,89,99,51,46,10 \
    --eval-predictions model/runs/exported_onnx/eval_predictions.csv \
    --eval-dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv \
    --eval-dataset-id vaipe_golden_val \
    --auto-smoke-tests
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_SRC_DIR = REPO_ROOT / 'model' / 'src'
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from recognition.preprocess import build_eval_preprocess_config, parse_input_size  # noqa: E402

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
WEIGHT_EXTENSIONS = {'.onnx', '.pt', '.pth'}
RESERVED_METADATA_FILES = {'manifest.json', 'evaluation.json', 'smoke_tests.json'}


def prepare_dataset_csv(dataset_dir: Path) -> tuple[Path, list[dict], list[str]]:
    manifest_path = dataset_dir / 'dataset_manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Khong tim thay {manifest_path}')

    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    images = manifest.get('images') or []
    if not images:
        raise ValueError('dataset_manifest.json khong co anh nao de train')

    root = dataset_dir.resolve()
    valid_rows: list[dict] = []
    targets_seen: list[str] = []
    for entry in images:
        rel_file = str(entry.get('file', '')).strip()
        if not rel_file or rel_file.startswith('/') or '\\' in rel_file or ':' in rel_file:
            raise ValueError(f'Duong dan anh khong an toan trong dataset_manifest.json: {rel_file!r}')
        img_path = (dataset_dir / rel_file).resolve()
        if root not in img_path.parents:
            raise ValueError(f'Duong dan anh vuot ra ngoai DATASET_DIR: {rel_file!r}')
        if not img_path.is_file():
            raise FileNotFoundError(f'Thieu anh mau: {img_path}')
        code = str(entry.get('target_code', '')).strip()
        rec_label = str(entry.get('recognition_label') or '').strip() or code
        if rec_label and rec_label not in targets_seen:
            targets_seen.append(rec_label)
        valid_rows.append(
            {
                'target_id': entry.get('target_id'),
                'target_code': code,
                'target_name': entry.get('target_name', ''),
                'recognition_label': rec_label,
                'image_path': str(img_path),
            }
        )

    csv_path = dataset_dir / 'train-manifest.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=['target_id', 'target_code', 'target_name', 'recognition_label', 'image_path'],
        )
        writer.writeheader()
        writer.writerows(valid_rows)

    return csv_path, valid_rows, targets_seen


def _resolve_component_relpath(
    export_dir: Path,
    component: str,
    explicit_rel: str | None,
) -> str | None:
    """Xac dinh duong dan tuong doi cua tep trong so trong EXPORT_DIR (khong doan mo khi co nhieu tep)."""
    root = export_dir.resolve()
    if explicit_rel is not None:
        rel = explicit_rel.strip().replace('\\', '/')
        if not rel:
            raise ValueError(f'--{component}-file khong duoc rong')
        candidate = (export_dir / rel).resolve()
        if root not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(
                f'Khong tim thay tep {component} da khai bao (--{component}-file={rel}) trong {export_dir}'
            )
        return candidate.relative_to(root).as_posix()

    matches = sorted(
        p.resolve().relative_to(root).as_posix()
        for p in export_dir.rglob(f'*{component}*')
        if p.is_file() and p.suffix.lower() in WEIGHT_EXTENSIONS
    )
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f'Tim thay nhieu tep khop "{component}" trong {export_dir}: {matches}. '
            f'Hay truyen ro --{component}-file.'
        )
    return None


def _parse_class_order(raw: str) -> list[str]:
    classes = [item.strip() for item in raw.split(',') if item.strip()]
    if len(classes) != len(set(classes)):
        raise ValueError(f'--class-order chua nhan trung lap: {classes}')
    return classes


def export_artifacts(
    *,
    export_dir: Path,
    version: str,
    targets: list[str],
    image_count: int,
    weights_dir: Path | None,
    recognition_file: str | None = None,
    detector_file: str | None = None,
    defect_file: str | None = None,
    class_order: list[str] | None = None,
    input_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    export_dir.mkdir(parents=True, exist_ok=True)
    exported_models: list[str] = []

    if weights_dir is not None:
        if not weights_dir.is_dir():
            raise FileNotFoundError(f'Khong tim thay thu muc trong so: {weights_dir}')
        for src in sorted(weights_dir.rglob('*')):
            if src.is_file() and src.suffix.lower() in {'.onnx', '.pt', '.pth', '.npy', '.json'}:
                rel = src.relative_to(weights_dir)
                rel_posix = rel.as_posix()
                if rel_posix in RESERVED_METADATA_FILES:
                    continue
                dst = export_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                exported_models.append(rel_posix)
    else:
        exported_models = sorted(
            p.relative_to(export_dir).as_posix()
            for p in export_dir.rglob('*')
            if p.is_file()
            and p.suffix.lower() in {'.onnx', '.pt', '.pth', '.npy', '.json'}
            and p.relative_to(export_dir).as_posix() not in RESERVED_METADATA_FILES
        )

    has_weight_file = any(Path(rel_name).suffix.lower() in WEIGHT_EXTENSIONS for rel_name in exported_models)
    if not has_weight_file:
        raise RuntimeError(
            'Chua co tep trong so (.onnx/.pt/.pth) trong EXPORT_DIR hoac --weights-dir. '
            'Truyen --weights-dir <thu-muc-onnx> hoac --trainer-cmd xuat trong so vao EXPORT_DIR.'
        )

    config_path = export_dir / 'config.json'
    existing_cfg: dict[str, Any] = {}
    if config_path.is_file():
        loaded = json.loads(config_path.read_text(encoding='utf-8'))
        if isinstance(loaded, dict):
            existing_cfg = loaded

    existing_rec = existing_cfg.get('recognition') if isinstance(existing_cfg.get('recognition'), dict) else {}
    existing_det = existing_cfg.get('detector') if isinstance(existing_cfg.get('detector'), dict) else {}
    existing_def = existing_cfg.get('defect') if isinstance(existing_cfg.get('defect'), dict) else {}

    rec_rel = _resolve_component_relpath(
        export_dir,
        'recognition',
        recognition_file or (existing_rec.get('file') if isinstance(existing_rec.get('file'), str) else None),
    )
    det_rel = _resolve_component_relpath(
        export_dir,
        'detector',
        detector_file or (existing_det.get('file') if isinstance(existing_det.get('file'), str) else None),
    )
    def_rel = _resolve_component_relpath(
        export_dir,
        'defect',
        defect_file or (existing_def.get('file') if isinstance(existing_def.get('file'), str) else None),
    )

    resolved_class_names: list[str] | None = None
    if class_order:
        resolved_class_names = list(class_order)
    elif isinstance(existing_rec.get('class_names'), list) and existing_rec['class_names']:
        resolved_class_names = [str(item).strip() for item in existing_rec['class_names'] if str(item).strip()]

    if resolved_class_names:
        missing_targets = [lbl for lbl in targets if lbl and lbl not in resolved_class_names]
        if missing_targets:
            raise ValueError(
                f'recognition.class_names ({resolved_class_names}) thieu nhan thuoc trong dataset train: '
                f'{", ".join(missing_targets)}. Hay cap nhat --class-order (hoac config.json) bao gom day du lop moi.'
            )

    resolved_input_size: list[int] | None = None
    if input_size is not None:
        resolved_input_size = [int(input_size[0]), int(input_size[1])]
    elif existing_rec.get('input_size') is not None:
        h, w = parse_input_size(existing_rec['input_size'])
        resolved_input_size = [h, w]

    preprocess_cfg = (
        existing_rec['preprocess']
        if isinstance(existing_rec.get('preprocess'), dict) and input_size is None
        else build_eval_preprocess_config(
            (resolved_input_size[0], resolved_input_size[1]) if resolved_input_size else None
        )
    )

    rec_section: dict[str, Any] = {
        **existing_rec,
        'file': rec_rel,
        'class_names': resolved_class_names or [],
        'input_size': resolved_input_size,
        'preprocess': preprocess_cfg,
    }
    det_section: dict[str, Any] = {**existing_det, 'file': det_rel}
    def_section: dict[str, Any] = {**existing_def, 'file': def_rel}

    config: dict[str, Any] = {
        **existing_cfg,
        'schema_version': int(existing_cfg.get('schema_version', 1)),
        'version': version,
        'bundle_kind': str(existing_cfg.get('bundle_kind') or 'production'),
        'deployment_scope': str(existing_cfg.get('deployment_scope') or 'academic_experiment_only'),
        'identity_gate_validated': bool(existing_cfg.get('identity_gate_validated', False)),
        'targets': resolved_class_names or targets,
        'recognition': rec_section,
        'detector': det_section,
        'defect': def_section,
        'training_images': image_count,
        'exported_files': exported_models,
    }
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return config


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Chuan bi dataset, goi train va xuat tep vao EXPORT_DIR.')
    parser.add_argument('--dataset-dir', type=Path, default=Path(os.environ.get('DATASET_DIR', '')))
    parser.add_argument('--export-dir', type=Path, default=Path(os.environ.get('EXPORT_DIR', '')))
    parser.add_argument('--version', default=os.environ.get('TARGET_VERSION', ''))
    parser.add_argument('--trainer-cmd', default='', help='Lenh train Recognition tuy chinh chay truoc buoc export')
    parser.add_argument('--weights-dir', type=Path, default=None, help='Thu muc chua .onnx/.pt sau khi train')
    parser.add_argument(
        '--recognition-file',
        default=None,
        help='Duong dan tuong doi tep trong so Recognition trong EXPORT_DIR (ghi vao config.json: recognition.file)',
    )
    parser.add_argument(
        '--detector-file',
        default=None,
        help='Duong dan tuong doi tep trong so Detector co dinh trong EXPORT_DIR (ghi vao config.json: detector.file)',
    )
    parser.add_argument(
        '--defect-file',
        default=None,
        help='Duong dan tuong doi tep trong so Defect co dinh trong EXPORT_DIR (ghi vao config.json: defect.file)',
    )
    parser.add_argument(
        '--class-order',
        default='',
        help='Thu tu nhan lop dau ra cua model Recognition (cach nhau dau phay), khop chinh xac chi so 0..N-1',
    )
    parser.add_argument(
        '--input-size',
        default=None,
        help='Kich thuoc anh dau vao cua model Recognition (vd: 320 hoac 320x320), bat buoc neu ONNX co shape dong',
    )
    parser.add_argument(
        '--eval-cmd',
        default=os.environ.get('EVAL_CMD', ''),
        help='Lenh danh gia Recognition tuy chinh (xuat tep EXPORT_DIR/evaluation.json)',
    )
    parser.add_argument(
        '--eval-predictions',
        type=Path,
        default=None,
        help='Tep CSV/JSON du doan Recognition de tu dong sinh evaluation.json',
    )
    parser.add_argument(
        '--eval-metrics-json',
        type=Path,
        default=None,
        help='Tep JSON chi so Recognition de tu dong sinh evaluation.json',
    )
    parser.add_argument('--eval-dataset-id', default='recognition_eval', help='Ma dinh danh tap kiem thu')
    parser.add_argument(
        '--eval-dataset-manifest',
        type=Path,
        default=None,
        help='Tep manifest/CSV tap test co dinh (tach khoi tap train) de tinh dataset_fingerprint on dinh',
    )
    parser.add_argument('--smoke-tests', type=Path, default=None, help='Tep smoke_tests.json (ONNX + .npy) kem goi')
    parser.add_argument(
        '--auto-smoke-tests',
        action='store_true',
        help='Tu dong chay generate_onnx_smoke_tests.py tao smoke/*.npy + smoke_tests.json cho model ONNX',
    )
    parser.add_argument('--smoke-num-samples', type=int, default=2, help='So anh mau dung cho --auto-smoke-tests')
    parser.add_argument('--verifier-report', type=Path, default=None, help='Bao cao danh gia Verifier (neu co)')
    args = parser.parse_args(argv)

    if not str(args.dataset_dir) or not str(args.export_dir) or not args.version:
        print('Can co DATASET_DIR, EXPORT_DIR va TARGET_VERSION (tu env hoac tham so CLI).', file=sys.stderr)
        return 2
    if not VERSION_RE.match(args.version.strip()):
        print(f'TARGET_VERSION khong hop le: {args.version!r}', file=sys.stderr)
        return 2

    explicit_class_order = _parse_class_order(args.class_order) if args.class_order else None
    parsed_input_size = parse_input_size(args.input_size) if args.input_size else None

    csv_path, rows, targets = prepare_dataset_csv(args.dataset_dir)
    print(f'[TRAIN-BRIDGE] Da chuan bi {len(rows)} anh ({len(targets)} mau: {targets}) -> {csv_path}')

    if args.trainer_cmd:
        env = {
            **os.environ,
            'PREPARED_MANIFEST_CSV': str(csv_path),
            'DATASET_DIR': str(args.dataset_dir),
            'EXPORT_DIR': str(args.export_dir),
            'TARGET_VERSION': args.version,
        }
        proc = subprocess.run(args.trainer_cmd, shell=True, env=env, check=False)
        if proc.returncode != 0:
            return proc.returncode

    # Luon chot giao uoc config.json (recognition/detector/defect + class_names + input_size)
    config = export_artifacts(
        export_dir=args.export_dir,
        version=args.version,
        targets=targets,
        image_count=len(rows),
        weights_dir=args.weights_dir,
        recognition_file=args.recognition_file,
        detector_file=args.detector_file,
        defect_file=args.defect_file,
        class_order=explicit_class_order,
        input_size=parsed_input_size,
    )
    effective_targets = config['recognition'].get('class_names') or targets

    eval_output = args.export_dir / 'evaluation.json'
    if args.eval_cmd:
        eval_env = {
            **os.environ,
            'PREPARED_MANIFEST_CSV': str(csv_path),
            'DATASET_DIR': str(args.dataset_dir),
            'EXPORT_DIR': str(args.export_dir),
            'TARGET_VERSION': args.version,
            'EVAL_OUTPUT': str(eval_output),
        }
        eval_proc = subprocess.run(args.eval_cmd, shell=True, env=eval_env, check=False)
        if eval_proc.returncode != 0:
            return eval_proc.returncode
    elif args.eval_predictions is not None or args.eval_metrics_json is not None:
        eval_script = Path(__file__).resolve().parent / 'evaluate_recognition_bundle.py'
        cmd = [
            sys.executable,
            str(eval_script),
            '--export-dir',
            str(args.export_dir),
            '--output',
            str(eval_output),
            '--dataset-id',
            args.eval_dataset_id,
            '--targets',
            ','.join(effective_targets),
        ]
        if args.eval_predictions is not None:
            cmd.extend(['--predictions', str(args.eval_predictions)])
        if args.eval_metrics_json is not None:
            cmd.extend(['--metrics-json', str(args.eval_metrics_json)])
        if args.eval_dataset_manifest is not None:
            cmd.extend(['--eval-dataset-manifest', str(args.eval_dataset_manifest)])
        if args.verifier_report is not None:
            cmd.extend(['--verifier-report', str(args.verifier_report)])
        eval_proc = subprocess.run(cmd, check=False)
        if eval_proc.returncode != 0:
            return eval_proc.returncode

    if args.smoke_tests is not None:
        if not args.smoke_tests.is_file():
            raise FileNotFoundError(f'Khong tim thay tep smoke_tests: {args.smoke_tests}')
        shutil.copy2(args.smoke_tests, args.export_dir / 'smoke_tests.json')
    elif args.auto_smoke_tests:
        smoke_script = Path(__file__).resolve().parent / 'generate_onnx_smoke_tests.py'
        manifest_src = args.eval_dataset_manifest or csv_path
        smoke_cmd = [
            sys.executable,
            str(smoke_script),
            '--export-dir',
            str(args.export_dir),
            '--dataset-manifest',
            str(manifest_src),
            '--num-samples',
            str(args.smoke_num_samples),
        ]
        if args.recognition_file:
            smoke_cmd.extend(['--model', args.recognition_file])
        if args.input_size:
            smoke_cmd.extend(['--input-size', args.input_size])
        if args.class_order:
            smoke_cmd.extend(['--class-order', args.class_order])
        smoke_proc = subprocess.run(smoke_cmd, check=False)
        if smoke_proc.returncode != 0:
            return smoke_proc.returncode

    print(f'[TRAIN-BRIDGE] Da xuat goi v{args.version} san sang trong {args.export_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
