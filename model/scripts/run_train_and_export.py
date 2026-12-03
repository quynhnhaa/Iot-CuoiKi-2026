"""Script cau noi giua train_worker.py va nhanh train/export trong model/.

Nhan dung giao uoc bien moi truong ma `model/scripts/train_worker.py` truyen vao:
  - DATASET_DIR    : thu muc chua `dataset_manifest.json` va anh mau da tai tu Web
  - EXPORT_DIR     : thu muc dich de ghi trong so (.onnx/.pt) va `config.json`
  - TARGET_VERSION : phien ban model can xuat (vd: 1.2.0)

Cach dung:
  # 1. Dung truc tiep lam --train-cmd cho train_worker.py (co du co eval + auto smoke_tests):
  python model/scripts/train_worker.py \
    --server-url http://192.168.1.20:8000 \
    --api-key "<TRAINER_API_KEY>" \
    --train-cmd "python model/scripts/run_train_and_export.py --weights-dir model/runs/exported_onnx --eval-predictions model/runs/exported_onnx/eval_predictions.csv --eval-dataset-manifest data/processed/vaipe/recognition/yolov7_rois/validation.csv --eval-dataset-id vaipe_golden_val --auto-smoke-tests"

  # 2. Hoac goi kem 1 lenh train + eval tuy chinh (nhan them bien PREPARED_MANIFEST_CSV, EVAL_OUTPUT):
  python model/scripts/run_train_and_export.py \
    --trainer-cmd ".venv/Scripts/python model/scripts/train_recognition_pim.py --device cuda" \
    --weights-dir model/runs/exported_onnx \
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

VERSION_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')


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
        if code and code not in targets_seen:
            targets_seen.append(code)
        valid_rows.append(
            {
                'target_id': entry.get('target_id'),
                'target_code': code,
                'target_name': entry.get('target_name', ''),
                'recognition_label': entry.get('recognition_label') or code,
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


def export_artifacts(
    *,
    export_dir: Path,
    version: str,
    targets: list[str],
    image_count: int,
    weights_dir: Path | None,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    exported_models: list[str] = []

    if weights_dir is not None:
        if not weights_dir.is_dir():
            raise FileNotFoundError(f'Khong tim thay thu muc trong so: {weights_dir}')
        for src in sorted(weights_dir.rglob('*')):
            if src.is_file() and src.suffix.lower() in {'.onnx', '.pt', '.pth', '.npy', '.json'}:
                rel = src.relative_to(weights_dir)
                dst = export_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                exported_models.append(rel.as_posix())

    if not exported_models:
        raise RuntimeError(
            'Chua co tep trong so (.onnx/.pt) trong EXPORT_DIR hoac --weights-dir. '
            'Truyen --weights-dir <thu-muc-onnx> hoac --trainer-cmd xuat trong so vao EXPORT_DIR.'
        )

    config_path = export_dir / 'config.json'
    if not config_path.is_file():
        config = {
            'version': version,
            'bundle_kind': 'production',
            'deployment_scope': 'academic_experiment_only',
            'identity_gate_validated': False,
            'targets': targets,
            'training_images': image_count,
            'exported_files': exported_models,
        }
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Chuan bi dataset, goi train va xuat tep vao EXPORT_DIR.')
    parser.add_argument('--dataset-dir', type=Path, default=Path(os.environ.get('DATASET_DIR', '')))
    parser.add_argument('--export-dir', type=Path, default=Path(os.environ.get('EXPORT_DIR', '')))
    parser.add_argument('--version', default=os.environ.get('TARGET_VERSION', ''))
    parser.add_argument('--trainer-cmd', default='', help='Lenh train Recognition tuy chinh chay truoc buoc export')
    parser.add_argument('--weights-dir', type=Path, default=None, help='Thu muc chua .onnx/.pt sau khi train')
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

    # Neu --trainer-cmd da tu xuat tep vao export_dir thi khong bat buoc --weights-dir
    already_exported = [p for p in args.export_dir.rglob('*') if p.is_file()] if args.export_dir.is_dir() else []
    if not already_exported or args.weights_dir is not None:
        export_artifacts(
            export_dir=args.export_dir,
            version=args.version,
            targets=targets,
            image_count=len(rows),
            weights_dir=args.weights_dir,
        )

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
            ','.join(targets),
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
        smoke_proc = subprocess.run(smoke_cmd, check=False)
        if smoke_proc.returncode != 0:
            return smoke_proc.returncode

    print(f'[TRAIN-BRIDGE] Da xuat goi v{args.version} san sang trong {args.export_dir}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
