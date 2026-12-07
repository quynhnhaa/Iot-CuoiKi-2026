"""Danh gia mo hinh Recognition (FGVC-PIM) va kiem tra tuong thich goi OTA truoc khi dong goi.

Pham vi:
- Chi tu dong danh gia mo hinh Recognition (Accuracy, Macro F1, Per-class F1)
  tren tap kiem thu chua ca lop thuoc cu va lop thuoc moi.
- Detector va Defect la hai mo hinh co dinh: chi kiem tra ton tai tep, SHA-256
  va kha nang tuong thich (load ONNX neu co), khong bat train hay evaluate chuyen sau lai.
- Kiem tra Verifier (neu co trong goi): doi chieu SHA-256 voi Recognition moi, so lop
  va ket qua xac minh sau cap nhat.

Script nay KHONG bia chi so. Neu thieu du lieu du doan / bao cao danh gia hop le,
script tra loi ro rang de cong Quality Gate tren Web chan xuat ban.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = 'recognition_v1'
CHUNK_BYTES = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _check_ratio(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'Chi so "{name}" phai la so thuc trong [0, 1]')
    num = float(value)
    if not math.isfinite(num) or num < 0.0 or num > 1.0:
        raise ValueError(f'Chi so "{name}" khong hop le ({num}); phai nam trong [0, 1]')
    return round(num, 6)


def compute_dataset_fingerprint(records: list[tuple[str, str]]) -> str:
    """Tinh dau van tay SHA-256 on dinh tu danh sach (class_label, sample_id_or_sha256)."""
    if not records:
        raise ValueError('Tap danh gia rong, khong tinh duoc dataset_fingerprint')
    digest = hashlib.sha256()
    for label, sample_key in sorted(records):
        digest.update(f'{label}\t{sample_key}\n'.encode('utf-8'))
    return digest.hexdigest()


def compute_recognition_metrics(
    predictions: list[tuple[str, str]],
    *,
    expected_classes: list[str] | None = None,
) -> dict[str, Any]:
    """Tinh Accuracy, Macro F1 va Per-class F1 dung cong thuc confusion matrix cua train_recognition_pim.py."""
    if not predictions:
        raise ValueError('Khong co mau du doan nao de tinh chi so Recognition')

    observed_classes = sorted({true_label for true_label, _ in predictions})
    classes = sorted(set(expected_classes) | set(observed_classes)) if expected_classes else observed_classes

    correct = sum(1 for true_label, pred_label in predictions if true_label == pred_label)
    accuracy = correct / len(predictions)

    per_class_f1: dict[str, float] = {}
    for cls in classes:
        tp = sum(1 for t, p in predictions if t == cls and p == cls)
        fp = sum(1 for t, p in predictions if t != cls and p == cls)
        fn = sum(1 for t, p in predictions if t == cls and p != cls)
        denom = 2 * tp + fp + fn
        per_class_f1[cls] = round((2 * tp / denom) if denom else 0.0, 6)

    macro_f1 = sum(per_class_f1.values()) / len(classes) if classes else 0.0
    return {
        'accuracy': round(accuracy, 6),
        'macro_f1': round(macro_f1, 6),
        'per_class_f1': per_class_f1,
        'evaluated_classes': classes,
        'sample_count': len(predictions),
    }


def load_predictions_file(
    path: Path,
    *,
    require_sample_key: bool = True,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Doc du doan Recognition tu JSON hoac CSV (true_label, pred_label, image_sha256/sample_id/image_path)."""
    if not path.is_file():
        raise FileNotFoundError(f'Khong tim thay tep du doan: {path}')

    rows: list[dict[str, Any]]
    if path.suffix.lower() == '.json':
        raw = json.loads(path.read_text(encoding='utf-8'))
        rows = raw['predictions'] if isinstance(raw, dict) and 'predictions' in raw else raw
        if not isinstance(rows, list):
            raise ValueError('Tep predictions JSON phai la danh sach hoac doi tuong chua khoa "predictions"')
    else:
        with path.open('r', newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))

    predictions: list[tuple[str, str]] = []
    fingerprint_records: list[tuple[str, str]] = []
    for index, row in enumerate(rows):
        true_label = str(row.get('true_label', '')).strip()
        pred_label = str(row.get('pred_label', '')).strip()
        if not true_label or not pred_label:
            raise ValueError(f'Dong du doan #{index + 1} thieu true_label hoac pred_label')
        sample_key = str(
            row.get('image_sha256')
            or row.get('sample_id')
            or row.get('image_path')
            or ''
        ).strip()
        if require_sample_key and not sample_key:
            raise ValueError(
                f'Dong du doan #{index + 1} thieu cot dinh danh mau '
                '(image_sha256 / sample_id / image_path); hay bo sung cot nay hoac '
                'truyen --eval-dataset-manifest (tap test co dinh) de tinh dataset_fingerprint chinh xac.'
            )
        predictions.append((true_label, pred_label))
        if sample_key:
            fingerprint_records.append((true_label, sample_key))

    return predictions, fingerprint_records


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(ch in '0123456789abcdefABCDEF' for ch in value)


def _validate_predictions_against_eval_manifest(
    *,
    manifest_path: Path,
    prediction_count: int,
    fingerprint_records: list[tuple[str, str]],
) -> None:
    """Doi chieu --predictions voi --eval-dataset-manifest de tranh gan nham dau van tay tap vang."""
    if manifest_path.suffix.lower() == '.json':
        raw = json.loads(manifest_path.read_text(encoding='utf-8'))
        rows = raw['images'] if isinstance(raw, dict) and isinstance(raw.get('images'), list) else raw
        if not isinstance(rows, list):
            raise ValueError(f'Tep manifest JSON {manifest_path} phai la danh sach hoac co khoa "images"')
    else:
        with manifest_path.open('r', newline='', encoding='utf-8') as handle:
            rows = list(csv.DictReader(handle))

    if not rows:
        raise ValueError(f'Tep manifest tap test co dinh rong: {manifest_path}')

    if prediction_count != len(rows):
        raise ValueError(
            f'So mau du doan ({prediction_count}) khong khop so mau trong '
            f'--eval-dataset-manifest ({len(rows)}): {manifest_path}'
        )

    pred_keys = [sample_key.replace('\\', '/') for _label, sample_key in fingerprint_records]
    if len(pred_keys) != prediction_count:
        return

    key_columns = ('image_sha256', 'sample_id', 'image_path', 'crop_path', 'image_id', 'file')
    manifest_keys: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            return
        val = ''
        for col in key_columns:
            raw_val = str(row.get(col) or '').strip()
            if raw_val:
                val = raw_val.replace('\\', '/')
                break
        if not val:
            return
        manifest_keys.append(val)

    # Neu mot ben dung image_sha256 (64 ky tu hex) con ben kia chi co duong dan/ID ngan thi khac mien khoa
    if pred_keys and all(_is_sha256_hex(k) for k in pred_keys) != all(_is_sha256_hex(k) for k in manifest_keys):
        return

    if sorted(pred_keys) != sorted(manifest_keys):
        # Cho phep so sanh theo ten tep cuoi neu mot ben la duong dan tuong doi va mot ben la tuyet doi
        pred_names = sorted(Path(k).name for k in pred_keys)
        manifest_names = sorted(Path(k).name for k in manifest_keys)
        both_paths = all('/' in k for k in pred_keys) or all('/' in k for k in manifest_keys)
        if not (both_paths and pred_names == manifest_names):
            raise ValueError(
                'Danh sach dinh danh mau (sample_id/image_path/image_sha256) trong --predictions '
                f'khong khop voi --eval-dataset-manifest ({manifest_path}).'
            )


def _check_onnx_loadable(path: Path) -> tuple[bool, str | None]:
    if path.suffix.lower() != '.onnx':
        return True, None
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
    except ImportError:
        return True, None
    try:
        ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])
        return True, None
    except Exception as error:  # noqa: BLE001
        return False, f'Khong nap duoc ONNX ({path.name}): {error}'


def _find_component_file(export_dir: Path, config: dict[str, Any], component: str) -> str | None:
    section = config.get(component)
    if isinstance(section, dict) and isinstance(section.get('file'), str) and section['file'].strip():
        return section['file'].strip().replace('\\', '/')
    matches: list[str] = []
    for ext in ('.onnx', '.pt', '.pth'):
        for candidate in sorted(export_dir.rglob(f'*{component}*{ext}')):
            if candidate.is_file():
                matches.append(candidate.relative_to(export_dir).as_posix())
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f'Tim thay nhieu tep trong so khop "{component}" trong {export_dir}: {matches}. '
            f'Hay khai bao ro {component}.file trong config.json.'
        )
    return None


def inspect_fixed_components(export_dir: Path, config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Kiem tra Detector va Defect co dinh: ton tai tep, SHA-256 va tuong thich (khong bo qua im lang)."""
    fixed: dict[str, dict[str, Any]] = {}
    root = export_dir.resolve()
    for component in ('detector', 'defect'):
        rel_file = _find_component_file(export_dir, config, component)
        if rel_file is None:
            fixed[component] = {
                'file': None,
                'sha256': None,
                'compatible': False,
                'note': (
                    f'Khong tim thay tep trong so {component} trong EXPORT_DIR '
                    f'(hay khai bao {component}.file trong config.json).'
                ),
            }
            continue
        target = (export_dir / rel_file).resolve()
        if root not in target.parents or not target.is_file():
            fixed[component] = {
                'file': rel_file,
                'sha256': None,
                'compatible': False,
                'note': f'Thieu tep {component} da khai bao: {rel_file}',
            }
            continue
        ok, err = _check_onnx_loadable(target)
        fixed[component] = {
            'file': rel_file,
            'sha256': sha256_file(target),
            'compatible': ok,
            'note': err,
        }
    return fixed


def inspect_verifier(
    *,
    export_dir: Path,
    config: dict[str, Any],
    recognition_sha256: str | None,
    supported_targets: list[str],
    verifier_report: dict[str, Any] | None,
) -> dict[str, Any]:
    verifier_file = _find_component_file(export_dir, config, 'verifier')
    identity_gate_validated = bool(config.get('identity_gate_validated', False))

    if verifier_file is None and verifier_report is None:
        return {
            'status': 'not_included',
            'file': None,
            'source_recognition_sha256': None,
            'num_classes': None,
            'known_correct_accept_rate': None,
            'known_wrong_accept_rate': None,
            'unknown_false_accept_rate': None,
            'identity_gate_validated': identity_gate_validated,
        }

    if verifier_report is None:
        return {
            'status': 'missing_evaluation',
            'file': verifier_file,
            'source_recognition_sha256': None,
            'num_classes': None,
            'known_correct_accept_rate': None,
            'known_wrong_accept_rate': None,
            'unknown_false_accept_rate': None,
            'identity_gate_validated': identity_gate_validated,
        }

    src_sha = str(verifier_report.get('source_recognition_sha256') or '').strip().lower() or None
    num_classes = verifier_report.get('num_classes')
    known_correct = (
        _check_ratio(verifier_report['known_correct_accept_rate'], 'verifier.known_correct_accept_rate')
        if verifier_report.get('known_correct_accept_rate') is not None
        else None
    )
    known_wrong = (
        _check_ratio(verifier_report['known_wrong_accept_rate'], 'verifier.known_wrong_accept_rate')
        if verifier_report.get('known_wrong_accept_rate') is not None
        else None
    )
    unknown_far = (
        _check_ratio(verifier_report['unknown_false_accept_rate'], 'verifier.unknown_false_accept_rate')
        if verifier_report.get('unknown_false_accept_rate') is not None
        else None
    )

    compatible = True
    if recognition_sha256 and src_sha != recognition_sha256:
        compatible = False
    if supported_targets and num_classes != len(supported_targets):
        compatible = False
    if known_correct is None or known_wrong is None:
        compatible = False

    return {
        'status': 'validated' if compatible else 'incompatible',
        'file': verifier_file,
        'source_recognition_sha256': src_sha,
        'num_classes': num_classes,
        'known_correct_accept_rate': known_correct,
        'known_wrong_accept_rate': known_wrong,
        'unknown_false_accept_rate': unknown_far,
        'identity_gate_validated': identity_gate_validated,
    }


def build_evaluation_report(
    *,
    export_dir: Path,
    dataset_id: str,
    predictions_path: Path | None = None,
    metrics_json_path: Path | None = None,
    eval_dataset_manifest_path: Path | None = None,
    verifier_report_path: Path | None = None,
    supported_targets: list[str] | None = None,
    includes_previous_classes: bool = True,
) -> dict[str, Any]:
    if not export_dir.is_dir():
        raise FileNotFoundError(f'Khong tim thay thu muc export: {export_dir}')
    if eval_dataset_manifest_path is not None and not eval_dataset_manifest_path.is_file():
        raise FileNotFoundError(f'Khong tim thay tep manifest tap test co dinh: {eval_dataset_manifest_path}')

    config_path = export_dir / 'config.json'
    config = json.loads(config_path.read_text(encoding='utf-8')) if config_path.is_file() else {}

    rec_cfg = config.get('recognition') if isinstance(config.get('recognition'), dict) else {}
    config_targets = rec_cfg.get('class_names') or config.get('targets') or []
    targets = [str(item).strip() for item in (supported_targets or config_targets) if str(item).strip()]
    recognition_file = _find_component_file(export_dir, config, 'recognition')
    if recognition_file is None:
        raise FileNotFoundError(
            f'Khong tim thay tep trong so Recognition trong {export_dir}. '
            'Hay khai bao recognition.file trong config.json (hoac truyen --recognition-file luc export).'
        )
    rec_path = (export_dir / recognition_file).resolve()
    if export_dir.resolve() not in rec_path.parents or not rec_path.is_file():
        raise FileNotFoundError(
            f'Tep trong so Recognition "{recognition_file}" khai bao trong config.json khong ton tai trong {export_dir}.'
        )
    recognition_sha256 = sha256_file(rec_path)

    fixed_manifest_fp = (
        sha256_file(eval_dataset_manifest_path) if eval_dataset_manifest_path is not None else None
    )

    if predictions_path is not None:
        preds, fp_records = load_predictions_file(
            predictions_path,
            require_sample_key=(fixed_manifest_fp is None),
        )
        if eval_dataset_manifest_path is not None:
            _validate_predictions_against_eval_manifest(
                manifest_path=eval_dataset_manifest_path,
                prediction_count=len(preds),
                fingerprint_records=fp_records,
            )
        computed = compute_recognition_metrics(preds, expected_classes=targets or None)
        dataset_fingerprint = fixed_manifest_fp or compute_dataset_fingerprint(fp_records)
        accuracy = computed['accuracy']
        macro_f1 = computed['macro_f1']
        per_class_f1 = computed['per_class_f1']
        evaluated_classes = computed['evaluated_classes']
        sample_count = computed['sample_count']
    elif metrics_json_path is not None:
        raw = json.loads(metrics_json_path.read_text(encoding='utf-8'))
        rec_raw = raw.get('recognition') if isinstance(raw.get('recognition'), dict) else raw
        accuracy = _check_ratio(rec_raw.get('accuracy'), 'accuracy')
        macro_f1 = _check_ratio(rec_raw.get('macro_f1'), 'macro_f1')
        raw_per_class = rec_raw.get('per_class_f1')
        if not isinstance(raw_per_class, dict) or not raw_per_class:
            raise ValueError('Tep metrics JSON phai co per_class_f1 khong rong')
        per_class_f1 = {str(k): _check_ratio(v, f'per_class_f1.{k}') for k, v in raw_per_class.items()}
        evaluated_classes = sorted(per_class_f1.keys())
        sample_count = int(raw.get('sample_count', 0))
        if sample_count <= 0:
            raise ValueError('Tep metrics JSON phai co sample_count > 0')
        dataset_fingerprint = fixed_manifest_fp or str(raw.get('dataset_fingerprint') or '').strip()
        if not dataset_fingerprint:
            raise ValueError(
                'Can truyen --eval-dataset-manifest (tep danh sach tap test co dinh) hoac khoa '
                'dataset_fingerprint trong tep metrics JSON — khong dung SHA-256 cua chinh tep metrics.'
            )
        dataset_id = str(raw.get('dataset_id') or dataset_id).strip()
        if 'includes_previous_classes' in raw:
            includes_previous_classes = bool(raw['includes_previous_classes'])
    else:
        raise ValueError('Can truyen --predictions hoac --metrics-json de tao bao cao danh gia Recognition')

    verifier_report = (
        json.loads(verifier_report_path.read_text(encoding='utf-8'))
        if verifier_report_path is not None
        else None
    )

    return {
        'protocol_version': PROTOCOL_VERSION,
        'evaluated_at': datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z'),
        'dataset_id': dataset_id,
        'dataset_fingerprint': dataset_fingerprint,
        'sample_count': sample_count,
        'evaluated_classes': evaluated_classes,
        'includes_previous_classes': includes_previous_classes,
        'recognition': {
            'model_file': recognition_file,
            'model_sha256': recognition_sha256,
            'accuracy': accuracy,
            'macro_f1': macro_f1,
            'per_class_f1': per_class_f1,
        },
        'verifier': inspect_verifier(
            export_dir=export_dir,
            config=config,
            recognition_sha256=recognition_sha256,
            supported_targets=targets,
            verifier_report=verifier_report,
        ),
        'fixed_components': inspect_fixed_components(export_dir, config),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Danh gia mo hinh Recognition (FGVC-PIM) va kiem tra tuong thich Detector/Defect/Verifier.'
    )
    parser.add_argument('--export-dir', type=Path, required=True, help='Thu muc chua trong so da xuat')
    parser.add_argument('--output', type=Path, default=None, help='Duong dan evaluation.json dau ra')
    parser.add_argument('--dataset-id', default='recognition_eval', help='Ten dinh danh tap kiem thu')
    parser.add_argument('--predictions', type=Path, default=None, help='Tep CSV/JSON du doan (true_label, pred_label)')
    parser.add_argument('--metrics-json', type=Path, default=None, help='Tep JSON chi so tu script train_recognition_pim')
    parser.add_argument(
        '--eval-dataset-manifest',
        type=Path,
        default=None,
        help='Tep manifest/CSV tap test co dinh (tach khoi tap train) de tinh dataset_fingerprint on dinh',
    )
    parser.add_argument('--verifier-report', type=Path, default=None, help='Tep JSON danh gia Verifier (neu co)')
    parser.add_argument('--targets', default='', help='Danh sach ma lop thuoc (cach nhau dau phay)')
    parser.add_argument(
        '--missing-previous-classes',
        action='store_true',
        help='Danh dau neu tap danh gia chua bao gom cac lop thuoc cu',
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    targets = [item.strip() for item in args.targets.split(',') if item.strip()]
    report = build_evaluation_report(
        export_dir=args.export_dir,
        dataset_id=args.dataset_id,
        predictions_path=args.predictions,
        metrics_json_path=args.metrics_json,
        eval_dataset_manifest_path=args.eval_dataset_manifest,
        verifier_report_path=args.verifier_report,
        supported_targets=targets or None,
        includes_previous_classes=not args.missing_previous_classes,
    )
    output_path = args.output or (args.export_dir / 'evaluation.json')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    rec = report['recognition']
    print(
        f'[EVAL] Da ghi {output_path}: '
        f'Acc={rec["accuracy"]:.4f}, MacroF1={rec["macro_f1"]:.4f}, '
        f'Classes={len(report["evaluated_classes"])}, Samples={report["sample_count"]}'
    )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
