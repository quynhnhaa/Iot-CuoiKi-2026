"""Tu dong sinh smoke_tests.json va tep dau vao mau .npy cho goi model ONNX Recognition.

Chay suy luan thuc bang onnxruntime tren 1-N anh mau co nhan that (tu tap kiem thu
co dinh hoac --sample-images kem --sample-labels), doi chieu du doan cua model voi
nhan that theo `recognition.class_names` trong `config.json` (that bai ngay luc dong
goi neu model du doan sai), luu tensor da tien xu ly dung chung tu
`model/src/recognition/preprocess.py` ra `<export_dir>/smoke/*.npy` va ghi
`<export_dir>/smoke_tests.json`.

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
MODEL_SRC_DIR = REPO_ROOT / 'model' / 'src'
if str(MODEL_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_SRC_DIR))

from recognition.preprocess import (  # noqa: E402
    EVAL_RESIZE_SCALE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    parse_input_size,
    preprocess_image_to_nchw,
)

PATH_COLUMNS = ('image_path', 'crop_path')
LABEL_COLUMNS = ('class_id', 'target_code', 'recognition_label')


def _load_export_config(export_dir: Path) -> dict[str, Any]:
    config_path = export_dir / 'config.json'
    if not config_path.is_file():
        return {}
    raw = json.loads(config_path.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError(f'{config_path} phai la doi tuong JSON hop le')
    return raw


def _find_recognition_onnx(
    export_dir: Path,
    explicit_model: str | None,
    config: dict[str, Any] | None = None,
) -> str:
    """Xac dinh tep ONNX Recognition tu --model hoac config.json['recognition']['file'].

    KHONG dung nhanh du phong '*.onnx' theo thu tu bang chu cai de tranh chon nham
    mo hinh khac (vd: defect.onnx hoac detector.onnx).
    """
    root = export_dir.resolve()
    cfg = config if config is not None else _load_export_config(export_dir)

    if explicit_model:
        rel = explicit_model.strip().replace('\\', '/')
        candidate = (export_dir / rel).resolve()
        if root not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(f'Khong tim thay tep model ONNX trong EXPORT_DIR: {rel}')
        if candidate.suffix.lower() != '.onnx':
            raise ValueError(f'Smoke test chi ho tro model .onnx, nhan: {rel}')
        return candidate.relative_to(root).as_posix()

    rec = cfg.get('recognition')
    if isinstance(rec, dict) and isinstance(rec.get('file'), str) and rec['file'].strip():
        rel = rec['file'].strip().replace('\\', '/')
        candidate = (export_dir / rel).resolve()
        if root not in candidate.parents or not candidate.is_file():
            raise FileNotFoundError(
                f'Tep recognition.file="{rel}" khai bao trong config.json khong ton tai trong {export_dir}'
            )
        if candidate.suffix.lower() != '.onnx':
            raise ValueError(
                f'Smoke test chi ho tro model .onnx, nhung config.json khai bao recognition.file="{rel}"'
            )
        return candidate.relative_to(root).as_posix()

    raise FileNotFoundError(
        f'Khong xac dinh duoc tep ONNX Recognition trong {export_dir}. '
        'Hay truyen --model <duong-dan-tuong-doi.onnx> hoac khai bao recognition.file trong config.json '
        '(khong tu dong doan theo thu tu bang chu cai *.onnx).'
    )


def _resolve_class_names(
    *,
    config: dict[str, Any],
    explicit_class_names: list[str] | None = None,
) -> list[str]:
    """Doc thu tu nhan lop dau ra (chi so 0..N-1) tu --class-order hoac config.json['recognition']['class_names']."""
    raw: list[Any] | None = None
    source = ''
    if explicit_class_names:
        raw = list(explicit_class_names)
        source = '--class-order'
    else:
        rec = config.get('recognition')
        if isinstance(rec, dict) and isinstance(rec.get('class_names'), list) and rec['class_names']:
            raw = list(rec['class_names'])
            source = 'config.json["recognition"]["class_names"]'

    if not raw:
        raise ValueError(
            'Thieu thu tu nhan lop dau ra cua mo hinh Recognition. '
            'Hay khai bao recognition.class_names trong config.json (thu tu khop chi so 0..N-1) '
            'hoac truyen --class-order <lop0,lop1,...>.'
        )

    classes = [str(item).strip() for item in raw if str(item).strip()]
    if not classes:
        raise ValueError(f'{source} rong, khong anh xa duoc nhan that sang chi so lop')
    if len(classes) != len(set(classes)):
        raise ValueError(f'{source} chua nhan trung lap: {classes}')
    return classes


def _resolve_input_hw(
    *,
    onnx_input_shape: list[Any] | None,
    config: dict[str, Any],
    explicit_input_size: int | tuple[int, int] | str | None = None,
) -> tuple[int, int]:
    """Xac dinh (height, width) dau vao cua Recognition. KHONG tu dong roi ve 320x320 khi shape dong."""
    explicit_hw = parse_input_size(explicit_input_size) if explicit_input_size is not None else None

    config_hw: tuple[int, int] | None = None
    rec = config.get('recognition')
    if isinstance(rec, dict):
        if rec.get('input_size') is not None:
            config_hw = parse_input_size(rec['input_size'])
        elif isinstance(rec.get('preprocess'), dict) and rec['preprocess'].get('input_size') is not None:
            config_hw = parse_input_size(rec['preprocess']['input_size'])

    onnx_static_hw: tuple[int, int] | None = None
    if onnx_input_shape is not None and len(onnx_input_shape) == 4:
        h, w = onnx_input_shape[2], onnx_input_shape[3]
        if (
            not isinstance(h, bool)
            and isinstance(h, int)
            and h > 0
            and not isinstance(w, bool)
            and isinstance(w, int)
            and w > 0
        ):
            onnx_static_hw = (h, w)

    declared_hw = explicit_hw or config_hw
    if declared_hw is not None and onnx_static_hw is not None and declared_hw != onnx_static_hw:
        raise ValueError(
            f'Kich thuoc dau vao khai bao ({declared_hw[0]}x{declared_hw[1]}) '
            f'khong khop shape tinh cua model ONNX ({onnx_static_hw[0]}x{onnx_static_hw[1]}).'
        )

    resolved = declared_hw or onnx_static_hw
    if resolved is None:
        raise ValueError(
            f'Model ONNX co chieu dau vao dong (shape={onnx_input_shape!r}) nen khong suy ra duoc HxW. '
            'Khong dung mac dinh 320x320: hay khai bao recognition.input_size trong config.json '
            'hoac truyen --input-size (vd: --input-size 320).'
        )
    return resolved


def _extract_preprocess_kwargs(config: dict[str, Any], height: int, width: int) -> dict[str, Any]:
    """Lay thong so tien xu ly tu config.json['recognition']['preprocess'] hoac nguon dung chung."""
    rec = config.get('recognition') if isinstance(config.get('recognition'), dict) else {}
    pre = rec.get('preprocess') if isinstance(rec.get('preprocess'), dict) else {}

    resize_scale = float(pre.get('resize_scale', EVAL_RESIZE_SCALE))
    resize_hw: tuple[int, int] | None = None
    if pre.get('resize_size') is not None:
        rh, rw = parse_input_size(pre['resize_size'])
        if rh < height or rw < width:
            raise ValueError(
                f'recognition.preprocess.resize_size ({rh}x{rw}) nho hon input_size ({height}x{width}).'
            )
        resize_hw = (rh, rw)

    mean_raw = pre.get('mean', IMAGENET_MEAN)
    std_raw = pre.get('std', IMAGENET_STD)
    if not isinstance(mean_raw, (list, tuple)) or len(mean_raw) != 3:
        raise ValueError(f'recognition.preprocess.mean phai co dung 3 gia tri RGB, nhan: {mean_raw!r}')
    if not isinstance(std_raw, (list, tuple)) or len(std_raw) != 3:
        raise ValueError(f'recognition.preprocess.std phai co dung 3 gia tri RGB, nhan: {std_raw!r}')

    return {
        'resize_scale': resize_scale,
        'resize_hw': resize_hw,
        'mean': (float(mean_raw[0]), float(mean_raw[1]), float(mean_raw[2])),
        'std': (float(std_raw[0]), float(std_raw[1]), float(std_raw[2])),
    }


def _resolve_manifest_image_entries(
    manifest_path: Path,
    limit: int,
) -> tuple[list[tuple[Path, str]], dict[str, Any]]:
    """Doc toi da `limit` cap (duong dan anh, nhan that) tu CSV manifest, uu tien da dang lop."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Khong tim thay manifest anh mau: {manifest_path}')

    searched_bases = [manifest_path.parent.resolve(), REPO_ROOT.resolve()]
    stats: dict[str, Any] = {
        'manifest_path': str(manifest_path),
        'fieldnames': [],
        'total_rows': 0,
        'missing_path_rows': 0,
        'unresolved_file_rows': 0,
        'missing_label_rows': 0,
        'searched_bases': [str(base) for base in searched_bases],
    }

    found: list[tuple[Path, str]] = []
    seen_classes: set[str] = set()
    fallback: list[tuple[Path, str]] = []

    with manifest_path.open('r', newline='', encoding='utf-8') as handle:
        reader = csv.DictReader(handle)
        stats['fieldnames'] = list(reader.fieldnames or [])
        for row in reader:
            stats['total_rows'] += 1
            raw_path = ''
            for col in PATH_COLUMNS:
                val = str(row.get(col) or '').strip()
                if val:
                    raw_path = val
                    break
            if not raw_path:
                stats['missing_path_rows'] += 1
                continue

            candidate = Path(raw_path)
            if not candidate.is_absolute():
                for base in searched_bases:
                    if (base / candidate).is_file():
                        candidate = (base / candidate).resolve()
                        break
            if not candidate.is_file():
                stats['unresolved_file_rows'] += 1
                continue

            true_label = ''
            for col in LABEL_COLUMNS:
                val = str(row.get(col) or '').strip()
                if val:
                    true_label = val
                    break
            if not true_label:
                stats['missing_label_rows'] += 1
                continue

            entry = (candidate.resolve(), true_label)
            if true_label not in seen_classes:
                seen_classes.add(true_label)
                found.append(entry)
                if len(found) >= limit:
                    return found, stats
            else:
                fallback.append(entry)

    for entry in fallback:
        if len(found) >= limit:
            break
        found.append(entry)
    return found, stats


def _verify_smoke_prediction(
    *,
    model_rel: str,
    image_path: Path,
    true_label: str,
    class_names: list[str],
    output_shape: list[int],
    predicted_class_index: int,
) -> int:
    """Doi chieu ket qua suy luan voi nhan that theo class_names; that bai ngay neu lech."""
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    if true_label not in class_to_index:
        raise ValueError(
            f'Nhan that "{true_label}" cua anh {image_path.name} khong nam trong '
            f'recognition.class_names ({class_names}).'
        )
    expected_class_index = class_to_index[true_label]

    if len(output_shape) >= 2 and output_shape[-1] != len(class_names):
        raise RuntimeError(
            f'So chieu lop dau ra cua {model_rel} ({output_shape[-1]}) '
            f'khong khop so lop trong recognition.class_names ({len(class_names)}).'
        )

    if predicted_class_index != expected_class_index:
        pred_label = (
            class_names[predicted_class_index]
            if 0 <= predicted_class_index < len(class_names)
            else f'index={predicted_class_index}'
        )
        raise RuntimeError(
            f'Model {model_rel} du doan sai tren anh mau smoke test "{image_path.name}": '
            f'du doan lop {predicted_class_index} ("{pred_label}") != '
            f'nhan that {expected_class_index} ("{true_label}"). '
            'Dung dong goi de tranh dong bang ket qua sai vao manifest.json.'
        )
    return expected_class_index


def generate_smoke_tests(
    *,
    export_dir: Path,
    model_rel: str | None = None,
    sample_images: list[Path] | None = None,
    sample_labels: list[str] | None = None,
    dataset_manifest: Path | None = None,
    class_names: list[str] | None = None,
    input_size: int | tuple[int, int] | str | None = None,
    num_samples: int = 2,
    output_path: Path | None = None,
    runner: Callable[[Path, Any], Any] | None = None,
) -> list[dict[str, Any]]:
    """Sinh `smoke/*.npy` va `smoke_tests.json` da kiem chung voi nhan that."""
    if num_samples < 1:
        raise ValueError('num_samples phai >= 1')

    config = _load_export_config(export_dir)
    resolved_model_rel = _find_recognition_onnx(export_dir, model_rel, config)
    model_path = (export_dir / resolved_model_rel).resolve()
    resolved_classes = _resolve_class_names(config=config, explicit_class_names=class_names)

    entries: list[tuple[Path, str]] = []
    if sample_images:
        if not sample_labels or len(sample_labels) != len(sample_images):
            raise ValueError(
                'Khi dung --sample-images, bat buoc truyen --sample-labels co cung so luong '
                'de xac minh du doan khop nhan that (khong dong bang argmax chua kiem chung).'
            )
        for path, raw_label in zip(sample_images, sample_labels):
            if not path.is_file():
                raise FileNotFoundError(f'Khong tim thay anh mau smoke test: {path}')
            label = str(raw_label).strip()
            if not label:
                raise ValueError(f'Thieu nhan that cho anh mau smoke test: {path}')
            entries.append((path.resolve(), label))
    elif dataset_manifest is not None:
        entries, stats = _resolve_manifest_image_entries(dataset_manifest, limit=num_samples)
        if not entries:
            raise ValueError(
                f'Manifest {dataset_manifest} da doc {stats["total_rows"]} dong '
                f'(cac cot: {stats["fieldnames"]}) nhung khong giai duoc cap (anh, nhan that) hop le nao '
                f'[thieu cot duong dan: {stats["missing_path_rows"]}, '
                f'khong thay tep anh: {stats["unresolved_file_rows"]}, '
                f'thieu cot nhan: {stats["missing_label_rows"]}]. '
                f'Can mot cot duong dan trong {list(PATH_COLUMNS)} va mot cot nhan trong {list(LABEL_COLUMNS)}; '
                f'da thu giai duong dan tuong doi theo: {stats["searched_bases"]}.'
            )
    else:
        raise ValueError(
            'Chua truyen nguon anh mau: can truyen --dataset-manifest hoac --sample-images kem --sample-labels '
            'de sinh smoke_tests.json.'
        )
    entries = entries[:num_samples]

    if runner is None:
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
        except ImportError as error:
            raise RuntimeError(
                'Can cai dat onnxruntime va numpy de sinh smoke_tests.json tu model ONNX'
            ) from error
        session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
        inp = session.get_inputs()[0]
        height, width = _resolve_input_hw(
            onnx_input_shape=list(inp.shape),
            config=config,
            explicit_input_size=input_size,
        )

        def _ort_runner(_mpath: Path, tensor):
            outputs = session.run(None, {inp.name: tensor})
            if not outputs:
                raise RuntimeError(f'Model {resolved_model_rel} khong tra ve dau ra nao')
            return outputs[0]

        run_fn = _ort_runner
    else:
        height, width = _resolve_input_hw(
            onnx_input_shape=None,
            config=config,
            explicit_input_size=input_size,
        )
        run_fn = runner

    import numpy as np  # type: ignore[import-not-found]

    preprocess_kwargs = _extract_preprocess_kwargs(config, height, width)
    smoke_dir = export_dir / 'smoke'
    smoke_dir.mkdir(parents=True, exist_ok=True)

    print(
        f'[SMOKE-GEN] Model Recognition: {resolved_model_rel} '
        f'(input={height}x{width}, classes={len(resolved_classes)})'
    )

    cases: list[dict[str, Any]] = []
    for index, (image_path, true_label) in enumerate(entries):
        tensor = preprocess_image_to_nchw(image_path, height, width, **preprocess_kwargs)
        primary_output = run_fn(model_path, tensor)
        output_shape = [int(dim) for dim in primary_output.shape]
        predicted_index = int(np.argmax(primary_output))
        expected_class_index = _verify_smoke_prediction(
            model_rel=resolved_model_rel,
            image_path=image_path,
            true_label=true_label,
            class_names=resolved_classes,
            output_shape=output_shape,
            predicted_class_index=predicted_index,
        )

        npy_rel = f'smoke/recognition_sample_{index}.npy'
        np.save(export_dir / npy_rel, tensor)
        cases.append(
            {
                'model': resolved_model_rel,
                'input': npy_rel,
                'expected_shape': output_shape,
                'expected_class_index': expected_class_index,
                'expected_label': true_label,
            }
        )

    out = output_path or (export_dir / 'smoke_tests.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return cases


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Tu dong sinh smoke_tests.json va tep .npy mau (da doi chieu nhan that) cho model ONNX.'
    )
    parser.add_argument('--export-dir', type=Path, required=True, help='Thu muc chua .onnx va config.json')
    parser.add_argument(
        '--model',
        default=None,
        help='Duong dan tuong doi tep .onnx Recognition trong EXPORT_DIR (mac dinh doc config.json: recognition.file)',
    )
    parser.add_argument(
        '--class-order',
        default='',
        help='Thu tu nhan lop dau ra (cach nhau dau phay), mac dinh doc config.json: recognition.class_names',
    )
    parser.add_argument(
        '--input-size',
        default=None,
        help='Kich thuoc anh dau vao (vd: 320 hoac 320x320); bat buoc neu ONNX co chieu H/W dong va config.json chua khai',
    )
    parser.add_argument(
        '--dataset-manifest',
        type=Path,
        default=None,
        help='Tep CSV tap kiem thu (co image_path/crop_path va class_id/target_code/recognition_label)',
    )
    parser.add_argument(
        '--sample-images',
        type=Path,
        nargs='*',
        default=None,
        help='Danh sach tep anh mau truc tiep de tao .npy (bat buoc kem --sample-labels)',
    )
    parser.add_argument(
        '--sample-labels',
        nargs='*',
        default=None,
        help='Danh sach nhan that tuong ung voi --sample-images',
    )
    parser.add_argument('--num-samples', type=int, default=2, help='So ca smoke test can sinh (mac dinh 2)')
    parser.add_argument('--output', type=Path, default=None, help='Duong dan smoke_tests.json dau ra')
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    class_order = [item.strip() for item in args.class_order.split(',') if item.strip()] or None
    cases = generate_smoke_tests(
        export_dir=args.export_dir,
        model_rel=args.model,
        sample_images=args.sample_images,
        sample_labels=args.sample_labels,
        dataset_manifest=args.dataset_manifest,
        class_names=class_order,
        input_size=args.input_size,
        num_samples=args.num_samples,
        output_path=args.output,
    )
    out = args.output or (args.export_dir / 'smoke_tests.json')
    print(f'[SMOKE-GEN] Da sinh {len(cases)} ca smoke test (da xac minh nhan that) tai {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
