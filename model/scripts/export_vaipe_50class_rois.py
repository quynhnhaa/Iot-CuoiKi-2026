"""Export a dedicated 50-class VAIPE ROI dataset (including visually similar clusters).

Selection criteria (computed on VAIPE non-107 matched YOLOv7 ROIs across train/val/test):
- All 49 classes meeting strict support across all 3 splits (train >= 20, validation >= 5, test >= 5)
- Plus Class 90 (train=75, val=7, test=4), completing the scored white oblong trio {89, 90, 99}

Outputs are isolated under data/processed/vaipe/recognition/yolov7_50class/ so existing
7-class, 11-class, and captured datasets are untouched.
"""
import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
REC_ROOT = ROOT / 'data/processed/vaipe/recognition'
OUT_DIR = REC_ROOT / 'yolov7_50class'

SELECTED_50_CLASSES = [
    1, 2, 6, 7, 8, 10, 19, 24, 26, 27,
    29, 30, 31, 34, 37, 38, 40, 41, 43, 46,
    47, 50, 51, 54, 55, 59, 60, 61, 64, 67,
    70, 73, 74, 75, 79, 80, 81, 84, 87, 89,
    90, 91, 92, 93, 95, 97, 99, 104, 105, 106,
]

CSV_FIELDS = [
    'image_id', 'annotation_index', 'class_id', 'group_id',
    'image_path', 'crop_path', 'detector_score', 'match_iou',
    'crop_left', 'crop_top', 'crop_right', 'crop_bottom',
    'img_w', 'img_h',
]


def collect_split_rows(split: str, allowed_set: set[int]) -> list[dict]:
    """Gather matched YOLOv7 ROI rows from 7-class and unknown-class manifests."""
    rows = []
    for folder in ('yolov7_rois', 'yolov7_unknown'):
        src_csv = REC_ROOT / folder / f'{split}.csv'
        with src_csv.open(newline='') as f:
            for r in csv.DictReader(f):
                if int(r['class_id']) in allowed_set:
                    rows.append(r)
    return rows


def process_image_group(args: tuple) -> list[dict]:
    """Open one source image, extract all matched ROIs in it, and save clean crops."""
    split, img_rel_path, img_rows = args
    with Image.open(ROOT / img_rel_path) as raw:
        im = ImageOps.exif_transpose(raw).convert('RGB')
        iw, ih = im.size
        out_rows = []
        for r in img_rows:
            cid = int(r['class_id'])
            cl, ct = max(0, int(r['crop_left'])), max(0, int(r['crop_top']))
            cr, cb = min(iw, int(r['crop_right'])), min(ih, int(r['crop_bottom']))
            if cr <= cl or cb <= ct:
                continue
            dst = OUT_DIR / split / str(cid) / f"{r['image_id']}_{r['annotation_index']}.jpg"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                im.crop((cl, ct, cr, cb)).save(dst, quality=95, subsampling=0)
            out_rows.append({
                'image_id': r['image_id'],
                'annotation_index': r['annotation_index'],
                'class_id': cid,
                'group_id': r['group_id'],
                'image_path': img_rel_path,
                'crop_path': str(dst.relative_to(ROOT)),
                'detector_score': r['detector_score'],
                'match_iou': r['match_iou'],
                'crop_left': cl,
                'crop_top': ct,
                'crop_right': cr,
                'crop_bottom': cb,
                'img_w': iw,
                'img_h': ih,
            })
        return out_rows


def export_split(split: str, allowed_set: set[int]) -> dict:
    """Export all crops and geometry-enriched CSV manifest for one split."""
    rows = collect_split_rows(split, allowed_set)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r['image_path']].append(r)

    tasks = [(split, img_p, g_rows) for img_p, g_rows in grouped.items()]
    exported = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for batch in pool.map(process_image_group, tasks):
            exported.extend(batch)

    exported.sort(key=lambda x: (x['class_id'], x['image_id'], int(x['annotation_index'])))
    csv_out = OUT_DIR / f'{split}.csv'
    with csv_out.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(exported)

    cls_counts = defaultdict(int)
    for r in exported:
        cls_counts[r['class_id']] += 1
    return {
        'total_crops': len(exported),
        'num_classes': len(cls_counts),
        'class_counts': {str(k): cls_counts[k] for k in sorted(cls_counts)},
    }


def main():
    assert len(SELECTED_50_CLASSES) == 50
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    allowed_set = set(SELECTED_50_CLASSES)

    summary = {
        'selected_classes': SELECTED_50_CLASSES,
        'num_classes': len(SELECTED_50_CLASSES),
        'splits': {},
    }
    for split in ('train', 'validation', 'test'):
        print(f'Exporting {split} split for 50 classes...', flush=True)
        info = export_split(split, allowed_set)
        summary['splits'][split] = info
        print(f"  -> {split}: {info['total_crops']} crops across {info['num_classes']} classes", flush=True)

    (OUT_DIR / 'export-report.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'Saved 50-class export report to {OUT_DIR / "export-report.json"}')


if __name__ == '__main__':
    main()
