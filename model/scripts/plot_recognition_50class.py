"""Generate figures and visual diagnostics for the 50-class VAIPE benchmark."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / 'data/processed/vaipe/recognition/yolov7_50class'
BENCH_JSON = ROOT / 'model/runs/recognition/dinov2_scale_aware_50class/benchmark_50class.json'
FIG_DIR = ROOT / 'model/reports/figures-step-results'
ART_DIR = Path('/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3')

LOOKALIKE_CLUSTERS = [
    ('Nang 2 màu Ấm (Nâu/Cam/Vàng/Trắng)', [10, 2, 8, 43, 24]),
    ('Nang 2 màu Xám/Cam/Đỏ/Xanh', [19, 105, 34, 26, 61]),
    ('Thuôn trắng có rãnh / dập chữ', [89, 99, 90, 79, 38, 1]),
    ('Tròn trắng/kem dễ nhầm (Gờ/Rãnh/Trơn)', [7, 46, 70, 51, 59, 81, 80, 47, 54, 55, 73, 74]),
    ('Tròn hồng/cam/đỏ & Softgel nâu tối', [30, 84, 40, 6, 95, 97, 67, 93]),
    ('Hình đặc biệt (Trái tim / Tam giác / Dài)', [31, 41, 50, 104, 87, 64, 91, 37, 60, 29, 92, 106, 27, 75]),
]


def pad_sq(im: Image.Image) -> Image.Image:
    w, h = im.size
    m = max(w, h)
    arr = np.array(im)
    col = tuple(int(v) for v in np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]).mean(0))
    return ImageOps.expand(im, ((m - w) // 2, (m - h) // 2, m - w - (m - w) // 2, m - h - (m - h) // 2), fill=col)


def save_both(fig_or_img, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for dst in (FIG_DIR / name, ART_DIR / name):
        if isinstance(fig_or_img, Image.Image):
            fig_or_img.save(dst)
        else:
            fig_or_img.savefig(dst, dpi=180, bbox_inches='tight')


def load_best_crops() -> dict:
    """Select one high-confidence representative crop per class from train.csv."""
    best = {}
    counts = defaultdict(lambda: {'train': 0, 'validation': 0, 'test': 0})
    for sp in ('train', 'validation', 'test'):
        with (DATA_DIR / f'{sp}.csv').open() as f:
            for r in csv.DictReader(f):
                cid = int(r['class_id'])
                counts[cid][sp] += 1
                if sp == 'train':
                    sc = float(r['detector_score'])
                    if cid not in best or sc > best[cid][0]:
                        best[cid] = (sc, r['crop_path'])
    return best, counts


def plot_catalog(best: dict, counts: dict, classes: list[int]):
    cols, tile = 10, 148
    rows = (len(classes) + cols - 1) // cols
    canvas = Image.new('RGB', (cols * tile, rows * tile), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)
    for i, cid in enumerate(classes):
        x0, y0 = (i % cols) * tile, (i // cols) * tile
        with Image.open(ROOT / best[cid][1]) as im:
            th = pad_sq(im.convert('RGB')).resize((tile - 10, tile - 34))
        canvas.paste(th, (x0 + 5, y0 + 28))
        c = counts[cid]
        draw.text((x0 + 6, y0 + 4), f'ID {cid}', fill=(130, 255, 160))
        draw.text((x0 + 6, y0 + 16), f"{c['train']}/{c['validation']}/{c['test']}", fill=(210, 210, 210))
    save_both(canvas, 'vaipe_50class_catalog.png')


def plot_f1_comparison(data: dict):
    classes = data['classes']
    res_pc = data['resnet50_baseline']['test']['per_class']
    din_pc = data['dinov2_scale_aware']['test']['per_class']

    # Sort classes by DINOv2 F1 ascending so weakest classes appear prominently at top
    sorted_c = sorted(classes, key=lambda c: (din_pc[str(c)]['f1'], res_pc[str(c)]['f1']))
    y = np.arange(len(sorted_c))
    f1_res = [res_pc[str(c)]['f1'] * 100 for c in sorted_c]
    f1_din = [din_pc[str(c)]['f1'] * 100 for c in sorted_c]

    fig, ax = plt.subplots(figsize=(11, 14))
    h = 0.38
    ax.barh(y - h / 2, f1_res, height=h, label='ResNet-50 Baseline (Test)', color='#94a3b8')
    ax.barh(y + h / 2, f1_din, height=h, label='Scale-Aware DINOv2 (Test)', color='#2563eb')
    ax.set_yticks(y)
    ax.set_yticklabels([f'ID {c} (N={din_pc[str(c)]["support"]})' for c in sorted_c], fontsize=8.5)
    ax.set_xlim(0, 106)
    ax.set_xlabel('F1-Score (%) trên tập Held-out Test (4.477 mẫu)')
    ax.set_title('So Sánh F1-Score Từng Lớp (50 Lớp VAIPE — Held-out Test)', fontsize=13, fontweight='bold')
    ax.axvline(90, color='#ef4444', linestyle='--', linewidth=0.9, alpha=0.6)
    ax.axvline(95, color='#10b981', linestyle='--', linewidth=0.9, alpha=0.6)
    ax.grid(axis='x', linestyle=':', alpha=0.5)
    ax.legend(loc='lower right')
    plt.tight_layout()
    save_both(fig, 'vaipe_50class_f1_comparison.png')
    plt.close(fig)


def plot_confusion_and_lookalikes(data: dict, best: dict):
    classes = data['classes']
    cm = np.array(data['dinov2_scale_aware']['test']['confusion_matrix'], dtype=np.float64)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums * 100.0

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=100)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=90, fontsize=7.5)
    ax.set_yticklabels(classes, fontsize=7.5)
    ax.set_xlabel('Predicted Class ID')
    ax.set_ylabel('True Class ID')
    ax.set_title('Ma Trận Nhầm Lẫn Chuẩn Hóa (%) — Scale-Aware DINOv2 (50 Lớp, Test Set)', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Recall (%)')
    plt.tight_layout()
    save_both(fig, 'vaipe_50class_confusion_matrix.png')
    plt.close(fig)

    # Top confused pairs visual comparison sheet (6 hardest pairs on Test)
    pairs = data['dinov2_scale_aware']['test']['top_confused_pairs'][:6]
    if pairs:
        tile_w, tile_h = 380, 145
        canvas = Image.new('RGB', (tile_w, len(pairs) * tile_h), (28, 28, 30))
        draw = ImageDraw.Draw(canvas)
        res_pc = data['resnet50_baseline']['test']['per_class']
        din_pc = data['dinov2_scale_aware']['test']['per_class']
        for idx, p in enumerate(pairs):
            tc, pc, cnt, sup = p['true_class'], p['pred_class'], p['count'], p['true_support']
            y0 = idx * tile_h
            with Image.open(ROOT / best[tc][1]) as it, Image.open(ROOT / best[pc][1]) as ip:
                canvas.paste(pad_sq(it.convert('RGB')).resize((110, 110)), (12, y0 + 26))
                canvas.paste(pad_sq(ip.convert('RGB')).resize((110, 110)), (148, y0 + 26))
            draw.text((12, y0 + 6), f'True ID {tc} vs Pred ID {pc} ({cnt}/{sup} nham)', fill=(255, 180, 100))
            draw.text((272, y0 + 42), f'DINO F1:\n{din_pc[str(tc)]["f1"]*100:.1f}%', fill=(120, 255, 160))
            draw.text((272, y0 + 86), f'ResNet F1:\n{res_pc[str(tc)]["f1"]*100:.1f}%', fill=(200, 200, 220))
        save_both(canvas, 'vaipe_50class_top_confused_pairs.png')


def main():
    best, counts = load_best_crops()
    data = json.loads(BENCH_JSON.read_text())
    plot_catalog(best, counts, data['classes'])
    plot_f1_comparison(data)
    plot_confusion_and_lookalikes(data, best)
    print('All 50-class benchmark charts saved successfully.')


if __name__ == '__main__':
    main()
