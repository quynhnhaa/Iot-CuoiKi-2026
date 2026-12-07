"""Generate contact sheets of sample pills for the 7 target VAIPE classes.

Outputs:
  - model/reports/figures-step-results/hinh-anh-7-class-thuoc-vaipe.png
  - model/reports/figures-step-results/class_{10,46,51,64,89,91,99}.png
  - Copies of all 8 figures in the conversation artifact directory
"""

import shutil
from pathlib import Path
from PIL import Image, ImageOps
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
VAL_DIR = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/validation'
FIG_DIR = ROOT / 'model/reports/figures-step-results'
ARTIFACT_DIR = Path('/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3')

CLASS_DESCRIPTIONS = {
    10: 'Class 10: Viên nang cứng 2 màu Đỏ - Vàng (Capsule có khớp nối)',
    46: 'Class 46: Viên nén tròn nhỏ, trắng/ngà, mặt dập số "5" & mặt trơn',
    51: 'Class 51: Viên nén tròn trắng vát cạnh, mặt dập "F 250" & mặt trơn',
    64: 'Class 64: Viên nén tròn bao phim màu Đen / Xanh đen đậm, bề mặt bóng',
    89: 'Class 89: Viên nén thuôn dài (Caplet) trắng, rãnh chia & chữ "PANADOL EX"',
    91: 'Class 91: Viên nén thuôn dài (Caplet) hồng, rãnh chia sâu & dập logo',
    99: 'Class 99: Viên nén thuôn dài (Caplet) trắng, rãnh chia & chữ "TATANOL"',
}

# Curated indices showing both faces (scored/plain and embossed/logo) clearly
REPRESENTATIVE_INDICES = {
    10: [26, 78, 156, 234],
    46: [0, 4, 12, 44],
    51: [76, 95, 133, 171],
    64: [58, 87, 174, 203],
    89: [46, 207, 253, 345],
    91: [0, 62, 217, 248],
    99: [60, 100, 120, 180],
}

CLASSES = [10, 46, 51, 64, 89, 91, 99]
NUM_SAMPLES = 4


def select_class_images(cid: int) -> list[Path]:
    """Return 4 representative sample crop paths for a given VAIPE class ID."""
    c_dir = VAL_DIR / str(cid)
    img_paths = sorted(c_dir.glob('*.jpg'))
    indices = REPRESENTATIVE_INDICES.get(cid, [])
    if indices and max(indices) < len(img_paths):
        return [img_paths[idx] for idx in indices]
    step = max(1, len(img_paths) // NUM_SAMPLES)
    return [img_paths[i * step] for i in range(NUM_SAMPLES)]


def render_tile(ax, img_path: Path) -> None:
    """Render one EXIF-corrected pill crop onto a bordered matplotlib axis."""
    with Image.open(img_path) as raw:
        img = ImageOps.exif_transpose(raw).convert('RGB')
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor('#94A3B8')
        spine.set_linewidth(1.5)


def save_and_mirror(fig, out_path: Path) -> None:
    """Save figure to repo figures directory and mirror copy to artifacts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_path, ARTIFACT_DIR / out_path.name)


def generate_composite(samples_by_class: dict[int, list[Path]]) -> None:
    """Render all 7 classes into one vertical 7x4 comparison contact sheet."""
    fig, axes = plt.subplots(len(CLASSES), NUM_SAMPLES, figsize=(12, 18.5), dpi=250)
    plt.subplots_adjust(top=0.935, bottom=0.02, left=0.05, right=0.95, hspace=0.40, wspace=0.15)
    fig.suptitle(
        'HÌNH ẢNH MẪU 7 LOẠI THUỐC ĐÍCH TRONG HỆ THỐNG (VAIPE 7-CLASS)',
        fontsize=15, fontweight='bold', color='#0F172A', y=0.97,
    )

    for row_idx, cid in enumerate(CLASSES):
        for col_idx, p in enumerate(samples_by_class[cid]):
            render_tile(axes[row_idx, col_idx], p)

        row_y = 0.935 - row_idx * (0.915 / len(CLASSES))
        fig.text(
            0.05, row_y + 0.002, CLASS_DESCRIPTIONS[cid],
            fontsize=11, fontweight='bold', color='#1E293B',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='#F1F5F9', edgecolor='#CBD5E1', lw=1.2),
        )

    out_path = FIG_DIR / 'hinh-anh-7-class-thuoc-vaipe.png'
    save_and_mirror(fig, out_path)
    print(f'Saved composite contact sheet: {out_path}')


def generate_individual_strip(cid: int, paths: list[Path]) -> None:
    """Render one horizontal 1x4 figure strip with verified title for a single class."""
    fig, axes = plt.subplots(1, NUM_SAMPLES, figsize=(10.5, 3.0), dpi=200)
    plt.subplots_adjust(top=0.80, bottom=0.05, left=0.02, right=0.98, wspace=0.10)
    fig.suptitle(CLASS_DESCRIPTIONS[cid], fontsize=12.5, fontweight='bold', color='#0F172A', y=0.93)

    for ax, p in zip(axes, paths):
        render_tile(ax, p)

    out_path = FIG_DIR / f'class_{cid}.png'
    save_and_mirror(fig, out_path)
    print(f'Saved class strip: {out_path}')


def main() -> None:
    samples = {cid: select_class_images(cid) for cid in CLASSES}
    generate_composite(samples)
    for cid in CLASSES:
        generate_individual_strip(cid, samples[cid])


if __name__ == '__main__':
    main()
