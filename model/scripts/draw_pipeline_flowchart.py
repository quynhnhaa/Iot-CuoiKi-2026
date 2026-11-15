"""Generate a publication-quality flowchart of the complete AI Pipeline.

Outputs:
  - model/reports/figures-step-results/09-so-do-pipeline-thuat-toan.png (300 DPI)
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_PNG = ROOT / 'model/reports/figures-step-results/09-so-do-pipeline-thuat-toan.png'


def draw_box(ax, x, y, w, h, text, title=None, box_type='process', subtitle=None):
    """Draw a styled flowchart box with clear hierarchical typography."""
    styles = {
        'start': {'face': '#2563EB', 'edge': '#1D4ED8', 'title_color': '#FFFFFF', 'text_color': '#DBEAFE'},
        'process': {'face': '#F8FAFC', 'edge': '#64748B', 'title_color': '#0F172A', 'text_color': '#334155'},
        'decision': {'face': '#FEF3C7', 'edge': '#D97706', 'title_color': '#92400E', 'text_color': '#78350F'},
        'success': {'face': '#DCFCE7', 'edge': '#16A34A', 'title_color': '#166534', 'text_color': '#14532D'},
        'danger': {'face': '#FEE2E2', 'edge': '#DC2626', 'title_color': '#991B1B', 'text_color': '#7F1D1D'},
        'warning': {'face': '#FFEDD5', 'edge': '#EA580C', 'title_color': '#9A3412', 'text_color': '#7C2D12'},
        'info': {'face': '#E0E7FF', 'edge': '#4F46E5', 'title_color': '#3730A3', 'text_color': '#312E81'},
    }
    st = styles.get(box_type, styles['process'])
    
    # Rounded rectangle
    box = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.08,rounding_size=0.15",
        linewidth=2.0, edgecolor=st['edge'], facecolor=st['face'],
        zorder=3
    )
    ax.add_patch(box)
    
    # Text positioning
    if title and text:
        ax.text(x, y + h * 0.22, title, ha='center', va='center',
                fontsize=11, fontweight='bold', color=st['title_color'], zorder=4)
        ax.text(x, y - h * 0.18, text, ha='center', va='center',
                fontsize=9.5, fontweight='normal', color=st['text_color'], zorder=4, multialignment='center')
    else:
        content = title if title else text
        ax.text(x, y, content, ha='center', va='center',
                fontsize=10.5, fontweight='bold' if title else 'normal', color=st['title_color'], zorder=4, multialignment='center')


def draw_arrow(ax, x1, y1, x2, y2, label=None, label_pos='center', color='#475569', label_side='right'):
    """Draw a styled directional connection line with optional label."""
    ax.annotate(
        '', xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2.0, mutation_scale=16),
        zorder=2
    )
    if label:
        lx = (x1 + x2) / 2
        ly = (y1 + y2) / 2
        offset_x = 0.25 if label_side == 'right' else -0.25
        ax.text(lx + offset_x, ly, label, ha='center', va='center',
                fontsize=9.0, fontweight='bold', color='#1E293B',
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#FFFFFF", edgecolor="#CBD5E1", lw=1.0),
                zorder=5)


def generate_flowchart():
    fig, ax = plt.subplots(figsize=(15, 21), dpi=300)
    ax.set_xlim(-7.5, 7.5)
    ax.set_ylim(-19.5, 1.5)
    ax.axis('off')

    # Title Banner
    ax.text(0, 1.0, "KIẾN TRÚC & SƠ ĐỒ LUỒNG THUẬT TOÁN PIPELINE AI 3 TẦNG CLOSED-SET",
            ha='center', va='center', fontsize=16, fontweight='bold', color='#0F172A')
    ax.text(0, 0.45, "Hệ Thống Đếm & Phân Loại Thuốc Tự Động (VAIPE 7-Class + EfficientNetV2-S Hard-Negatives)",
            ha='center', va='center', fontsize=11, fontstyle='italic', color='#475569')

    # 1. Start Node
    draw_box(ax, 0, -0.6, 5.8, 0.9,
             text=None, title="Ảnh từ Camera Buồng Chụp (RGB 640x640)", box_type='start')

    # Arrow to Frame Validation
    draw_arrow(ax, 0, -1.05, 0, -1.9)

    # 2. Frame Check
    draw_box(ax, 0, -2.5, 6.2, 1.1,
             title="Tầng 0: Kiểm Tra Tính Toàn Vẹn Khung Hình",
             text="Giải mã ảnh thành công? • Độ sáng trung bình [30, 240]?\nĐộ nét (Laplacian Var) >= Ngưỡng chống nhòe?",
             box_type='decision')

    # Branch: Frame Invalid -> WRONG_DRUG
    draw_arrow(ax, 3.1, -2.5, 5.3, -2.5, label="Lỗi ảnh", label_side='right')
    draw_box(ax, 6.3, -2.5, 2.0, 1.0,
             title="WRONG_DRUG", text="Ảnh hỏng / Mờ\nGiữ lại thủ công", box_type='danger')

    # Branch: Frame OK -> YOLOv7
    draw_arrow(ax, 0, -3.05, 0, -4.0, label="Hợp lệ", label_side='right')

    # 3. Tầng 1: YOLOv7 Detector
    draw_box(ax, 0, -4.7, 6.2, 1.2,
             title="Tầng 1: YOLOv7 Pill Detector",
             text="Quét toàn ảnh • Dự đoán Bounding Box [x1, y1, x2, y2]\nĐếm số lượng viên thuốc phát hiện (N)",
             box_type='process')

    draw_arrow(ax, 0, -5.3, 0, -6.3)

    # 4. Check Pill Count
    draw_box(ax, 0, -6.9, 5.0, 1.0,
             title="Kiểm Tra Số Lượng Viên (N)",
             text="N == 1 (Chuẩn một viên) ?",
             box_type='decision')

    # Branch N = 0 -> EMPTY_FRAME
    draw_arrow(ax, -2.5, -6.9, -5.2, -6.9, label="N = 0", label_side='left')
    draw_box(ax, -6.2, -6.9, 2.0, 1.0,
             title="EMPTY_FRAME", text="Không có thuốc\nMâm quay tiếp", box_type='warning')

    # Branch N > 1 -> MULTIPLE_PILLS
    draw_arrow(ax, 2.5, -6.9, 5.2, -6.9, label="N > 1", label_side='right')
    draw_box(ax, 6.2, -6.9, 2.0, 1.0,
             title="MULTIPLE_PILLS", text="Nhiều viên kẹt\nDừng máy / Còi", box_type='warning')

    # Branch N = 1 -> Crop ROI
    draw_arrow(ax, 0, -7.4, 0, -8.3, label="N = 1", label_side='right')

    # 5. Crop & Preprocess
    draw_box(ax, 0, -8.9, 6.2, 1.0,
             title="Tiền Xử Lý & Cắt Vùng Quan Tâm (ROI)",
             text="Crop ROI viên thuốc • Mở rộng lề biên 5%\nResize 224x224 (Defect) & 360x360 (PIM) • Chuẩn hóa ImageNet",
             box_type='process')

    draw_arrow(ax, 0, -9.4, 0, -10.3)

    # 6. Tầng 2: FGVC-PIM ResNet-50
    draw_box(ax, 0, -11.0, 6.6, 1.2,
             title="Tầng 2: FGVC-PIM ResNet-50 (Nhận Diện Thuốc)",
             text="Trích xuất đặc trưng hạt mịn (Fine-Grained) 7 lớp\nTính Softmax Top-1 (c*), Confidence Margin = Top1 - Top2",
             box_type='process')

    draw_arrow(ax, 0, -11.6, 0, -12.5)

    # 7. Gate 2: Dual-Gated Calibration
    draw_box(ax, 0, -13.2, 6.6, 1.2,
             title="Cơ Chế Khóa Kép (Dual-Gated Calibration)",
             text="1. Dự đoán c* khớp Target_ID chỉ định?\n2. Confidence >= min_conf (c)? • 3. Margin >= min_margin (c)?",
             box_type='decision')

    # Branch Gate 2 False -> WRONG_DRUG
    draw_arrow(ax, 3.3, -13.2, 5.3, -13.2, label="Không khớp", label_side='right')
    draw_box(ax, 6.3, -13.2, 2.0, 1.0,
             title="WRONG_DRUG", text="Thuốc sai loại\nGạt ngăn thu hồi", box_type='danger')

    # Branch Gate 2 True -> Tầng 3 Defect
    draw_arrow(ax, 0, -13.8, 0, -14.7, label="Khớp mục tiêu", label_side='right')

    # 8. Tầng 3: EfficientNetV2-S Retrained
    draw_box(ax, 0, -15.4, 6.6, 1.2,
             title="Tầng 3: EfficientNetV2-S (Kiểm Tra Khuyết Tật)",
             text="Trọng số đã học Hard Negatives (VAIPE 7-Class)\nHiểu rãnh chia đôi & chữ dập là NORMAL • Tính P(defective)",
             box_type='process')

    draw_arrow(ax, 0, -16.0, 0, -16.9)

    # 9. Gate 3: Defect Check
    draw_box(ax, 0, -17.5, 6.2, 1.0,
             title="Kiểm Tra Ngưỡng Lỗi Ngoại Quan",
             text="P(defective) < tau_defect (0.30 - 0.40) ?",
             box_type='decision')

    # Branch Defect True -> DEFECTIVE
    draw_arrow(ax, 3.1, -17.5, 5.3, -17.5, label="Lỗi (Nứt/Mẻ)", label_side='right')
    draw_box(ax, 6.3, -17.5, 2.0, 1.0,
             title="DEFECTIVE", text="Viên nứt/mẻ/vỡ\nGạt ngăn phế phẩm", box_type='danger')

    # Branch Defect False -> ACCEPTED
    draw_arrow(ax, 0, -18.0, 0, -18.8, label="Lành lặn", label_side='right')

    # 10. ACCEPTED Action
    draw_box(ax, 0, -19.2, 5.6, 0.8,
             title="ACCEPTED (Phê Duyệt Xả Lọ)",
             text="release_allowed = True • Kích hoạt Servo xả lọ • Đếm: Count = Count + 1",
             box_type='success')

    # Summary Stats Watermark Box
    stats_box = patches.FancyBboxPatch(
        (-7.2, -16.5), 2.8, 4.0,
        boxstyle="round,pad=0.1,rounding_size=0.1",
        linewidth=1.5, edgecolor="#94A3B8", facecolor="#F1F5F9", zorder=2
    )
    ax.add_patch(stats_box)
    ax.text(-5.8, -13.0, "HIỆU NĂNG HỆ THỐNG", ha='center', va='center', fontsize=9.5, fontweight='bold', color="#0F172A")
    stats_text = (
        "• Top-1 Acc: 98.51%\n"
        "• Specificity: 99.96%\n"
        "• FAR lọt sai: 0.04%\n"
        "• VAIPE FA: 0.10%\n"
        "• ID 91 FA: 0.00%\n"
        "• Defect Rec: 87-91%\n"
        "• Acceptance: >98%\n"
        "• CPU Latency: ~77 ms"
    )
    ax.text(-5.8, -14.9, stats_text, ha='center', va='center', fontsize=8.5, color="#334155")

    plt.tight_layout()
    OUTPUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(OUTPUT_PNG, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Successfully generated flowchart PNG at: {OUTPUT_PNG}")


if __name__ == '__main__':
    generate_flowchart()
