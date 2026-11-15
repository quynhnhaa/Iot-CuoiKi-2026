"""Render static figures for BAO-CAO-DIEN-GIAI-KET-QUA-TUNG-BUOC.md.

Values are transcribed from the linked experiment reports; the figures intentionally
keep incompatible evaluation protocols in separate panels.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUT = Path(__file__).resolve().parents[1] / "reports" / "figures-step-results"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white", "savefig.facecolor": "white"})
BLUE = "#2563eb"
TEAL = "#0f766e"
RED = "#dc2626"
ORANGE = "#ea580c"
GRAY = "#64748b"


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def label_bars(ax, bars, fmt="{:.0f}"):
    for b in bars:
        v = b.get_width()
        ax.text(v + ax.get_xlim()[1] * 0.012, b.get_y() + b.get_height() / 2,
                fmt.format(v), va="center", fontsize=9)


# 1: Data split. One chart for images; box counts in a separate panel.
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
splits = ["Train", "Validation", "Test"]
for ax, vals, title, xmax in zip(axes, ([6633, 1421, 1422], [21103, 5794, 5810]),
                                 ("Số ảnh", "Số box viên"), (7600, 24500)):
    bars = ax.barh(splits[::-1], vals[::-1], color=[GRAY, TEAL, BLUE][::-1], height=0.55)
    ax.set_xlim(0, xmax)
    ax.set_title(title, weight="bold")
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    label_bars(ax, bars)
fig.suptitle("VAIPE: 9.476 cặp hợp lệ, chia theo nhóm chụp", weight="bold", fontsize=14)
save(fig, "01-vaipe-split.png")


# 2: Detection AP and threshold audit, not speed comparison.
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained")
names = ["YOLOv7", "YOLO11s", "DINO"]
ap = [74.22, 73.09, 71.47]
y = np.arange(3)
bars = axes[0].barh(y, ap, color=[BLUE, TEAL, GRAY], height=.58)
axes[0].set_yticks(y, names)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 90)
axes[0].set_xlabel("COCO AP@0.5:0.95 trên test (%)")
axes[0].set_title("Chất lượng hộp qua nhiều ngưỡng", weight="bold")
label_bars(axes[0], bars, "{:.2f}%")
w = .35
axes[1].bar(y-w/2, [32, 66, 37], width=w, label="FP: hộp thừa", color=ORANGE)
axes[1].bar(y+w/2, [19, 33, 27], width=w, label="FN: bỏ sót", color=RED)
axes[1].set_xticks(y, names)
axes[1].set_ylim(0, 80)
axes[1].set_ylabel("Số hộp/viên trên 1.422 ảnh test")
axes[1].set_title("Chẩn đoán tại confidence 0,25", weight="bold")
axes[1].legend(frameon=False, loc="upper right", fontsize=9)
for container in axes[1].containers:
    axes[1].bar_label(container, padding=2, fontsize=9)
fig.suptitle("Tầng 1 — Phát hiện viên", weight="bold", fontsize=14)
save(fig, "02-detector-comparison.png")


# 3: Seven-class F1. Does not imply open-set performance.
fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
ids = ["64", "91", "89", "99", "51", "46", "10"]
f1 = [99.88, 99.25, 95.03, 93.99, 98.88, 97.53, 100.0]
bars = ax.bar(ids, f1, color=[BLUE if x >= 97 else ORANGE for x in f1], width=.62)
ax.set_ylim(88, 104)
ax.set_ylabel("F1 trên ROI test của từng ID (%)")
ax.set_xlabel("ID hình ảnh VAIPE")
ax.set_title("Tầng 2 — Nhận diện 7 ID đã biết: macro F1 = 97,79% (trục Y phóng to)", weight="bold")
ax.bar_label(bars, labels=[f"{v:.2f}" for v in f1], padding=3, fontsize=9)
ax.text(.5, -.22, "Closed-set: không đo khả năng từ chối thuốc ngoài 7 ID", transform=ax.transAxes,
        ha="center", color=RED, fontsize=10)
save(fig, "03-recognition-seven-ids.png")


def tradeoff(name, labels, known_pct, unknown, subtitle, xlim, ylim):
    fig, ax = plt.subplots(figsize=(10.5, 5.7), layout="constrained")
    colors = [BLUE] + [TEAL] * (len(labels)-1)
    for i, (lab, x, yy) in enumerate(zip(labels, known_pct, unknown)):
        ax.scatter(x, yy, s=140, color=colors[i], edgecolor="white", linewidth=1.2, zorder=3)
        ax.annotate(lab, (x, yy), xytext=(7, 7 if i % 2 == 0 else -14), textcoords="offset points", fontsize=9)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("Viên đúng được nhận (%) → tốt hơn")
    ax.set_ylabel("Số trường hợp ID lạ lọt ↓ tốt hơn")
    ax.grid(alpha=.2)
    ax.set_title(name, weight="bold", fontsize=13)
    fig.text(.5, -.015, subtitle, ha="center", fontsize=9, color=GRAY)
    filenames = {"04": "04-open-set-historical.png", "05": "05-open-set-corrected.png",
                 "06": "06-target-verification.png"}
    save(fig, filenames[name.split(" — ")[0]])


# 4: Historical protocol after common holdout; 107 still present.
tradeoff("04 — Các thử nghiệm open-set trước sửa nhãn 107",
         ["MLP rejector", "Verifier theo ID", "Fine-tune PIM", "Thêm màu"],
         [25.03, 39.75, 42.78, 29.30], [2, 14, 29, 3],
         "Validation: 727 known / 1.710 unknown; unknown còn chứa nhãn 107. Không dùng để kết luận vận hành.",
         (18, 53), (-2, 35))


# 5: Corrected identity-agnostic protocol.
tradeoff("05 — Open-set sau khi loại nhãn 107",
         ["Cổng gốc", "Feature không gian", "MSP", "Mahalanobis", "kNN k=1", "Tâm âm train", "DINOv2 strict"],
         [55.57, 53.23, 19.94, 25.72, 8.25, 28.47, 48.56], [26, 25, 36, 26, 7, 3, 32],
         "727 known / 1.414 ID lạ chưa thấy. Cùng tập đánh giá; DINOv2 strict dùng chính sách chấm khác.",
         (0, 67), (-2, 44))


# 6: Target-conditioned comparisons, unknown is summed over seven target scenarios.
tradeoff("06 — Xác minh theo thuốc mục tiêu",
         ["Cổng gốc", "MLP", "Mạng so cặp", "PIM × CLS", "Đa cửa sổ", "NNDR", "PatchCore top-10"],
         [337/727*100, 368/727*100, 283/727*100, 346/727*100, 352/727*100, 153/727*100, 58/727*100],
         [24, 25, 40, 16, 20, 5, 2],
         "727 known; số lỗi gộp 7 tình huống mục tiêu trên cùng 1.414 ROI lạ, không phải FAR một mẻ máy.",
         (0, 62), (-3, 47))


# 7: Defect within-domain validation vs out-of-domain pillQC, with explicit denominators.
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.2), layout="constrained")
labs = ["EffNet đóng băng", "EffNet fine-tune"]
bars = axes[0].barh(labs, [29/30*100, 30/30*100], color=[GRAY, BLUE], height=.48)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 115)
axes[0].set_xlabel("Recall lỗi trên PharmaVision validation (%)")
axes[0].set_title("Cùng miền: 30 viên lỗi, 30 viên tốt", weight="bold")
for b, t in zip(bars, ["29/30; FP 19/30", "30/30; FP 8/30"]):
    axes[0].text(b.get_width()+2, b.get_y()+b.get_height()/2, t, va="center", fontsize=9)
bars = axes[1].barh(["PharmaVision val", "pillQC"], [100, 26/43*100], color=[BLUE, RED], height=.48)
axes[1].invert_yaxis()
axes[1].set_xlim(0, 115)
axes[1].set_xlabel("Recall lỗi của EfficientNetV2-S fine-tune (%)")
axes[1].set_title("Đổi miền ảnh, giữ nguyên checkpoint/ngưỡng", weight="bold")
for b, t in zip(bars, ["30/30", "26/43; bỏ sót 17"]):
    axes[1].text(b.get_width()+2, b.get_y()+b.get_height()/2, t, va="center", fontsize=9)
fig.suptitle("Tầng 4 — Kiểm tra viên lỗi", weight="bold", fontsize=14)
save(fig, "07-defect-domain-shift.png")


# 8: Out-of-domain defect alternatives; visible trade-off with false positives.
fig, ax = plt.subplots(figsize=(10.5, 5.4), layout="constrained")
rows = [
    ("EffNet gốc", 26/43*100, 2/149*100),
    ("BN-TTA pilot 50:50", 23/43*100, 0),
    ("BN-TTA pillQC", 39/43*100, 34/149*100),
    ("PatchCore PharmaVision", 39/43*100, 57/149*100),
    ("PatchCore pillQC", 35/43*100, 5/74*100),
    ("PatchCore vết nhân tạo*", 38.2/43*100, 3.7/74*100),
]
for i, (lab, recall, fpr) in enumerate(rows):
    ax.scatter(fpr, recall, s=150, color=BLUE if i == 0 else (ORANGE if i in (2, 3) else TEAL),
               edgecolor="white", linewidth=1, zorder=3)
    ax.annotate(lab, (fpr, recall), xytext=(7, 6 if i % 2 == 0 else -13), textcoords="offset points", fontsize=9)
ax.set_xlim(-2, 47)
ax.set_ylim(35, 103)
ax.set_xlabel("Viên tốt báo lỗi (%) ↓ tốt hơn")
ax.set_ylabel("Viên sứt bắt được (%) ↑ tốt hơn")
ax.grid(alpha=.2)
ax.set_title("Các lần thử nhánh lỗi trên pillQC", weight="bold", fontsize=13)
fig.text(.5, -.015, "*Trung bình 6 cách chia; ngưỡng từ vết sứt nhân tạo. PatchCore cùng miền đã thấy viên tốt pillQC.",
         ha="center", fontsize=9, color=GRAY)
save(fig, "08-defect-alternatives.png")

print(f"Generated 8 figures in {OUT}")
