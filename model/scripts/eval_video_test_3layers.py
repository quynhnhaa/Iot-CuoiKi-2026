"""End-to-End 3-Layer AI Pipeline Evaluation on the Independent Test Video (.MOV).

Runs Layer 1 (YOLOv7) -> Layer 2 (Scale-Aware DINOv2 5-Drugs) -> Layer 3 (EfficientNetV2-S Defect)
on the clean keyframes of the 67-second independent test video, computes exact accuracy,
and exports an annotated visual summary grid + annotated demo video.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
from infer_yolov7_cpu_safe import load_detector, detect  # noqa: E402
from train_recognition_dinov2_scale_v3 import ScaleAwareDINOv2, CosineClassifier, pad_to_square  # noqa: E402

# Ground truth mapping for clean frames (no hand occlusion) in the 67s test video
CLEAN_TEST_GT = {
    'sec_00.jpg': ('0.pracetam800', 'normal'),
    'sec_01.jpg': ('0.pracetam800', 'normal'),
    'sec_04.jpg': ('0.pracetam800', 'normal'),
    'sec_05.jpg': ('0.pracetam800', 'normal'),
    'sec_06.jpg': ('0.pracetam800', 'normal'),
    'sec_09.jpg': ('0.pracetam800', 'normal'),
    'sec_10.jpg': ('0.pracetam800', 'normal'),
    'sec_14.jpg': ('3.neuropyl800', 'normal'),
    'sec_15.jpg': ('3.neuropyl800', 'normal'),
    'sec_16.jpg': ('3.neuropyl800', 'normal'),
    'sec_17.jpg': ('3.neuropyl800', 'normal'),
    'sec_18.jpg': ('3.neuropyl800', 'normal'),
    'sec_20.jpg': ('3.neuropyl800', 'normal'),
    'sec_23.jpg': ('3.neuropyl800', 'normal'),
    'sec_24.jpg': ('3.neuropyl800', 'normal'),
    'sec_28.jpg': ('2.betahistin24at', 'normal'),
    'sec_29.jpg': ('2.betahistin24at', 'normal'),
    'sec_30.jpg': ('2.betahistin24at', 'normal'),
    'sec_33.jpg': ('2.betahistin24at', 'normal'),
    'sec_34.jpg': ('2.betahistin24at', 'normal'),
    'sec_41.jpg': ('2.betahistin24at', 'defective'),
    'sec_47.jpg': ('2.betahistin24at', 'defective'),
    'sec_48.jpg': ('2.betahistin24at', 'defective'),
    'sec_52.jpg': ('0.pracetam800', 'normal'),
    'sec_53.jpg': ('0.pracetam800', 'normal'),
    'sec_56.jpg': ('0.pracetam800', 'defective'),
    'sec_57.jpg': ('0.pracetam800', 'defective'),
    'sec_61.jpg': ("modom's", 'normal'),
    'sec_64.jpg': ('1.haxium40', 'normal'),
    'sec_66.jpg': ('1.haxium40', 'normal'),
}


def compute_geo(cl, ct, cr, cb, iw, ih):
    cw = max(1.0, float(cr - cl))
    ch = max(1.0, float(cb - ct))
    w_rel = cw / iw
    h_rel = ch / ih
    rel_diag = np.sqrt(w_rel ** 2 + h_rel ** 2)
    rel_area = np.sqrt(w_rel * h_rel)
    aspect_sym = max(cw, ch) / max(1.0, min(cw, ch))
    log_px_diag = np.log1p(np.sqrt(cw ** 2 + ch ** 2)) / 10.0
    return np.array([w_rel, h_rel, rel_diag, rel_area, aspect_sym, log_px_diag], dtype=np.float32)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Load Layer 1: YOLOv7
    detector = load_detector()

    # Load Layer 2: Adapted Scale-Aware DINOv2 5-Drug Recognition
    l2_ckpt = torch.load(ROOT / 'model/runs/recognition/captured_5drugs_dinov2_v1/best.pt', map_location='cpu', weights_only=False)
    classes = l2_ckpt['classes']
    geo_mean, geo_std = l2_ckpt['geo_mean'], l2_ckpt['geo_std']
    l2_model = ScaleAwareDINOv2(num_classes=len(classes), unfreeze_blocks=2)
    l2_model.classifier = CosineClassifier(512 + 64, len(classes))
    l2_model.load_state_dict(l2_ckpt['model'])
    l2_model.to(device).eval()

    # Load Layer 3: Adapted EfficientNetV2-S Defect Inspector
    l3_ckpt = torch.load(ROOT / 'model/runs/defect/efficientnetv2s_captured_v2/best.pt', map_location='cpu', weights_only=False)
    l3_model = models.efficientnet_v2_s(weights=None)
    l3_model.classifier[1] = nn.Linear(l3_model.classifier[1].in_features, 2)
    l3_model.load_state_dict(l3_ckpt['model'])
    l3_model.to(device).eval()

    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    l2_tfm = transforms.Compose([
        transforms.Lambda(pad_to_square),
        transforms.Resize((336, 336), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        norm,
    ])
    l3_tfm = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm,
    ])

    frames_dir = ROOT / 'data/captured/test/extracted_frames'
    results = []
    rec_correct = 0
    def_correct = 0
    total_detected = 0

    print(f'Evaluating 30 independent clean keyframes from Test Video (.MOV):')
    print(f'{"Frame":10s} | {"GT Drug":16s} | {"GT Cond":9s} | {"Pred Drug":16s} (Conf) | {"Boxes":5s} | {"p_def":6s} | {"Pred Cond":9s} | Status')
    print('-' * 110)

    vis_tiles = []

    for fname, (gt_drug, gt_cond) in CLEAN_TEST_GT.items():
        fpath = frames_dir / fname
        res = detect(detector, fpath)
        dets = res['detections']
        n_boxes = len(dets)

        with Image.open(fpath) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
        iw, ih = im.size

        if n_boxes == 0:
            print(f'{fname:10s} | {gt_drug:16s} | {gt_cond:9s} | NO PILL DETECTED')
            continue

        total_detected += 1
        x0 = min(d['bbox'][0] for d in dets)
        y0 = min(d['bbox'][1] for d in dets)
        x1 = max(d['bbox'][0] + d['bbox'][2] for d in dets)
        y1 = max(d['bbox'][1] + d['bbox'][3] for d in dets)
        m = 0.08 * max(x1 - x0, y1 - y0)
        cl, ct = max(0, int(x0 - m)), max(0, int(y0 - m))
        cr, cb = min(iw, int(x1 + m)), min(ih, int(y1 + m))
        crop = im.crop((cl, ct, cr, cb))

        # Layer 2 Inference
        img_t = l2_tfm(crop).unsqueeze(0).to(device)
        geo = (compute_geo(cl, ct, cr, cb, iw, ih) - geo_mean) / geo_std
        geo_t = torch.from_numpy(geo).unsqueeze(0).to(device)
        with torch.inference_mode():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                l2_probs = F.softmax(l2_model(img_t, geo_t), dim=-1)[0]
            pred_idx = int(l2_probs.argmax())
            pred_drug = classes[pred_idx]
            drug_conf = float(l2_probs[pred_idx])

            # Layer 3 Inference
            l3_x = l3_tfm(crop).unsqueeze(0).to(device)
            p_def = float(F.softmax(l3_model(l3_x), dim=-1)[0, 1])

        is_broken = (n_boxes > 1)
        is_def = is_broken or (p_def >= 0.40)
        pred_cond = 'defective' if is_def else 'normal'

        r_ok = (pred_drug == gt_drug)
        d_ok = (pred_cond == gt_cond)
        if r_ok:
            rec_correct += 1
        if d_ok:
            def_correct += 1

        status_str = 'ALL OK' if (r_ok and d_ok) else ('REC_ERR' if not r_ok else 'DEF_ERR')
        print(f'{fname:10s} | {gt_drug:16s} | {gt_cond:9s} | {pred_drug:16s} ({drug_conf*100:5.1f}%) | {n_boxes:5d} | {p_def:6.3f} | {pred_cond:9s} | {status_str}')

        # Draw tile for visual inspection
        vis = im.copy()
        draw = ImageDraw.Draw(vis)
        box_color = (220, 30, 30) if pred_cond == 'defective' else (20, 180, 50)
        for d in dets:
            bx, by, bw, bh = d['bbox']
            draw.rectangle([bx, by, bx + bw, by + bh], outline=box_color, width=14)
        vis.thumbnail((320, 320))
        d_vis = ImageDraw.Draw(vis)
        d_vis.rectangle([0, 0, 320, 56], fill=(15, 15, 15))
        d_vis.text((6, 4), f'{fname[:-4]} | GT: {gt_drug} ({gt_cond})', fill=(200, 200, 200))
        tag_col = (100, 255, 120) if (r_ok and d_ok) else (255, 100, 100)
        d_vis.text((6, 22), f'AI: {pred_drug} ({drug_conf*100:.0f}%)', fill=tag_col)
        d_vis.text((6, 38), f'Cond: {pred_cond.upper()} (box={n_boxes}, p_def={p_def:.2f})', fill=(255, 220, 100) if pred_cond == 'defective' else (150, 240, 255))
        vis_tiles.append(vis)

    print('-' * 110)
    print(f'Summary on {total_detected} Clean Independent Test Video Frames:')
    print(f'  Layer 1 Detection Rate: {total_detected}/{len(CLEAN_TEST_GT)} ({total_detected/len(CLEAN_TEST_GT)*100:.1f}%)')
    print(f'  Layer 2 Drug Recognition Acc: {rec_correct}/{total_detected} ({rec_correct/total_detected*100:.2f}%)')
    print(f'  Layer 3 Defect Inspection Acc: {def_correct}/{total_detected} ({def_correct/total_detected*100:.2f}%)')

    # Build grid
    cols = 5
    rows = (len(vis_tiles) + cols - 1) // cols
    grid = Image.new('RGB', (cols * 320, rows * 320), (30, 30, 30))
    for i, t in enumerate(vis_tiles):
        grid.paste(t, ((i % cols) * 320, (i // cols) * 320))

    out_grid = ROOT / 'model/reports/figures-step-results/video_test_ai_predictions.png'
    out_grid.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_grid)
    # Copy to artifacts
    art_out = Path('/home/nhantq/.gemini/antigravity/brain/99195e86-0738-42e5-a04c-97d7c0991db3/video_test_ai_predictions.png')
    grid.save(art_out)
    print(f'Saved visual prediction grid to {out_grid} and {art_out}')


if __name__ == '__main__':
    main()
