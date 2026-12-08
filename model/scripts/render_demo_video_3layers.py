"""Render Real-Time 3-Layer AI Inference Demo Video from Test Video (.MOV).

Runs Layer 1 (YOLOv7 on GPU) -> Layer 2 (Scale-Aware DINOv2 5-Drug) -> Layer 3 (EfficientNetV2-S)
at 15 FPS on the 67.2s independent test video, measures real-time latency/FPS, and writes an
annotated MP4 demo video ready for project defense presentation.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
sys.path.insert(0, str(ROOT / 'model/vendor/yolov7'))

from infer_yolov7_cpu_safe import load_detector  # noqa: E402
from utils.datasets import letterbox  # noqa: E402
from utils.general import non_max_suppression, scale_coords  # noqa: E402
from train_recognition_dinov2_scale_v3 import ScaleAwareDINOv2, CosineClassifier, pad_to_square  # noqa: E402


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
    print(f'Rendering Demo Video on {device}...')

    # Load Layer 1 YOLOv7 on GPU
    detector = load_detector().to(device).eval()

    # Load Layer 2
    l2_ckpt = torch.load(ROOT / 'model/runs/recognition/captured_5drugs_dinov2_v1/best.pt', map_location='cpu', weights_only=False)
    classes = l2_ckpt['classes']
    geo_mean, geo_std = l2_ckpt['geo_mean'], l2_ckpt['geo_std']
    l2_model = ScaleAwareDINOv2(num_classes=len(classes), unfreeze_blocks=2)
    l2_model.classifier = CosineClassifier(512 + 64, len(classes))
    l2_model.load_state_dict(l2_ckpt['model'])
    l2_model.to(device).eval()

    # Load Layer 3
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

    vid_in = ROOT / 'data/captured/test/voriginal 2026-11-11 04495401A5CFB9F399.MOV'
    vid_out = ROOT / 'data/captured/test/ai_demo_result.mp4'

    cap = cv2.VideoCapture(str(vid_in))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    step = max(1, round(src_fps / 15.0))  # Sample to 15 FPS
    out_fps = src_fps / step

    out_size = (960, 960)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(vid_out), fourcc, out_fps, out_size)

    frame_idx = 0
    processed = 0
    latencies = []

    with torch.inference_mode():
        while True:
            ret, bgr = cap.read()
            if not ret:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            frame_idx += 1

            t_start = time.perf_counter()
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            ih, iw = rgb.shape[:2]

            # Layer 1: YOLOv7 GPU
            resized = letterbox(rgb, 640, stride=32)[0]
            tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2, 0, 1))).float().unsqueeze(0).to(device) / 255.0
            pred = detector(tensor)[0]
            boxes = non_max_suppression(pred, 0.45, 0.45)[0]

            scale_f = out_size[0] / iw
            vis_bgr = cv2.resize(bgr, out_size)

            if len(boxes):
                boxes[:, :4] = scale_coords(tensor.shape[2:], boxes[:, :4], rgb.shape).round()
                dets = boxes.tolist()
                n_boxes = len(dets)

                x0 = min(d[0] for d in dets)
                y0 = min(d[1] for d in dets)
                x1 = max(d[2] for d in dets)
                y1 = max(d[3] for d in dets)
                m = 0.08 * max(x1 - x0, y1 - y0)
                cl, ct = max(0, int(x0 - m)), max(0, int(y0 - m))
                cr, cb = min(iw, int(x1 + m)), min(ih, int(y1 + m))

                crop_pil = Image.fromarray(rgb[ct:cb, cl:cr])

                # Layer 2
                img_t = l2_tfm(crop_pil).unsqueeze(0).to(device)
                geo = (compute_geo(cl, ct, cr, cb, iw, ih) - geo_mean) / geo_std
                geo_t = torch.from_numpy(geo).unsqueeze(0).to(device)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    l2_probs = F.softmax(l2_model(img_t, geo_t), dim=-1)[0]
                p_idx = int(l2_probs.argmax())
                drug_name = classes[p_idx]
                conf = float(l2_probs[p_idx])

                # Layer 3
                l3_x = l3_tfm(crop_pil).unsqueeze(0).to(device)
                p_def = float(F.softmax(l3_model(l3_x), dim=-1)[0, 1])

                is_def = (n_boxes > 1) or (p_def >= 0.40)
                color = (40, 40, 235) if is_def else (40, 200, 40)
                status = 'DEFECTIVE' if is_def else 'NORMAL'

                for d in dets:
                    bx1, by1, bx2, by2 = [int(v * scale_f) for v in d[:4]]
                    cv2.rectangle(vis_bgr, (bx1, by1), (bx2, by2), color, 4)

                # Banner
                cv2.rectangle(vis_bgr, (0, 0), (960, 88), (20, 20, 20), -1)
                cv2.putText(vis_bgr, f'DRUG: {drug_name} ({conf*100:.1f}%)', (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                cond_txt = f'STATUS: {status} | Boxes: {n_boxes} | Defect Prob: {p_def*100:.1f}%'
                cv2.putText(vis_bgr, cond_txt, (20, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (80, 100, 255) if is_def else (100, 255, 120), 2)
            else:
                cv2.rectangle(vis_bgr, (0, 0), (960, 60), (20, 20, 20), -1)
                cv2.putText(vis_bgr, 'WAITING FOR PILL...', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (180, 180, 180), 2)

            latencies.append((time.perf_counter() - t_start) * 1000)
            writer.write(vis_bgr)
            processed += 1

    cap.release()
    writer.release()
    avg_ms = np.mean(latencies[5:]) if len(latencies) > 5 else np.mean(latencies)
    print(f'Rendered {processed} frames to {vid_out}!')
    print(f'Average 3-Layer GPU Pipeline Latency: {avg_ms:.1f} ms/frame (~{1000/avg_ms:.1f} FPS)')


if __name__ == '__main__':
    main()
