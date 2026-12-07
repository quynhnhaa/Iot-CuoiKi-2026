"""Benchmark recognizer models + TTA + Cascade on VAIPE11 validation (2,524 ROIs),
Captured 30 test frames, and 139 crops from 14 multipill images.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageOps
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_mobilenet_vaipe_distillation as b
import train_lightweight_encoders_geo as tle

ROOT = b.ROOT


def pad_square(im):
    return b.architecture.pad_to_square(im)


def eval_vaipe_tta(model, rows, classes, mean, std, size, device, tta=1):
    model.eval()
    mapping = {int(c): i for i, c in enumerate(classes)}
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    to_t = transforms.ToTensor()

    def prep(im):
        im = pad_square(im).resize((size, size), Image.Resampling.BICUBIC)
        return norm(to_t(im))

    all_probs = []
    labels = []
    with torch.no_grad():
        for i in range(0, len(rows), 32):
            batch_rows = rows[i:i + 32]
            geos = torch.stack([
                torch.from_numpy(((b.architecture.extract_geo_features(r) - mean) / std).astype(np.float32))
                for r in batch_rows
            ]).to(device)
            labels.extend(mapping[int(r['class_id'])] for r in batch_rows)
            imgs_per_view = [[] for _ in range(tta)]
            for r in batch_rows:
                with Image.open(ROOT / r['crop_path']) as raw:
                    im = raw.convert('RGB')
                views = [im]
                if tta >= 2:
                    views.append(ImageOps.mirror(im))
                if tta >= 4:
                    views.append(ImageOps.flip(im))
                    views.append(im.rotate(180))
                for vi in range(tta):
                    imgs_per_view[vi].append(prep(views[vi]))
            view_probs = []
            for vi in range(tta):
                x = torch.stack(imgs_per_view[vi]).to(device)
                with b.autocast(device):
                    logits = model(x, geos).float()
                view_probs.append(torch.softmax(logits, dim=1))
            avg_p = torch.stack(view_probs, dim=0).mean(dim=0).cpu().numpy()
            all_probs.append(avg_p)
    probs = np.concatenate(all_probs, axis=0)
    y = np.array(labels, dtype=np.int64)
    m = b.classification_metrics(y, probs.argmax(1), classes)
    return probs, y, m


def eval_cascade(probs_fast, probs_slow, y, classes):
    out = {}
    for gate_p in (0.75, 0.85, 0.90, 0.95):
        p_max = probs_fast.max(axis=1)
        need_slow = p_max < gate_p
        # Try both replace and mean blend when slow model is invoked
        for mode in ('replace', 'mean'):
            comb = probs_fast.copy()
            if mode == 'replace':
                comb[need_slow] = probs_slow[need_slow]
            else:
                comb[need_slow] = 0.5 * (probs_fast[need_slow] + probs_slow[need_slow])
            m = b.classification_metrics(y, comb.argmax(1), classes)
            out[f'p<{gate_p:.2f}_{mode}'] = dict(
                trigger_rate=round(float(need_slow.mean()), 4),
                accuracy=round(m['accuracy'], 4),
                macro_f1=round(m['macro_f1'], 4),
            )
    return out


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    saved = torch.load(b.TEACHER, map_location='cpu', weights_only=False)
    classes = saved['classes']
    mean = np.asarray(saved['geo_mean'], np.float32)
    std = np.maximum(np.asarray(saved['geo_std'], np.float32), 1e-5)
    del saved
    splits, _ = b.read_splits(classes)
    val_rows = splits['validation']

    # Load pre-saved validation logits from DINOv2-S (336) and MobileCLIP2-S0 (256)
    ds_npz = np.load(ROOT / 'model/runs/recognition/dinosmall_mobileclip2_vaipe11_20261125/dinov2_small/validation_predictions.npz')
    ds_logits = ds_npz['logits']
    ds_y = ds_npz['labels']
    z = ds_logits - ds_logits.max(axis=1, keepdims=True)
    probs_dinov2_s336 = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)

    mc_npz = np.load(ROOT / 'model/runs/recognition/dinosmall_mobileclip2_vaipe11_20261125/mobileclip2_s0/validation_predictions.npz')
    mc_logits = mc_npz['logits']
    zm = mc_logits - mc_logits.max(axis=1, keepdims=True)
    probs_mc = np.exp(zm) / np.exp(zm).sum(axis=1, keepdims=True)

    summary = {'single_and_tta': {}, 'cascades': {}}
    fast_probs = {}

    candidates = [
        ('convnext_femto_288', 'convnext_femto', ROOT / 'model/runs/recognition/convnext_femto_288_lr1e4_vaipe11_20261203/convnext_femto/best.pt', 288),
        ('convnext_femto_336', 'convnext_femto', ROOT / 'model/runs/recognition/rec_v2_convnext_femto_336_vaipe11_20261204/convnext_femto/best.pt', 336),
        ('convnext_nano_288', 'convnext_nano', ROOT / 'model/runs/recognition/rec_v2_convnext_nano_288_vaipe11_20261204/convnext_nano/best.pt', 288),
        ('dinov2_small_224', 'dinov2_small_224', ROOT / 'model/runs/recognition/rec_v2_dinov2_s224_vaipe11_20261204/dinov2_small_224/best.pt', 224),
    ]

    for tag, enc, ckpt_path, sz in candidates:
        if not ckpt_path.exists():
            print(f'SKIP missing {tag}: {ckpt_path}')
            continue
        state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        model = tle.LightweightEncoderGeo(enc, len(classes), pretrained=False, image_size=sz).to(device)
        model.load_state_dict(state['model'], strict=True)
        for tta_n in (1, 2, 4):
            probs, y, m = eval_vaipe_tta(model, val_rows, classes, mean, std, sz, device, tta=tta_n)
            assert np.array_equal(y, ds_y)
            key = f'{tag}_tta{tta_n}'
            summary['single_and_tta'][key] = dict(accuracy=round(m['accuracy'], 4), macro_f1=round(m['macro_f1'], 4))
            print(f'{key:30s} | acc={m["accuracy"]:.4%} | F1={m["macro_f1"]:.4%}', flush=True)
            if tta_n == 1:
                fast_probs[tag] = probs
        del model
        torch.cuda.empty_cache()

    fast_probs['mobileclip2_s0'] = probs_mc
    for tag, probs in fast_probs.items():
        summary['cascades'][f'{tag} -> dinov2_small_336'] = eval_cascade(probs, probs_dinov2_s336, ds_y, classes)

    out_path = ROOT / 'model/runs/recognition/recognizer_hybrid_benchmark_20261204.json'
    out_path.write_text(json.dumps(summary, indent=2) + '\n')
    print('SAVED', out_path)


if __name__ == '__main__':
    main()
