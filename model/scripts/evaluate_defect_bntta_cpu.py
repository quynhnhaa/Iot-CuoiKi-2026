"""BatchNorm test-time adaptation of the locked defect checkpoint (CPU, diagnostic only).

Weights are never modified; only BatchNorm running statistics are re-estimated in a
copy of the model. Threshold stays at the locked 0.40 (never tuned on pillQC).
Variants are fixed in advance:
  none            original statistics
  pilot_replace   statistics from the 19 phone-photo ROIs only
  pilot_mix       0.5 * original + 0.5 * pilot statistics
  pillqc_replace  statistics from unlabeled pillQC images (transductive diagnostic)
"""
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

import evaluate_captured_pilot_gpu as pilot
import evaluate_pillqc_domain_shift as pq
from finetune_pharmavision_cpu import model_for_training

ROOT = pq.ROOT
TF = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                         transforms.Normalize([.485, .456, .406], [.229, .224, .225])])


def auroc(score, label):
    order = np.argsort(score)
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    pos = label == 1
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def bn_modules(model):
    return [m for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]


def adapt(base, images, mix):
    """mix = weight of the newly estimated statistics (1 = replace, 0 = keep original)."""
    model = copy.deepcopy(base).eval()
    saved = [(m.running_mean.clone(), m.running_var.clone()) for m in bn_modules(model)]
    for m in bn_modules(model):
        m.reset_running_stats(); m.momentum = None; m.train()
    with torch.no_grad():
        for start in range(0, len(images), 8):
            model(torch.stack(images[start:start + 8]))
    for m, (mean, var) in zip(bn_modules(model), saved):
        m.running_mean.mul_(mix).add_((1 - mix) * mean)
        m.running_var.mul_(mix).add_((1 - mix) * var)
        m.eval()
    return model


def probs(model, images):
    out = []
    with torch.inference_mode():
        for start in range(0, len(images), 16):
            out.append(model(torch.stack(images[start:start + 16])).softmax(1)[:, 1])
    return torch.cat(out).numpy()


def load(path):
    with Image.open(path) as raw:
        return TF(ImageOps.exif_transpose(raw).convert('RGB'))


def metrics(p, y, thr=.40):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
    return {'recall': f'{tp}/{tp + fn}', 'false_alarm': f'{fp}/{fp + tn}',
            'f2': round(5 * tp / (5 * tp + 4 * fn + fp), 4) if tp else 0.0,
            'auroc': round(auroc(p, y), 4)}


def main():
    torch.set_num_threads(12)
    ckpt = torch.load(pq.CHECKPOINT, map_location='cpu', weights_only=False)
    base = model_for_training(); base.load_state_dict(ckpt['model']); base.eval()
    rows = pq.audit()
    qc_img = [load(ROOT / r['image_path']) for r in rows]
    qc_y = np.array([int(r['true_label'] == 'defective') for r in rows])
    with (ROOT / 'data/processed/pharmavision/manifest.csv').open(newline='') as f:
        pv = [r for r in csv.DictReader(f) if r['split'] == 'validation']
    pv_img = [load(ROOT / r['image_path']) for r in pv]
    pv_y = np.array([int(r['label'] == 'defective') for r in pv])
    recs = json.loads((ROOT / 'data/captured/pilot-detector-results.json').read_text())['records']
    pil_img = [TF(pilot.roi(r)[0]) for r in recs]
    variants = {'none': base,
                'pilot_replace': adapt(base, pil_img, 1.),
                'pilot_mix': adapt(base, pil_img, .5),
                'pillqc_replace': adapt(base, qc_img, 1.)}
    result = {}
    for name, model in variants.items():
        result[name] = {'pillQC (43 chip / 149 normal)': metrics(probs(model, qc_img), qc_y),
                        'PharmaVision validation (30/30)': metrics(probs(model, pv_img), pv_y)}
        print(name, json.dumps(result[name]), flush=True)
    out = ROOT / 'model/runs/defect/bntta_cpu_20261028'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
