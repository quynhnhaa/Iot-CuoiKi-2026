"""Minimal PatchCore (ResNet-50 layer2+layer3, random bank subsample) for chipped pills, CPU.

anomalib is not installed, so this is a compact re-implementation, not the library.
Two setups, fixed in advance:
  zero_shot_pharmavision : bank = PharmaVision train normals (many products); the threshold
      comes from PharmaVision validation only (max F2); pillQC is never used for fitting.
  few_shot_pillqc        : bank = 50 pillQC normals, threshold = max score of 25 other normals
      (no defective images used anywhere); evaluated on the remaining 74 normals and all 43 chips.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image, ImageOps
from torchvision import transforms

import evaluate_pillqc_domain_shift as pq

ROOT = pq.ROOT
TF = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
GEN = torch.Generator().manual_seed(20261028)


def backbone():
    net = torchvision.models.resnet50()
    net.load_state_dict(torch.load(Path.home() / '.cache/torch/hub/checkpoints/resnet50-0676ba61.pth',
                                   map_location='cpu', weights_only=True))
    return net.eval()


@torch.inference_mode()
def patches(net, images, projection):
    out = []
    for start in range(0, len(images), 16):
        x = torch.stack(images[start:start + 16])
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        l2 = net.layer2(net.layer1(x)); l3 = net.layer3(l2)
        l2 = F.avg_pool2d(l2, 3, 1, 1); l3 = F.avg_pool2d(l3, 3, 1, 1)
        l3 = F.interpolate(l3, size=l2.shape[-2:], mode='bilinear', align_corners=False)
        f = torch.cat([l2, l3], 1).flatten(2).transpose(1, 2)  # B, 784, 1536
        out.append(f @ projection)
    return torch.cat(out)


@torch.inference_mode()
def score(bank, queries):
    s = []
    for q in queries:  # 784 x d
        d = torch.cdist(q, bank).min(1).values
        s.append(float(d.max()))
    return np.array(s)


def auroc(s, y):
    order = np.argsort(s); r = np.empty(len(s)); r[order] = np.arange(1, len(s) + 1)
    p = y == 1
    return float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum()))


def conf(s, y, thr):
    pred = s >= thr
    tp = int((pred & (y == 1)).sum()); fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum()); tn = int((~pred & (y == 0)).sum())
    return {'recall': f'{tp}/{tp + fn}', 'false_alarm': f'{fp}/{fp + tn}',
            'f2': round(5 * tp / (5 * tp + 4 * fn + fp), 4) if tp else 0.0, 'auroc': round(auroc(s, y), 4)}


def load(path):
    with Image.open(path) as raw:
        return TF(ImageOps.exif_transpose(raw).convert('RGB'))


def main():
    torch.set_num_threads(12)
    net = backbone()
    projection = torch.randn(1536, 384, generator=GEN) / 384 ** .5
    with (ROOT / 'data/processed/pharmavision/manifest.csv').open(newline='') as f:
        pv = list(csv.DictReader(f))
    rows = pq.audit()
    qc = [load(ROOT / r['image_path']) for r in rows]
    qc_y = np.array([int(r['true_label'] == 'defective') for r in rows])
    result = {}

    # --- zero-shot: PharmaVision normal train bank
    train_normal = [load(ROOT / r['image_path']) for r in pv if r['split'] == 'train' and r['label'] == 'normal']
    bank = patches(net, train_normal, projection).flatten(0, 1)
    bank = bank[torch.randperm(len(bank), generator=GEN)[:40000]]
    val = [r for r in pv if r['split'] == 'validation']
    val_y = np.array([int(r['label'] == 'defective') for r in val])
    val_s = score(bank, patches(net, [load(ROOT / r['image_path']) for r in val], projection))
    qc_s = score(bank, patches(net, qc, projection))
    best = max(np.unique(val_s), key=lambda t: (conf(val_s, val_y, t)['f2'], -t))
    result['zero_shot_pharmavision'] = {'threshold_from_pharmavision_validation': float(best),
        'pharmavision_validation': conf(val_s, val_y, best), 'pillQC': conf(qc_s, qc_y, best),
        'train_normals_in_bank': len(train_normal)}
    print('zero_shot_pharmavision', json.dumps(result['zero_shot_pharmavision']), flush=True)

    # --- few-shot: 50 pillQC normals as bank, 25 for threshold, 74 + 43 chips for test
    normal_idx = sorted([i for i, r in enumerate(rows) if r['true_label'] == 'normal'],
                        key=lambda i: hashlib.sha256(rows[i]['sha256'].encode()).hexdigest())
    fit, cal, test_n = normal_idx[:50], normal_idx[50:75], normal_idx[75:]
    chips = [i for i, r in enumerate(rows) if r['true_label'] == 'defective']
    bank = patches(net, [qc[i] for i in fit], projection).flatten(0, 1)
    bank = bank[torch.randperm(len(bank), generator=GEN)[:40000]]
    cal_s = score(bank, patches(net, [qc[i] for i in cal], projection))
    test_idx = test_n + chips
    test_s = score(bank, patches(net, [qc[i] for i in test_idx], projection))
    test_y = np.array([0] * len(test_n) + [1] * len(chips))
    thr = float(cal_s.max())
    result['few_shot_pillqc'] = {'threshold_max_of_25_calibration_normals': thr,
        'test (74 normal / 43 chip)': conf(test_s, test_y, thr),
        'score_ranges': {'normal_test': [float(test_s[test_y == 0].min()), float(test_s[test_y == 0].max())],
                         'chip': [float(test_s[test_y == 1].min()), float(test_s[test_y == 1].max())]}}
    print('few_shot_pillqc', json.dumps(result['few_shot_pillqc']), flush=True)
    out = ROOT / 'model/runs/defect/patchcore_cpu_20261028'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'results.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
