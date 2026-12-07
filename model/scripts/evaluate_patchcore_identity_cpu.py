"""PatchCore as a per-target identity gate (T3), CPU.

Per target ID: bank = patch features of 100 train ROIs of that ID (ResNet-50 layer2+layer3,
letterboxed ROI, random projection to 128-d, 20k-patch random bank). Score of a query for a
target = -(image max, or mean of top-10, nearest-bank patch distance). No negatives are used.
Thresholds: lowest target score above every calibration negative (as in earlier runs).
Same unseen-ID evaluation as the other 28/10 experiments (727 known, 1.414 unknown); no test.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms import functional as TF

import evaluate_patchcore_defect_cpu as pc
import train_reference_pair_verifier as ref
from evaluate_recognition_unseen_ids import unknown_id_split

ROOT = ref.ROOT
C = ref.CLASSES
NORM = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
BANK_ROIS, BANK_PATCHES, DIM = 100, 20000, 128


def lookup(split, kind):
    folder = 'yolov7_rois' if kind == 'known' else 'yolov7_unknown'
    with (ROOT / 'data/processed/vaipe/recognition' / folder / f'{split}.csv').open(newline='') as f:
        return list(csv.DictReader(f))


def load(row):
    with Image.open(ROOT / row.get('crop_path', row['image_path'])) as raw:
        im = ImageOps.exif_transpose(raw).convert('RGB')
        if 'crop_path' not in row:
            im = im.crop(tuple(int(row[f'crop_{k}']) for k in ('left', 'top', 'right', 'bottom')))
    im = ImageOps.contain(im, (224, 224), Image.Resampling.BICUBIC)
    canvas = Image.new('RGB', (224, 224), (124, 116, 104))
    canvas.paste(im, ((224 - im.width) // 2, (224 - im.height) // 2))
    return NORM(TF.to_tensor(canvas))


def extract(net, projection, rows, cache):
    if cache.exists():
        return torch.from_numpy(np.load(cache)['p'])
    out = []
    for start in range(0, len(rows), 32):
        out.append(pc.patches(net, [load(r) for r in rows[start:start + 32]], projection).half())
        if start % 640 == 0:
            print(cache.stem, start, '/', len(rows), flush=True)
    p = torch.cat(out)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, p=p.numpy())
    return p


@torch.inference_mode()
def image_scores(bank, patches):
    mx, top = [], []
    for start in range(0, len(patches), 2):
        q = patches[start:start + 2].float()
        d = torch.cdist(q.flatten(0, 1), bank).min(1).values.view(len(q), -1)
        mx.append(d.max(1).values); top.append(d.topk(10, dim=1).values.mean(1))
    return torch.cat(mx).numpy(), torch.cat(top).numpy()


def main():
    torch.set_num_threads(12)
    net = pc.backbone()
    projection = torch.randn(1536, DIM, generator=pc.GEN) / DIM ** .5
    cache = ROOT / 'model/runs/recognition/patchcore_identity_cpu_20261028/features'
    known = ref.read_features('validation-known'); unknown = ref.read_features('validation-unknown')
    kmap = {(r['image_id'], int(r['annotation_index'])): r for r in lookup('validation', 'known')}
    umap = {(r['image_id'], int(r['annotation_index'])): r for r in lookup('validation', 'unknown')}
    krows = [kmap[(str(i), int(a))] for i, a in zip(known['image_ids'], known['annotation_indices'])]
    urows = [umap[(str(i), int(a))] for i, a in zip(unknown['image_ids'], unknown['annotation_indices'])]
    train_rows = lookup('train', 'known')
    banks = {}
    for c in C:
        rows = sorted([r for r in train_rows if int(r['class_id']) == c],
                      key=lambda r: hashlib.sha256((r['image_id'] + r['annotation_index']).encode()).hexdigest())
        rows = rows[:BANK_ROIS]
        p = extract(net, projection, rows, cache / f'bank_{c}.npz').float().flatten(0, 1)
        banks[c] = p[torch.randperm(len(p), generator=pc.GEN)[:BANK_PATCHES]]
    kp = extract(net, projection, krows, cache / 'known.npz')
    up = extract(net, projection, urows, cache / 'unknown.npz')
    ks = {'max': np.zeros((len(krows), 7)), 'top10': np.zeros((len(krows), 7))}
    us = {'max': np.zeros((len(urows), 7)), 'top10': np.zeros((len(urows), 7))}
    for j, c in enumerate(C):
        km_, kt_ = image_scores(banks[c], kp); um_, ut_ = image_scores(banks[c], up)
        ks['max'][:, j], ks['top10'][:, j], us['max'][:, j], us['top10'][:, j] = -km_, -kt_, -um_, -ut_
        print('scored target', c, flush=True)
    km = np.array([int(hashlib.sha256(g.encode()).hexdigest(), 16) % 2 == 0 for g in known['groups']])
    um, ids, _ = unknown_id_split(unknown['class_ids'])
    results = {}
    for name in ks:
        k, u = ks[name], us[name]
        th = [ref.threshold_zero_false(k[km & (known['class_ids'] == c), j],
              np.r_[k[km & (known['class_ids'] != c), j], u[um, j]]) for j, c in enumerate(C)]
        results[name] = {'thresholds': th, 'calibration': ref.summarize(k, u, known, km, um, th),
                         'evaluation': ref.summarize(k, u, known, ~km, ~um, th)}
        e = results[name]['evaluation']
        print(name, f"known {e['known_target_accepted']}/{e['known_target_total']} other-known "
              f"{e['other_known_accepted_target_cases']} unknown {e['unknown_accepted_target_cases']}")
        print('  per target:', {c: f"{v['known_target_accepted']}/{v['known_target_total']} lạ {v['unknown_accepted']}"
                                for c, v in e['per_target'].items()}, flush=True)
    out = ROOT / 'model/runs/recognition/patchcore_identity_cpu_20261028'
    (out / 'results.json').write_text(json.dumps(results, indent=2, default=lambda o: None) + '\n')
    np.savez(out / 'scores.npz', **{f'known_{n}': ks[n] for n in ks}, **{f'unknown_{n}': us[n] for n in us})


if __name__ == '__main__':
    main()
