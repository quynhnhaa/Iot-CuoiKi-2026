"""PatchCore threshold stability on pillQC: top-K score, EVT and synthetic-defect thresholds (CPU).

Same few-shot setup as evaluate_patchcore_defect_cpu.py (50 normals as bank, 25 for
calibration, 74 normals + 43 real chips for test), repeated over 6 random splits.
Variants fixed in advance. Score: image max patch distance, or mean of the 10 largest.
Threshold rules (never use real chips):
  max_cal   : maximum score of the 25 calibration normals
  evt       : generalized-Pareto tail fit on 75 normal scores (50 leave-one-out bank images
              + 25 calibration), set for 1% estimated normal exceedance
  synthetic : maximize F2 on the 25 calibration normals vs. synthetic bites made from them
Synthetic defect: a background-coloured disc removed from the pill border (not real chips).
"""
import hashlib
import json

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from scipy.stats import genpareto

import evaluate_patchcore_defect_cpu as pc

ROOT = pc.ROOT


def synthetic_bite(path, seed):
    rng = np.random.default_rng(seed)
    with Image.open(path) as raw:
        im = np.asarray(ImageOps.exif_transpose(raw).convert('RGB')).copy()
    border = np.concatenate([im[:15].reshape(-1, 3), im[-15:].reshape(-1, 3),
                             im[:, :15].reshape(-1, 3), im[:, -15:].reshape(-1, 3)])
    bg = np.median(border, 0)
    mask = (np.linalg.norm(im.astype(float) - bg, axis=2) > 45).astype(np.uint8)
    n, lab, stats, cen = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pill = lab == k
    cy, cx = cen[k][1], cen[k][0]
    radius = np.sqrt(pill.sum() / np.pi)
    angle = rng.uniform(0, 2 * np.pi)
    ys, xs = np.nonzero(pill)
    proj = (xs - cx) * np.cos(angle) + (ys - cy) * np.sin(angle)
    far = np.argmax(proj)
    center = (int(xs[far]), int(ys[far]))
    cv2.circle(im, center, int(rng.uniform(.2, .4) * radius), tuple(int(v) for v in bg), -1)
    return Image.fromarray(im)


def image_scores(bank_patches, queries, exclude=None):
    """Per image: (max, top10-mean) of nearest-bank patch distances."""
    out = []
    for i, q in enumerate(queries):
        b = bank_patches
        if exclude is not None:
            keep = torch.ones(len(b), dtype=torch.bool)
            keep[exclude[i] * 784:(exclude[i] + 1) * 784] = False
            b = b[keep]
        d = torch.cdist(q, b).min(1).values
        out.append((float(d.max()), float(d.topk(10).values.mean())))
    return np.array(out)


def evt(scores, tail=.30, far=.01):
    u = np.quantile(scores, 1 - tail)
    ex = scores[scores > u] - u
    shape, _, scale = genpareto.fit(ex, floc=0)
    return float(u + genpareto.ppf(1 - far / tail, shape, loc=0, scale=scale))


def best_f2(neg, pos):
    best = None
    for t in np.unique(np.r_[neg, pos]):
        tp = (pos >= t).sum(); fn = len(pos) - tp; fp = (neg >= t).sum()
        f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0
        if best is None or (f2, -t) > best[0]:
            best = ((f2, -t), float(t))
    return best[1]


def main():
    torch.set_num_threads(12)
    net = pc.backbone()
    proj = torch.randn(1536, 384, generator=pc.GEN) / 384 ** .5
    rows = pc.pq.audit()
    real = pc.patches(net, [pc.load(ROOT / r['image_path']) for r in rows], proj)
    y = np.array([int(r['true_label'] == 'defective') for r in rows])
    normals = [i for i in range(len(rows)) if y[i] == 0]
    chips = [i for i in range(len(rows)) if y[i] == 1]
    syn_idx, syn_img = {}, []
    for i in normals:
        for rep in range(2):
            seed = int(hashlib.sha256(f'{rows[i]["sha256"]}{rep}'.encode()).hexdigest()[:8], 16)
            img = synthetic_bite(ROOT / rows[i]['image_path'], seed)
            if img is not None:
                syn_idx.setdefault(i, []).append(len(syn_img)); syn_img.append(pc.TF(img))
    syn = pc.patches(net, syn_img, proj)
    print('synthetic defects made:', len(syn_img), 'for', len(syn_idx), 'of', len(normals), 'normals', flush=True)
    results = {f'{s}/{r}': [] for s in ('max', 'top10') for r in ('max_cal', 'evt', 'synthetic')}
    for salt in range(6):
        order = sorted(normals, key=lambda i: hashlib.sha256((str(salt) + rows[i]['sha256']).encode()).hexdigest())
        fit, cal, test = order[:50], order[50:75], order[75:]
        bank = real[fit].flatten(0, 1)
        cal_s = image_scores(bank, real[cal])
        loo_s = image_scores(bank, real[fit], exclude=list(range(50)))
        test_i = test + chips
        test_s = image_scores(bank, real[test_i])
        test_y = np.array([0] * len(test) + [1] * len(chips))
        syn_ids = [j for i in cal for j in syn_idx.get(i, [])]
        syn_s = image_scores(bank, syn[syn_ids])
        for col, name in ((0, 'max'), (1, 'top10')):
            thr = {'max_cal': float(cal_s[:, col].max()),
                   'evt': evt(np.r_[loo_s[:, col], cal_s[:, col]]),
                   'synthetic': best_f2(cal_s[:, col], syn_s[:, col])}
            for rule, t in thr.items():
                r = pc.conf(test_s[:, col], test_y, t); r['threshold'] = round(t, 3)
                results[f'{name}/{rule}'].append(r)
    summary = {}
    for k, runs in results.items():
        rec = [int(r['recall'].split('/')[0]) for r in runs]
        fa = [int(r['false_alarm'].split('/')[0]) for r in runs]
        summary[k] = {'recall_of_43': {'mean': round(float(np.mean(rec)), 1), 'min': min(rec), 'max': max(rec)},
                      'false_alarm_of_74': {'mean': round(float(np.mean(fa)), 1), 'min': min(fa), 'max': max(fa)},
                      'auroc_mean': round(float(np.mean([r['auroc'] for r in runs])), 4)}
        print(k, json.dumps(summary[k]), flush=True)
    out = ROOT / 'model/runs/defect/patchcore_threshold_cpu_20261028'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'results.json').write_text(json.dumps({'summary': summary, 'per_split': results}, indent=2) + '\n')


if __name__ == '__main__':
    main()
