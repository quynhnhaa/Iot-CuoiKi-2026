"""DINOv2 reference matching on the central ROI region (GPU), fused with the baseline gate.

Follow-up to evaluate_reference_patches_cpu.py for ID 46: the audit showed round, pale,
often blurred pills where background/rim dominate the full-ROI descriptor. Here the
descriptor is also computed on the central crop. Same protocol: thresholds from
calibration only (zero false accepts), results on the unseen-ID side, no test access.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.transforms import functional as TF

import train_reference_pair_verifier as ref
from evaluate_recognition_unseen_ids import unknown_id_split
from evaluate_reference_patches_cpu import manifest_lookup
from evaluate_vaipe_target_gate_cpu import score_matrices

FRACTIONS = (1.0, .7, .5)


def load_roi(row):
    with Image.open(ref.ROOT / row.get('crop_path', row['image_path'])) as raw:
        im = ImageOps.exif_transpose(raw).convert('RGB')
        if 'crop_path' not in row:
            im = im.crop(tuple(int(row[f'crop_{k}']) for k in ('left', 'top', 'right', 'bottom')))
    return im


def center(im, fraction):
    w, h = im.size
    dx, dy = int(w * (1 - fraction) / 2), int(h * (1 - fraction) / 2)
    return im.crop((dx, dy, w - dx, h - dy))


def square(im):
    """Centered square window (shorter side) so pills are not stretched."""
    s = min(im.size)
    return TF.center_crop(im, [s, s])


@torch.inference_mode()
def extract(model, records, device, batch=128):
    out = {f: [] for f in FRACTIONS}
    norm = lambda im: TF.normalize(TF.to_tensor(TF.resize(square(im), [224, 224],
        interpolation=TF.InterpolationMode.BICUBIC, antialias=True)),
        [.485, .456, .406], [.229, .224, .225])
    for start in range(0, len(records), batch):
        rois = [load_roi(r) for r in records[start:start + batch]]
        for f in FRACTIONS:
            x = torch.stack([norm(center(im, f)) for im in rois]).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = model(x)
            out[f].append(F.normalize(z.float(), dim=-1).cpu())
    return {f: torch.cat(v).numpy() for f, v in out.items()}


def cls_scores(query, gallery, labels):
    scores = []
    for c in ref.CLASSES:
        idx = np.flatnonzero(labels == c)
        scores.append((query @ gallery[idx].T).max(1))
    return np.stack(scores, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    device = torch.device('cuda')
    source = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
    weights = ref.ROOT / 'model/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'
    model = torch.hub.load(str(source), 'dinov2_vits14', source='local', pretrained=False)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval().to(device)

    gallery_spec = json.loads((ref.RUNS / 'reference_pair_cpu_20261028/gallery.json').read_text())
    lookup = manifest_lookup()
    gallery_rows, labels = [], []
    for c in ref.CLASSES:
        for r in gallery_spec[str(c)]:
            gallery_rows.append(lookup[(r['image_id'], r['annotation_index'])])
            labels.append(c)
    labels = np.array(labels)
    known, unknown = [ref.read_features(n) for n in ('validation-known', 'validation-unknown')]
    feats = {'gallery': extract(model, gallery_rows, device)}
    for name, data in [('known', known), ('unknown', unknown)]:
        feats[name] = extract(model, [lookup[(str(i), int(a))] for i, a in
                                      zip(data['image_ids'], data['annotation_indices'])], device)

    km = np.array([int(ref.hashlib.sha256(g.encode()).hexdigest(), 16) % 2 == 0 for g in known['groups']])
    um, ids, counts = unknown_id_split(unknown['class_ids'])
    bk, bu, (ks, kp), (us, up), _ = score_matrices('class_conditioned_verifier_20261027', ref.PIM, km)
    for a, b in [(known, bk), (unknown, bu)]:
        for k in ('class_ids', 'image_ids', 'annotation_indices'):
            if not np.array_equal(a[k], b[k]):
                raise ValueError('Baseline rows not aligned')
    ks = np.where(np.arange(7)[None, :] == kp[:, None], ks, -1.)
    us = np.where(np.arange(7)[None, :] == up[:, None], us, -1.)

    s = {n: {f: cls_scores(feats[n][f], feats['gallery'][f], labels) for f in FRACTIONS}
         for n in ('known', 'unknown')}
    mix = lambda n: (s[n][1.0] + s[n][.7] + s[n][.5]) / 3
    fuse = lambda base, c: base * ((c + 1) / 2)
    candidates = {'cls_full': (s['known'][1.0], s['unknown'][1.0]),
                  'cls_center70': (s['known'][.7], s['unknown'][.7]),
                  'cls_center50': (s['known'][.5], s['unknown'][.5]),
                  'cls_multi': (mix('known'), mix('unknown')),
                  'baseline_x_full': (fuse(ks, s['known'][1.0]), fuse(us, s['unknown'][1.0])),
                  'baseline_x_center70': (fuse(ks, s['known'][.7]), fuse(us, s['unknown'][.7])),
                  'baseline_x_multi': (fuse(ks, mix('known')), fuse(us, mix('unknown')))}
    results = {}
    for name, (k, u) in candidates.items():
        th = [ref.threshold_zero_false(k[km & (known['class_ids'] == c), j],
              np.r_[k[km & (known['class_ids'] != c), j], u[um, j]]) for j, c in enumerate(ref.CLASSES)]
        results[name] = {'thresholds': th, 'calibration': ref.summarize(k, u, known, km, um, th)}
    selected = max(results, key=lambda n: results[n]['calibration']['known_target_accepted'])
    for name, (k, u) in candidates.items():
        results[name]['evaluation'] = ref.summarize(k, u, known, ~km, ~um, results[name]['thresholds'])
        print(name, 'SELECTED' if name == selected else 'ablation',
              json.dumps(results[name]['evaluation']), flush=True)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / 'results.json').write_text(json.dumps({'selected_by_calibration': selected,
        'candidates': results, 'fractions': FRACTIONS, 'test_used': False,
        'validation_previously_inspected': True, 'unknown_counts_are_target_cases': True},
        indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
