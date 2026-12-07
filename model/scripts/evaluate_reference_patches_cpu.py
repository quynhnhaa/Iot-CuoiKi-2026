"""CPU-only DINOv2 reference matching with preserved ROI aspect ratio.

Research experiment: original CLS descriptor and 8x8 pooled local descriptors.
Per-batch caches can be resumed with identical inputs. Thresholds and candidate
selection use calibration only. Old validation is exploratory, never a new test.
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.transforms import functional as TF

import train_reference_pair_verifier as ref
from evaluate_recognition_unseen_ids import unknown_id_split
from evaluate_vaipe_target_gate_cpu import score_matrices


def prepare(image):
    """Fit the whole ROI into 224x224; padding is excluded from patch pooling."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    fitted = ImageOps.contain(image, (224, 224), Image.Resampling.BICUBIC)
    left, top = (224 - fitted.width) // 2, (224 - fitted.height) // 2
    canvas = Image.new('RGB', (224, 224), (124, 116, 104))
    canvas.paste(fitted, (left, top))
    valid = torch.zeros(1, 224, 224)
    valid[:, top:top + fitted.height, left:left + fitted.width] = 1.
    x = TF.normalize(TF.to_tensor(canvas), [.485, .456, .406], [.229, .224, .225])
    return x, valid


def manifest_lookup():
    rows = {}
    for split in ('train', 'validation'):
        for folder in ('yolov7_rois', 'yolov7_unknown'):
            p = ref.ROOT / 'data/processed/vaipe/recognition' / folder / f'{split}.csv'
            with p.open(newline='') as f:
                for r in csv.DictReader(f):
                    rows[(r['image_id'], int(r['annotation_index']))] = r
    return rows


def extract(model, records, cache, batch_size):
    cache.mkdir(exist_ok=True)
    chunks = []
    started = time.monotonic()
    for start in range(0, len(records), batch_size):
        dest = cache / f'{start:06d}.npz'
        if dest.exists():
            with np.load(dest, allow_pickle=False) as f:
                chunks.append({k: f[k].copy() for k in f.files})
            continue
        xs, masks = [], []
        for row in records[start:start + batch_size]:
            with Image.open(ref.ROOT / row.get('crop_path', row['image_path'])) as raw:
                im = ImageOps.exif_transpose(raw).convert('RGB')
                if 'crop_path' not in row:
                    im = im.crop(tuple(int(row[f'crop_{k}']) for k in
                                       ('left', 'top', 'right', 'bottom')))
                x, valid = prepare(im)
            xs.append(x)
            masks.append(valid)
        with torch.inference_mode():
            output = model.forward_features(torch.stack(xs))
            patch = output['x_norm_patchtokens'].transpose(1, 2).reshape(-1, 384, 16, 16)
            valid = F.avg_pool2d(torch.stack(masks), 14, 14)
            denominator = F.avg_pool2d(valid, 2, 2)
            local = F.avg_pool2d(patch * valid, 2, 2) / denominator.clamp_min(1e-6)
            local = F.normalize(local.flatten(2).transpose(1, 2), dim=-1)
            chunk = {'cls': F.normalize(output['x_norm_clstoken'], dim=-1).numpy(),
                     'local': local.numpy(), 'valid': (denominator.flatten(1) >= .5).numpy()}
        with dest.with_suffix('.tmp').open('wb') as f:
            np.savez_compressed(f, **chunk)
        os.replace(dest.with_suffix('.tmp'), dest)
        chunks.append(chunk)
        if start % (batch_size * 20) == 0:
            print(cache.name, min(start + batch_size, len(records)), '/', len(records),
                  'seconds', round(time.monotonic() - started, 1), flush=True)
    return {k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]}


def local_scores(query, gallery, labels):
    cls_scores, patch_scores = [], []
    for c in ref.CLASSES:
        idx = np.flatnonzero(labels == c)
        sim = query['cls'] @ gallery['cls'][idx].T
        nearest = idx[sim.argmax(1)]
        cls_scores.append(sim.max(1))
        scores = []
        for start in range(0, len(nearest), 64):
            r = nearest[start:start + 64]
            a = torch.from_numpy(query['local'][start:start + 64])
            b = torch.from_numpy(gallery['local'][r])
            av = torch.from_numpy(query['valid'][start:start + 64])
            bv = torch.from_numpy(gallery['valid'][r])
            pair = torch.bmm(a, b.transpose(1, 2))
            a_best = pair.masked_fill(~bv[:, None, :], -1.).max(2).values
            b_best = pair.masked_fill(~av[:, :, None], -1.).max(1).values
            score = ((a_best * av).sum(1) / av.sum(1).clamp_min(1) +
                     (b_best * bv).sum(1) / bv.sum(1).clamp_min(1)) / 2
            scores.append(score.numpy())
        patch_scores.append(np.concatenate(scores))
    return np.stack(cls_scores, 1), np.stack(patch_scores, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        p.error('batch-size and threads must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261028)
    torch.use_deterministic_algorithms(True)
    source = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
    weights = ref.ROOT / 'model/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'
    gallery_path = ref.RUNS / 'reference_pair_cpu_20261028/gallery.json'
    gallery_spec = json.loads(gallery_path.read_text())
    lookup = manifest_lookup()
    gallery_rows, labels = [], []
    for c in ref.CLASSES:
        for r in gallery_spec[str(c)]:
            gallery_rows.append(lookup[(r['image_id'], r['annotation_index'])])
            labels.append(c)
    known, unknown = [ref.read_features(n) for n in ('validation-known', 'validation-unknown')]
    rows = {'gallery': gallery_rows}
    for name, data in [('known', known), ('unknown', unknown)]:
        rows[name] = [lookup[(str(i), int(a))] for i, a in
                      zip(data['image_ids'], data['annotation_indices'])]
    config = {'script_sha256': ref.digest(Path(__file__)), 'weights_sha256': ref.digest(weights),
        'gallery_sha256': ref.digest(gallery_path), 'torch_version': str(torch.__version__),
        'batch_size': args.batch_size, 'threads': args.threads, 'device': 'cpu',
        'preprocess': '224 square letterbox, full ROI, neutral padding, valid patch mask',
        'local_score': 'symmetric mean of nearest patch cosine; 8x8 pooled tokens; top1 CLS reference',
        'test_used': False, 'validation_previously_inspected': True,
        'roi_records': rows,
        'image_sha256': {path: ref.digest(ref.ROOT / path)
                         for path in sorted({r.get('crop_path', r['image_path'])
                         for records in rows.values() for r in records})}}
    out = args.out.resolve()
    if args.resume:
        if json.loads((out / 'run-manifest.json').read_text()) != config:
            raise ValueError('Resume inputs/configuration changed')
    else:
        out.mkdir(parents=True, exist_ok=False)
        (out / 'run-manifest.json').write_text(json.dumps(config, indent=2) + '\n')
    model = torch.hub.load(str(source), 'dinov2_vits14', source='local', pretrained=False)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval()
    feature = {name: extract(model, records, out / name, args.batch_size)
               for name, records in rows.items()}
    cls_k, local_k = local_scores(feature['known'], feature['gallery'], np.array(labels))
    cls_u, local_u = local_scores(feature['unknown'], feature['gallery'], np.array(labels))
    km = np.array([int(ref.hashlib.sha256(g.encode()).hexdigest(), 16) % 2 == 0 for g in known['groups']])
    um, ids, counts = unknown_id_split(unknown['class_ids'])
    bk, bu, (ks, kp), (us, up), _ = score_matrices(
        'class_conditioned_verifier_20261027', ref.PIM, km)
    for a, b in [(known, bk), (unknown, bu)]:
        for k in ('class_ids', 'image_ids', 'annotation_indices'):
            if not np.array_equal(a[k], b[k]):
                raise ValueError('Baseline rows not aligned')
    # Retain baseline's argmax restriction for score fusion only.
    ks = np.where(np.arange(7)[None, :] == kp[:, None], ks, -1.)
    us = np.where(np.arange(7)[None, :] == up[:, None], us, -1.)
    candidates = {
        'letterbox_cls': (cls_k, cls_u),
        'letterbox_local': (local_k, local_u),
        'baseline_times_cls': (ks * ((cls_k + 1) / 2), us * ((cls_u + 1) / 2)),
        'baseline_times_local': (ks * ((local_k + 1) / 2), us * ((local_u + 1) / 2)),
    }
    results = {}
    for name, (k, u) in candidates.items():
        thresholds = [ref.threshold_zero_false(k[km & (known['class_ids'] == c), j],
                      np.r_[k[km & (known['class_ids'] != c), j], u[um, j]])
                      for j, c in enumerate(ref.CLASSES)]
        results[name] = {'thresholds': thresholds,
                        'calibration': ref.summarize(k, u, known, km, um, thresholds)}
    selected = max(results, key=lambda n: results[n]['calibration']['known_target_accepted'])
    for name, (k, u) in candidates.items():
        results[name]['evaluation'] = ref.summarize(k, u, known, ~km, ~um, results[name]['thresholds'])
        print(name, 'SELECTED' if name == selected else 'ablation',
              json.dumps(results[name]['evaluation']), flush=True)
    (out / 'results.json').write_text(json.dumps({'selected_by_calibration': selected,
        'candidates': results, 'unknown_calibration_ids': ids[0], 'unknown_evaluation_ids': ids[1],
        'unknown_counts': counts, 'test_used': False, 'validation_previously_inspected': True,
        'unknown_counts_are_target_cases': True}, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(out / 'scores.npz', **{f'known_{n}': k for n, (k, u) in candidates.items()},
                        **{f'unknown_{n}': u for n, (k, u) in candidates.items()})


if __name__ == '__main__':
    main()
