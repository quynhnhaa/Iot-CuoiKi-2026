"""Research: learn a shared same/different comparator for query/reference ROIs.

Uses cached frozen PIM and DINOv2 features, train-only reference galleries,
cross-group positive pairs and identity-disjoint unknown validation. No test
access or hardware authorization. The operational pipeline is not modified.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'model/runs/recognition'
PIM = RUNS / 'open_set_features_20261026'
DINO = RUNS / 'dinov2_vits14_features_20261027'
CLASSES = [64, 91, 89, 99, 51, 46, 10]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def unit(x):
    return x.astype(np.float32) / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-8)


def read_features(name):
    with np.load(DINO / f'{name}.npz', allow_pickle=False) as f:
        d = {k: f[k].copy() for k in f.files}
    with np.load(PIM / f'{name}.npz', allow_pickle=False) as f:
        p = {k: f[k].copy() for k in f.files}
    # The DINO cache already excludes all unknown validation identities from train.
    if name == 'train-unknown':
        keep = np.isin(p['class_ids'], np.unique(d['class_ids']))
        p = {k: v[keep] for k, v in p.items()}
    for k in ('image_ids', 'annotation_indices', 'class_ids'):
        if not np.array_equal(d[k], p[k]):
            raise ValueError(f'Feature alignment error: {name}/{k}')
    split, kind = name.split('-')
    folder = 'yolov7_rois' if kind == 'known' else 'yolov7_unknown'
    path = ROOT / 'data/processed/vaipe/recognition' / folder / f'{split}.csv'
    with path.open(newline='') as f:
        lookup = {(r['image_id'], int(r['annotation_index'])): r for r in csv.DictReader(f)}
    rows = [lookup[(str(i), int(a))] for i, a in zip(d['image_ids'], d['annotation_indices'])]
    if any(int(r['class_id']) != int(c) for r, c in zip(rows, d['class_ids'])):
        raise ValueError('Manifest identity mismatch')
    d['groups'] = np.array([r['group_id'] for r in rows])
    d['dino'] = unit(d.pop('features'))
    d['features'] = np.concatenate([unit(p['features']), d['dino']], axis=1) / math.sqrt(2)
    keep = d['class_ids'] != 107
    return {k: v[keep] for k, v in d.items()}


class PairVerifier(nn.Module):
    """Symmetric comparator; there is no fixed class-ID output layer."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(nn.Linear(2 * dim, 128), nn.ReLU(),
                                 nn.Dropout(.1), nn.Linear(128, 1))

    def forward(self, a, b):
        pair = torch.cat([(a - b).abs() * math.sqrt(self.dim),
                          a * b * self.dim], dim=-1)
        return self.net(pair).squeeze(-1)


def pair_pools(data, rng):
    ids, groups = data['class_ids'], data['groups']
    by_class = {int(c): np.flatnonzero(ids == c) for c in np.unique(ids)}
    positive = [np.flatnonzero((ids == c) & (groups != g)) for c, g in zip(ids, groups)]
    eligible = {c: idx[np.array([len(positive[i]) > 0 for i in idx])]
                for c, idx in by_class.items()}
    eligible = {c: idx for c, idx in eligible.items() if len(idx)}
    # A class-balanced candidate pool; all mining is restricted to train.
    candidates = np.concatenate([rng.choice(v, min(32, len(v)), replace=False)
                                 for v in by_class.values()])
    x = torch.from_numpy(data['features'])
    hard = []
    for start in range(0, len(x), 256):
        score = (x[start:start + 256] @ x[candidates].T).numpy()
        invalid = ((ids[start:start + 256, None] == ids[candidates]) |
                   (groups[start:start + 256, None] == groups[candidates]))
        score[invalid] = -np.inf
        order = np.argsort(score, axis=1)[:, -16:]
        if not np.isfinite(np.take_along_axis(score, order, axis=1)).all():
            raise ValueError('Not enough cross-class, cross-group hard negatives')
        hard.append(candidates[order])
    return by_class, positive, eligible, np.concatenate(hard)


def sample_pairs(data, pools, rng, batch_size):
    by_class, positives, eligible, hard = pools
    labels = np.array(sorted(eligible))
    anchors = np.array([rng.choice(eligible[int(c)]) for c in
                        rng.choice(labels, batch_size)])
    same = rng.random(batch_size) < .5
    refs = []
    all_labels = np.array(sorted(by_class))
    for i, is_same in zip(anchors, same):
        if is_same:
            refs.append(rng.choice(positives[i]))
        elif rng.random() < .5:
            refs.append(rng.choice(hard[i]))
        else:
            other = int(rng.choice(all_labels[all_labels != data['class_ids'][i]]))
            valid = by_class[other][data['groups'][by_class[other]] != data['groups'][i]]
            refs.append(rng.choice(valid) if len(valid) else rng.choice(hard[i]))
    refs = np.asarray(refs)
    assert np.all(data['groups'][anchors] != data['groups'][refs])
    assert np.array_equal(data['class_ids'][anchors] == data['class_ids'][refs], same)
    return anchors, refs, same.astype(np.float32)


def reference_gallery(data, count):
    """One medoid per capture group, then farthest-first selection on train."""
    x, labels, groups = data['features'], data['class_ids'], data['groups']
    result = {}
    for c in CLASSES:
        idx = np.flatnonzero(labels == c)
        medoids = []
        for g in sorted(set(groups[idx])):
            candidates = idx[groups[idx] == g]
            center = unit(x[candidates].mean(0, keepdims=True))[0]
            medoids.append(int(candidates[np.argmax(x[candidates] @ center)]))
        medoids = np.array(medoids)
        center = unit(x[idx].mean(0, keepdims=True))[0]
        chosen = [int(np.argmax(x[medoids] @ center))]
        while len(chosen) < min(count, len(medoids)):
            similarity = (x[medoids] @ x[medoids[chosen]].T).max(1)
            similarity[chosen] = np.inf
            chosen.append(int(np.argmin(similarity)))
        result[c] = medoids[chosen]
    return result


def score_queries(model, train, query, gallery, device):
    results = {k: [] for k in ('pair_fused', 'cosine_fused', 'cosine_dino')}
    with torch.inference_mode():
        for c in CLASSES:
            refs = torch.from_numpy(train['features'][gallery[c]]).to(device)
            scores = []
            for block in torch.from_numpy(query['features']).split(64):
                block = block.to(device)
                a = block[:, None, :].expand(-1, len(refs), -1)
                b = refs[None, :, :].expand(len(block), -1, -1)
                scores.append(model(a, b).max(1).values.cpu().numpy())
            results['pair_fused'].append(np.concatenate(scores))
            for name, key in [('cosine_fused', 'features'), ('cosine_dino', 'dino')]:
                scores = query[key] @ train[key][gallery[c]].T
                results[name].append(scores.max(1))
    return {k: np.stack(v, axis=1) for k, v in results.items()}


def threshold_zero_false(positive, negative):
    # Lowest positive score strictly above every calibration negative.
    valid = positive[positive > negative.max()]
    return float(valid.min()) if len(valid) else None


def summarize(ks, us, known, km, um, thresholds):
    per = {}
    for j, c in enumerate(CLASSES):
        truth = known['class_ids'][km] == c
        t = thresholds[j]
        ka = np.zeros(int(km.sum()), bool) if t is None else ks[km, j] >= t
        ua = np.zeros(int(um.sum()), bool) if t is None else us[um, j] >= t
        per[str(c)] = {'known_target_accepted': int((ka & truth).sum()),
                       'known_target_total': int(truth.sum()),
                       'other_known_accepted': int((ka & ~truth).sum()),
                       'other_known_total': int((~truth).sum()),
                       'unknown_accepted': int(ua.sum()), 'unknown_total': len(ua)}
    return {'per_target': per,
            'known_target_accepted': sum(v['known_target_accepted'] for v in per.values()),
            'known_target_total': int(km.sum()),
            'other_known_accepted_target_cases': sum(v['other_known_accepted'] for v in per.values()),
            'unknown_accepted_target_cases': sum(v['unknown_accepted'] for v in per.values()),
            'unknown_unique_roi_count': int(um.sum()),
            'unknown_target_comparisons': int(um.sum()) * len(CLASSES)}


def evaluate(model, train, known, unknown, gallery, device, out):
    from evaluate_recognition_unseen_ids import unknown_id_split
    km = np.array([int(hashlib.sha256(g.encode()).hexdigest(), 16) % 2 == 0
                   for g in known['groups']])
    um, id_groups, counts = unknown_id_split(unknown['class_ids'])
    assert set(known['groups'][km]).isdisjoint(known['groups'][~km])
    assert set(id_groups[0]).isdisjoint(id_groups[1])
    started = time.monotonic()
    ks = score_queries(model, train, known, gallery, device)
    us = score_queries(model, train, unknown, gallery, device)
    candidates = {}
    for name in ks:
        thresholds = []
        for j, c in enumerate(CLASSES):
            positive = ks[name][km & (known['class_ids'] == c), j]
            negative = np.r_[ks[name][km & (known['class_ids'] != c), j], us[name][um, j]]
            thresholds.append(threshold_zero_false(positive, negative))
        candidates[name] = {'thresholds': thresholds,
            'calibration': summarize(ks[name], us[name], known, km, um, thresholds)}
    # Lock variant using calibration before consulting held-out scores.
    selected = max(candidates, key=lambda n: candidates[n]['calibration']['known_target_accepted'])
    for name in candidates:
        candidates[name]['evaluation'] = summarize(ks[name], us[name], known, ~km, ~um,
                                                   candidates[name]['thresholds'])
    result = {'selected_by_calibration': selected, 'candidates': candidates,
        'unknown_calibration_ids': id_groups[0], 'unknown_evaluation_ids': id_groups[1],
        'unknown_counts': counts, 'score_seconds_all_candidates': time.monotonic() - started,
        'test_used': False, 'validation_previously_inspected': True,
        'scope': 'Exploratory target verification, no operational approval',
        'unknown_counts_are_target_cases': True}
    (out / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    np.savez_compressed(out / 'scores.npz', **{f'known_{k}': v for k, v in ks.items()},
                        **{f'unknown_{k}': v for k, v in us.items()},
                        known_calibration_mask=km, unknown_calibration_mask=um,
                        known_class_ids=known['class_ids'], unknown_class_ids=unknown['class_ids'],
                        known_image_ids=known['image_ids'], unknown_image_ids=unknown['image_ids'],
                        known_annotation_indices=known['annotation_indices'],
                        unknown_annotation_indices=unknown['annotation_indices'])
    for name, value in candidates.items():
        print(name, 'SELECTED' if name == selected else 'ablation',
              json.dumps(value['evaluation'], ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--steps-per-epoch', type=int, default=32)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--gallery-size', type=int, default=16)
    p.add_argument('--seed', type=int, default=20261028)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--stop-after-epoch', type=int, help='Save and exit at an epoch boundary')
    p.add_argument('--skip-evaluation', action='store_true')
    args = p.parse_args()
    if min(args.threads, args.epochs, args.steps_per_epoch, args.batch_size, args.gallery_size) < 1:
        p.error('Training sizes must be positive')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    rng = np.random.default_rng(args.seed)
    if args.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA requested but unavailable')
    device = torch.device(args.device)
    feature_paths = [d / f'{n}.npz' for d in (PIM, DINO) for n in
                     ('train-known', 'train-unknown', 'validation-known', 'validation-unknown')]
    metadata_paths = [ROOT / 'data/processed/vaipe/recognition' / d / f'{s}.csv'
                      for d in ('yolov7_rois', 'yolov7_unknown') for s in ('train', 'validation')]
    config = {k: v for k, v in vars(args).items() if k not in
              ('out', 'resume', 'stop_after_epoch', 'skip_evaluation')}
    config.update({'script_sha256': digest(Path(__file__)),
        'input_sha256': {str(v.relative_to(ROOT)): digest(v) for v in feature_paths + metadata_paths},
        'torch_version': str(torch.__version__), 'numpy_version': str(np.__version__),
        'learning_rate': .001, 'weight_decay': .01, 'test_used': False,
        'aggregation': 'maximum reference score; direct target verification, no PIM argmax gate'})
    out = args.out.resolve()
    if args.resume:
        saved = torch.load(out / 'last.pt', map_location='cpu', weights_only=True)
        if config != saved['config']:
            raise ValueError('Resume configuration, code or input hashes differ')
    elif out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}; use --resume')
    else:
        out.mkdir(parents=True)
        (out / 'run-manifest.json').write_text(json.dumps(config, indent=2) + '\n')
    kt, ut, kv, uv = [read_features(n) for n in
                       ('train-known', 'train-unknown', 'validation-known', 'validation-unknown')]
    if not set(ut['class_ids']).isdisjoint(uv['class_ids']):
        raise ValueError('Unknown train and validation IDs overlap')
    train = {k: np.concatenate([kt[k], ut[k]]) for k in kt}
    if not set(train['groups']).isdisjoint(set(kv['groups']) | set(uv['groups'])):
        raise ValueError('Train and validation capture groups overlap')
    pools = pair_pools(train, rng)
    gallery = reference_gallery(train, args.gallery_size)
    gallery_metadata = {str(c): [{'image_id': str(train['image_ids'][i]),
        'annotation_index': int(train['annotation_indices'][i]), 'group_id': str(train['groups'][i])}
        for i in indices] for c, indices in gallery.items()}
    (out / 'gallery.json').write_text(json.dumps(gallery_metadata, indent=2) + '\n')
    (out / 'data-audit.json').write_text(json.dumps({'train_roi_count': len(train['class_ids']),
        'train_ids': sorted(map(int, set(train['class_ids']))),
        'negative_train_ids': sorted(map(int, set(ut['class_ids']))),
        'pair_positive_eligible_ids': sorted(pools[2]), 'class_107_excluded': True,
        'train_validation_groups_disjoint': True, 'unknown_train_validation_ids_disjoint': True,
        'validation_previously_inspected': True}, indent=2) + '\n')
    model = PairVerifier(train['features'].shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    epoch_start, history = 0, []
    if args.resume:
        model.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        scheduler.load_state_dict(saved['scheduler'])
        torch.set_rng_state(saved['torch_rng'])
        rng.bit_generator.state = saved['numpy_rng']
        if args.device == 'cuda':
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
        epoch_start, history = saved['epoch'], saved['history']
    x = torch.from_numpy(train['features']).to(device)
    for epoch in range(epoch_start, args.epochs):
        started = time.monotonic()
        model.train()
        loss_sum, lr = 0., optimizer.param_groups[0]['lr']
        for _ in range(args.steps_per_epoch):
            a, b, y = sample_pairs(train, pools, rng, args.batch_size)
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[a], x[b]),
                                                       torch.from_numpy(y).to(device))
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())
        scheduler.step()
        record = {'epoch': epoch + 1, 'loss': loss_sum / args.steps_per_epoch,
                  'learning_rate': lr, 'next_learning_rate': scheduler.get_last_lr()[0]}
        history.append(record)
        payload = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(), 'epoch': epoch + 1, 'config': config,
            'history': history, 'torch_rng': torch.get_rng_state(),
            'numpy_rng': rng.bit_generator.state,
            'cuda_rng': torch.cuda.get_rng_state_all() if args.device == 'cuda' else []}
        torch.save(payload, out / 'last.tmp')
        os.replace(out / 'last.tmp', out / 'last.pt')
        print(json.dumps({**record, 'seconds': time.monotonic() - started}), flush=True)
        if args.stop_after_epoch and epoch + 1 >= args.stop_after_epoch:
            return
    model.eval()
    if not args.skip_evaluation:
        evaluate(model, train, kv, uv, gallery, device, out)


if __name__ == '__main__':
    main()
