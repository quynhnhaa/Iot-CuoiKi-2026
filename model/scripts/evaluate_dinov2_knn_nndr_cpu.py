"""Training-free kNN / nearest-neighbour-distance-ratio gate on frozen DINOv2-S/14 CLS (CPU).

No faiss (bank is 5.8k x 384, exact numpy search). Per target t the score is built from the
train-known bank (and optionally train-unknown negatives, whose IDs never overlap the
validation unknown IDs). Two threshold rules, both fitted on calibration only:
  zero : lowest target score above every calibration negative (same rule as earlier runs)
  evt  : generalized-Pareto fit of the upper tail of calibration negatives, set so the
         estimated negative pass rate is 1%
Same unseen-ID evaluation as the other 28/10 experiments; no test access.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import genpareto

import train_reference_pair_verifier as ref
from evaluate_recognition_unseen_ids import unknown_id_split

C = ref.CLASSES
K_VOTE = 10


def scores(query, bank, bank_y, neg):
    sim_k = query @ bank.T
    sim_n = query @ neg.T
    out = {k: np.zeros((len(query), len(C))) for k in ('cos_top1', 'nndr_known', 'nndr_with_negatives', 'vote10')}
    all_sim = np.concatenate([sim_k, sim_n], 1)
    all_y = np.concatenate([bank_y, np.full(len(neg), -1)])
    top = np.argsort(-all_sim, 1)[:, :K_VOTE]
    for j, c in enumerate(C):
        in_t = bank_y == c
        d_t = 1 - sim_k[:, in_t].max(1)
        d_known = 1 - sim_k[:, ~in_t].max(1)
        d_all = 1 - np.maximum(sim_k[:, ~in_t].max(1), sim_n.max(1))
        out['cos_top1'][:, j] = -d_t
        out['nndr_known'][:, j] = -d_t / d_known
        out['nndr_with_negatives'][:, j] = -d_t / d_all
        out['vote10'][:, j] = (all_y[top] == c).mean(1) - 1e-3 * d_t
    return out


def evt_threshold(negatives, tail=.15, far=.01):
    u = np.quantile(negatives, 1 - tail)
    excess = negatives[negatives > u] - u
    if len(excess) < 20:
        return float(negatives.max()) + 1e-9
    shape, _, scale = genpareto.fit(excess, floc=0)
    return float(u + genpareto.ppf(1 - far / tail, shape, loc=0, scale=scale))


def evaluate_one(name, feature_key, k, u, known, unknown, km, um):
    res = {}
    for rule in ('zero', 'evt'):
        th = []
        for j, c in enumerate(C):
            pos = k[km & (known['class_ids'] == c), j]
            negs = np.r_[k[km & (known['class_ids'] != c), j], u[um, j]]
            th.append(ref.threshold_zero_false(pos, negs) if rule == 'zero' else evt_threshold(negs))
        res[rule] = {'thresholds': th, 'calibration': ref.summarize(k, u, known, km, um, th),
                     'evaluation': ref.summarize(k, u, known, ~km, ~um, th)}
        e = res[rule]['evaluation']
        print(f"{feature_key:8s} {name:20s} {rule:5s} known {e['known_target_accepted']}/{e['known_target_total']} "
              f"other-known {e['other_known_accepted_target_cases']} unknown {e['unknown_accepted_target_cases']}",
              flush=True)
    return res


def main():
    train = ref.read_features('train-known')
    negatives = ref.read_features('train-unknown')
    known = ref.read_features('validation-known')
    unknown = ref.read_features('validation-unknown')
    unit = ref.unit
    km = np.array([int(hashlib.sha256(g.encode()).hexdigest(), 16) % 2 == 0 for g in known['groups']])
    um, ids, _ = unknown_id_split(unknown['class_ids'])
    print('known val', len(km), 'unknown val', len(um), 'neg IDs overlapping validation unknown IDs:',
          len(set(map(int, negatives['class_ids'])) & set(map(int, unknown['class_ids']))), flush=True)
    results = {}
    for feature_key in ('dino', 'features'):  # pure DINOv2 CLS, then PIM+DINOv2 concatenation
        bank, bank_y, neg = unit(train[feature_key]), train['class_ids'], unit(negatives[feature_key])
        sk = scores(unit(known[feature_key]), bank, bank_y, neg)
        su = scores(unit(unknown[feature_key]), bank, bank_y, neg)
        print('feature', feature_key, bank.shape, flush=True)
        for name in sk:
            results[f'{feature_key}/{name}'] = evaluate_one(name, feature_key, sk[name], su[name],
                                                            known, unknown, km, um)
    out = ref.ROOT / 'model/runs/recognition/dinov2_knn_nndr_cpu_20261028'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'results.json').write_text(json.dumps({'results': results, 'test_used': False,
        'validation_previously_inspected': True, 'unknown_counts_are_target_cases': True},
        indent=2, allow_nan=False, default=lambda o: None if o is None else float(o)) + '\n')


if __name__ == '__main__':
    main()
