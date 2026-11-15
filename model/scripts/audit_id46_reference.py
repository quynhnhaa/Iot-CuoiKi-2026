"""Audit ID 46 rejection with current target scores; export train/val pictures."""
import csv
import html
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

import train_reference_pair_verifier as ref
from evaluate_recognition_unseen_ids import unknown_id_split
from evaluate_reference_patches_cpu import manifest_lookup
from evaluate_vaipe_target_gate_cpu import score_matrices

OUT = ref.ROOT / 'model/reports/id46-audit-20261028'


def crop(row):
    with Image.open(ref.ROOT / row.get('crop_path', row['image_path'])) as raw:
        im = ImageOps.exif_transpose(raw).convert('RGB')
        if 'crop_path' not in row:
            im = im.crop(tuple(int(row[f'crop_{k}']) for k in ('left', 'top', 'right', 'bottom')))
        return im


def sheet(records, title, path, columns=6):
    w, h, header = 220, 240, 50
    canvas = Image.new('RGB', (columns * w, header + ((len(records) + columns - 1) // columns) * h), '#eeeeee')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
    draw.text((12, 12), title, fill='black', font=font)
    for n, (row, caption) in enumerate(records):
        x, y = n % columns * w, header + n // columns * h
        im = crop(row)
        im.thumbnail((w - 12, 180), Image.Resampling.LANCZOS)
        canvas.paste(im, (x + (w - im.width) // 2, y + (180 - im.height) // 2))
        draw.multiline_text((x + 5, y + 184), caption, font=font, fill='black', spacing=2)
    canvas.save(path, quality=92)


def main():
    import torch
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    train, known, unknown = [ref.read_features(n) for n in
                            ('train-known', 'validation-known', 'validation-unknown')]
    km = np.array([int(ref.hashlib.sha256(g.encode()).hexdigest(), 16) % 2 == 0 for g in known['groups']])
    um, ids, _ = unknown_id_split(unknown['class_ids'])
    lookup = manifest_lookup()
    idx = ref.CLASSES.index(46)
    _, _, (ks, kp), (us, up), temp = score_matrices('class_conditioned_verifier_20261027', ref.PIM, km)
    ks = np.where(kp == idx, ks[:, idx], -1)
    us = np.where(up == idx, us[:, idx], -1)
    run = ref.RUNS / 'reference_patches_cpu_20261028'
    with np.load(run / 'scores.npz', allow_pickle=False) as f:
        kf, uf = f['known_baseline_times_cls'][:, idx], f['unknown_baseline_times_cls'][:, idx]
    def row(data, i):
        return lookup[(str(data['image_ids'][i]), int(data['annotation_indices'][i]))]
    records = []
    for kind, data, score, base, mask in [('known', known, kf, ks, km), ('unknown', unknown, uf, us, um)]:
        for i in range(len(score)):
            if kind == 'known' and int(data['class_ids'][i]) != 46:
                continue
            records.append({'kind': kind, 'partition': 'calibration' if mask[i] else 'evaluation',
                'image_id': str(data['image_ids'][i]), 'annotation_index': int(data['annotation_indices'][i]),
                'group_id': str(data['groups'][i]), 'true_id': int(data['class_ids'][i]),
                'baseline_score': float(base[i]), 'fused_score': float(score[i])})
    with (OUT / 'scores.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, records[0].keys()); w.writeheader(); w.writerows(records)
    summary = {'test_used': False, 'validation_previously_inspected': True,
               'train_count': int((train['class_ids'] == 46).sum()),
               'train_groups': len(set(train['groups'][train['class_ids'] == 46])),
               'temperature': temp, 'by_partition': {}}
    for label, a, b in [('calibration', km, um), ('evaluation', ~km, ~um)]:
        pos = a & (known['class_ids'] == 46)
        order = np.flatnonzero(b)[np.argsort(uf[b])[::-1]]
        summary['by_partition'][label] = {'id46_count': int(pos.sum()),
            'id46_groups': len(set(known['groups'][pos])),
            'pim_correct': int((kp[pos] == idx).sum()),
            'fused_positive_min_median_max': np.quantile(kf[pos], [0, .5, 1]).tolist(),
            'largest_unknown_score': float(uf[b].max()),
            'highest_scoring_unknowns': [{'true_id': int(unknown['class_ids'][i]),
                'image_id': str(unknown['image_ids'][i]), 'annotation_index': int(unknown['annotation_indices'][i]),
                'score': float(uf[i])} for i in order[:12]]}
    validation = []
    for i in np.flatnonzero(known['class_ids'] == 46):
        r = row(known, i)
        caption = f"ID46 {'CAL' if km[i] else 'EVAL'} -> {ref.CLASSES[kp[i]]}\n{r['image_id']} box{r['annotation_index']}\nscore={kf[i]:.4f}"
        validation.append((r, caption))
    sheet(validation, 'ID 46 - all 51 validation ROIs; CAL/EVAL are development partitions', OUT / 'id46-validation-all.jpg')
    chosen, groups = [], set()
    for i in np.flatnonzero(train['class_ids'] == 46):
        r = row(train, i)
        if r['group_id'] not in groups:
            groups.add(r['group_id']); chosen.append((r, f"ID46 TRAIN group={r['group_id']}\n{r['image_id']} box{r['annotation_index']}"))
        if len(chosen) == 24:
            break
    sheet(chosen, 'ID 46 - 24 train examples from different capture groups', OUT / 'id46-train-examples.jpg')
    hardest = np.flatnonzero(um)[np.argsort(uf[um])[::-1]]
    bad, seen = [], set()
    for i in hardest:
        r = row(unknown, i)
        key = (r['class_id'], r['group_id'])
        if key in seen or uf[i] < 0:
            continue
        seen.add(key)
        bad.append((r, f"TRUE ID{r['class_id']} -> target46\n{r['image_id']} box{r['annotation_index']}\nscore={uf[i]:.4f}"))
        if len(bad) == 18:
            break
    sheet(bad, 'NOT ID46: hard calibration negatives (group-diverse), no class107', OUT / 'id46-confusing-other-ids.jpg')
    # All available train/validation ID46 crops, with direct links to the actual files.
    parts = ['<!doctype html><meta charset="utf-8"><title>VAIPE ID46</title>',
             '<style>body{font-family:sans-serif}section{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}img{width:200px;height:180px;object-fit:contain}figure{margin:0;padding:8px;background:#eee}figcaption{font-size:13px}</style>',
             '<h1>VAIPE ID 46 — 424 ROI train/validation</h1><p>ID ảnh VAIPE, chưa xác minh tên thuốc. Không sử dụng test.</p>']
    for name, data in [('TRAIN', train), ('VALIDATION', known)]:
        parts.append(f'<h2>{name}</h2><section>')
        for i in np.flatnonzero(data['class_ids'] == 46):
            r = row(data, i)
            href = html.escape(os.path.relpath(ref.ROOT / r['crop_path'], OUT), quote=True)
            caption = html.escape(f"{r['image_id']} box {r['annotation_index']} / group {r['group_id']}")
            parts.append(f'<figure><a href="{href}"><img loading="lazy" src="{href}"></a><figcaption>{caption}</figcaption></figure>')
        parts.append('</section>')
    (OUT / 'gallery.html').write_text('\n'.join(parts), encoding='utf-8')
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
