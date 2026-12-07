"""Distill EfficientNetV2-S defect inspector into a light student (Raspberry Pi 4 target).

Data: PharmaVision train (190 normal + 190 defective) and, with --vaipe, VAIPE train ROIs
labelled `normal` (hard negatives: score lines, embossed text, capsule seams).
Loss: CE on hard labels + temperature KD from the teacher. KD is applied only to
PharmaVision samples; teacher falsely flags VAIPE normals, so those use the hard label only.
Selection on validation only (PharmaVision val + VAIPE val false alarm); test is never read.
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
PV_MANIFEST = ROOT / 'data/processed/pharmavision/manifest.csv'
VAIPE_TRAIN = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/train.csv'
CAPTURED_CSV = ROOT / 'data/captured/captured_rois.csv'
VAIPE_VAL = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/validation.csv'
TEACHER = ROOT / 'model/runs/defect/efficientnetv2s_finalblocks_cpu_20261027/best.pt'
RUNS = ROOT / 'model/runs/defect'
SEED = 20261125
CROP_SCALE = 0.8  # RandomResizedCrop lower bound; overridden by --crop-scale
NEIGH_P = 0.0      # probability of pasting neighbouring pills/fragments at the crop border (--neighbor-p)
NEIGH_POOL = []
COLOR_AUG = False  # strong hue/saturation jitter (--color-aug)
SYNTH_P = 0.0      # probability a PV/captured normal becomes a synthetic defect (--synth-p)


def _bg_color(arr):
    border = np.concatenate([arr[:3].reshape(-1, 3), arr[-3:].reshape(-1, 3), arr[:, :3].reshape(-1, 3), arr[:, -3:].reshape(-1, 3)])
    return np.median(border, axis=0)


def _pill_mask(arr, bg):
    """Rough pill silhouette: pixels far from the border colour, largest blob, holes filled."""
    from scipy import ndimage as ndi
    dist = np.linalg.norm(arr - bg, axis=2)
    hist, edges = np.histogram(dist, bins=64); mid = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist); w1 = w0[-1] - w0; m0 = np.cumsum(hist * mid) / np.maximum(w0, 1)
    m1 = (np.sum(hist * mid) - np.cumsum(hist * mid)) / np.maximum(w1, 1)
    thr = max(18.0, mid[np.argmax(w0 * w1 * (m0 - m1) ** 2)])  # Otsu
    m = ndi.binary_opening(ndi.binary_closing(dist > thr, iterations=2), iterations=2)
    lab, n = ndi.label(m)
    if n:
        m = lab == (1 + np.argmax(ndi.sum(m, lab, range(1, n + 1))))
    m = ndi.binary_fill_holes(m)
    if not (0.12 < m.mean() < 0.97):  # segmentation failed: fall back to a central ellipse
        h, w = m.shape; yy, xx = np.ogrid[:h, :w]; m = ((xx - w / 2) / (.42 * w)) ** 2 + ((yy - h / 2) / (.42 * h)) ** 2 < 1
    return m


def synth_defect(im):
    """Label-flipping augmentation on a normal ROI: edge chip, crack, CutPaste or powdery erosion, always inside the pill."""
    from PIL import ImageDraw, ImageFilter
    from scipy import ndimage as ndi
    w, h = im.size; arr = np.asarray(im).astype(np.float32); bg = _bg_color(arr)
    mask = _pill_mask(arr, bg); ys, xs = np.nonzero(mask); u = min(w, h)
    pill = arr[mask].mean(0); edge = mask & ~ndi.binary_erosion(mask, iterations=3); ey, ex = np.nonzero(edge)
    layer = Image.new('L', (w, h), 0); d = ImageDraw.Draw(layer)
    kind = random.choice(['chip', 'crack', 'cutpaste', 'erosion']); out = arr.copy()
    if kind == 'chip' and len(ex):  # notch bitten out of the rim
        i = random.randrange(len(ex)); cx, cy, r = ex[i], ey[i], random.uniform(.06, .15) * u
        pts = [(cx + r * random.uniform(.6, 1.2) * np.cos(t), cy + r * random.uniform(.6, 1.2) * np.sin(t)) for t in np.linspace(0, 6.28, 9)[:-1]]
        d.polygon(pts, fill=255); reg = (np.asarray(layer) > 0) & mask
        out[reg] = bg + np.random.normal(0, 3, (reg.sum(), 3))
    elif kind == 'crack' and len(ex):  # thin random walk from the rim inward
        i = random.randrange(len(ex)); x, y = float(ex[i]), float(ey[i]); ang = np.arctan2(h / 2 - y, w / 2 - x)
        for _ in range(random.randint(8, 16)):
            ang += random.uniform(-.7, .7); nx, ny = x + np.cos(ang) * u * .05, y + np.sin(ang) * u * .05
            d.line([(x, y), (nx, ny)], fill=255, width=max(1, int(u * random.uniform(.008, .018)))); x, y = nx, ny
        reg = (np.asarray(layer) > 0) & mask
        out[reg] = pill * .3 if random.random() < .7 else np.minimum(255, pill + 110)
    elif kind == 'cutpaste':  # copy an interior patch of the same pill to another spot with a tonal shift
        pw, ph = int(w * random.uniform(.10, .22)), int(h * random.uniform(.10, .22)); j = random.randrange(len(xs)); k = random.randrange(len(xs))
        sx, sy, tx, ty = int(np.clip(xs[j] - pw // 2, 0, w - pw)), int(np.clip(ys[j] - ph // 2, 0, h - ph)), int(np.clip(xs[k] - pw // 2, 0, w - pw)), int(np.clip(ys[k] - ph // 2, 0, h - ph))
        patch = arr[sy:sy + ph, sx:sx + pw] * random.uniform(.75, 1.25); reg = np.zeros((h, w), bool); reg[ty:ty + ph, tx:tx + pw] = True; reg &= mask
        full = np.zeros_like(arr); full[ty:ty + ph, tx:tx + pw] = patch; out[reg] = np.clip(full[reg], 0, 255)
    else:  # powdery erosion
        for _ in range(random.randint(2, 5)):
            j = random.randrange(len(xs)); rr = random.uniform(.04, .11) * u
            d.ellipse([xs[j] - rr, ys[j] - rr * random.uniform(.6, 1), xs[j] + rr, ys[j] + rr], fill=random.randint(150, 230))
        soft = np.asarray(layer.filter(ImageFilter.GaussianBlur(max(1, u * .012)))).astype(np.float32)[..., None] / 255 * mask[..., None]
        noise = np.random.normal(0, 6, arr.shape); out = arr * (1 - soft) + np.minimum(255, pill + 85 + noise) * soft
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


THRESHOLD = 0.40
# quota of VAIPE normals per class (same emphasis as finetune_defect_hard_negatives.py)
HARD_NEG = {91: 150, 89: 100, 99: 80, 64: 50, 51: 30, 46: 20, 10: 20}
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def build_neighbor_pool():
    """Pill crops usable as neighbours: PharmaVision train+val (never test), 800 VAIPE train ROIs, captured ROIs."""
    pool = [p for p, _ in pv_split(True) + pv_split(False)]
    with VAIPE_TRAIN.open(newline='') as f:
        v = [ROOT / r['crop_path'] for r in csv.DictReader(f)]
    random.Random(7).shuffle(v)
    return pool + v[:800] + [p for p, _, _ in captured_items()]


def add_neighbors(im, pool):
    """Paste 1-2 silhouettes of other pills so that only a sliver or corner enters the frame (as in multi-pill scenes)."""
    w, h = im.size; u = min(w, h); out = im.copy()
    for _ in range(random.choice([1, 1, 2])):
        with Image.open(random.choice(pool)) as raw:
            nb = ImageOps.exif_transpose(raw).convert('RGB')
        nb.thumbnail((256, 256)); arr = np.asarray(nb).astype(np.float32)
        m = _pill_mask(arr, _bg_color(arr)); ys, xs = np.nonzero(m)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        patch = nb.crop(box); mask = Image.fromarray((m[box[1]:box[3], box[0]:box[2]] * 255).astype(np.uint8))
        k = u * random.uniform(0.5, 1.1) / max(patch.size)
        size = (max(4, int(patch.width * k)), max(4, int(patch.height * k)))
        patch, mask = patch.resize(size), mask.resize(size)
        ang = random.uniform(0, 360); patch = patch.rotate(ang, expand=True); mask = mask.rotate(ang, expand=True)
        pw, ph = patch.size; side = random.choice('LRTB')
        depth = random.uniform(0.05, 0.30) * (w if side in 'LR' else h)  # how far the neighbour reaches into the frame
        if side == 'L':   x, y = depth - pw, random.uniform(-0.3 * ph, h - 0.7 * ph)
        elif side == 'R': x, y = w - depth, random.uniform(-0.3 * ph, h - 0.7 * ph)
        elif side == 'T': x, y = random.uniform(-0.3 * pw, w - 0.7 * pw), depth - ph
        else:             x, y = random.uniform(-0.3 * pw, w - 0.7 * pw), h - depth
        out.paste(patch, (int(x), int(y)), mask)
    return out


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def pv_rows():
    with PV_MANIFEST.open(newline='') as f:
        return [r for r in csv.DictReader(f)]


def pv_split(train):
    want = 'train' if train else 'validation'
    return [(ROOT / r['image_path'], int(r['label'] == 'defective')) for r in pv_rows() if r['split'] == want]


def captured_items():
    """(path, label, drug) for the 44 captured ROIs; label 1 = defective."""
    with CAPTURED_CSV.open(newline='') as f:
        return [(ROOT / r['crop_path'], int(r['condition'] == 'defective'), r['drug_name']) for r in csv.DictReader(f)]


def pv_fold(k, folds):
    """Stratified k-fold over PharmaVision train+validation (test excluded). Returns (train, held-out)."""
    rows = [r for r in pv_rows() if r['split'] in ('train', 'validation')]
    rng = random.Random(1234)  # fixed: fold assignment must not depend on the training seed
    assign = {}
    for label in ('normal', 'defective'):
        grp = sorted(r['image_path'] for r in rows if r['label'] == label)
        rng.shuffle(grp)
        for i, ip in enumerate(grp):
            assign[ip] = i % folds
    item = lambda r: (ROOT / r['image_path'], int(r['label'] == 'defective'))
    return ([item(r) for r in rows if assign[r['image_path']] != k],
            [item(r) for r in rows if assign[r['image_path']] == k])


class Data(Dataset):
    def __init__(self, train, use_vaipe, size, pv_items=None, cap_items=()):
        self.train = train
        self.s = [(p, y, 'pv') for p, y in (pv_items if pv_items is not None else pv_split(train))]
        self.s += [(p, y, 'cap') for p, y in cap_items]
        rng = random.Random(SEED)
        if train and use_vaipe:
            by = {}
            with VAIPE_TRAIN.open(newline='') as f:
                for r in csv.DictReader(f):
                    by.setdefault(int(r['class_id']), []).append(ROOT / r['crop_path'])
            for cid, q in HARD_NEG.items():
                p = by.get(cid, [])[:]; rng.shuffle(p)
                self.s += [(x, 0, 'vaipe') for x in p[:q]]
        if not train:  # VAIPE val false-alarm probe is always measured, even for the baseline
            with VAIPE_VAL.open(newline='') as f:
                rows = list(csv.DictReader(f))
            random.Random(SEED + 1).shuffle(rows)
            self.s += [(ROOT / r['crop_path'], 0, 'vaipe') for r in rows[:500]]
        if train:
            self.t = transforms.Compose([
                transforms.RandomResizedCrop(size, scale=(CROP_SCALE, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(.3, .3, .5, .12) if COLOR_AUG else transforms.ColorJitter(.1, .1),
                transforms.RandomGrayscale(.05 if COLOR_AUG else 0),
                transforms.ToTensor(), NORM])
        else:
            self.t = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), NORM])

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        p, y, src = self.s[i]
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
        code = {'pv': 1, 'vaipe': 0, 'cap': 2}[src]
        if self.train and SYNTH_P and y == 0 and src in ('pv', 'cap') and random.random() < SYNTH_P:
            im, y = synth_defect(im), 1  # VAIPE normals are excluded: their natural score lines must stay 'normal'
            code = 3  # no teacher KD on synthetic samples
        if self.train and NEIGH_P and random.random() < NEIGH_P:
            im = add_neighbors(im, NEIGH_POOL)  # label unchanged; no teacher KD on contaminated PharmaVision samples
            code = 3 if code == 1 else code
        return self.t(im), y, code


def build_student(name, pretrained=True):
    if name == 'efficientnet_b0':
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    elif name == 'mobilenet_v3_large':
        m = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, 2)
    elif name == 'efficientnet_b2':
        m = models.efficientnet_b2(weights=models.EfficientNet_B2_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    elif name == 'convnext_nano':
        import timm
        m = timm.create_model('convnext_nano.in12k_ft_in1k', pretrained=pretrained, num_classes=2)
    elif name == 'convnext_atto':
        import timm
        m = timm.create_model('convnext_atto.d2_in1k', pretrained=pretrained, num_classes=2)
    elif name == 'convnext_femto':
        import timm
        m = timm.create_model('convnext_femto.d1_in1k', pretrained=pretrained, num_classes=2)
    elif name == 'mobilenetv4_conv_small':
        import timm
        m = timm.create_model('mobilenetv4_conv_small.e2400_r224_in1k', pretrained=pretrained, num_classes=2)
    elif name == 'mobilenetv4_conv_medium':
        import timm
        m = timm.create_model('mobilenetv4_conv_medium.e500_r256_in1k', pretrained=pretrained, num_classes=2)
    elif name == 'resnet34d':
        import timm
        m = timm.create_model('resnet34d', pretrained=pretrained, num_classes=2)
    else:
        raise ValueError(name)
    return m


TEACHER_EFFB2 = ROOT / 'model/runs/defect/effb2_aug_nb25_s2_20261125/final.pt'


def build_teacher(dev, kind='v2s'):
    if kind == 'effb2':
        m = build_student('efficientnet_b2', pretrained=False)
        m.load_state_dict(torch.load(TEACHER_EFFB2, map_location='cpu', weights_only=False)['model'])
        return m.to(dev).eval()
    m = models.efficientnet_v2_s(weights=None)
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    m.load_state_dict(torch.load(TEACHER, map_location='cpu', weights_only=False)['model'])
    return m.to(dev).eval()


@torch.inference_mode()
def evaluate(model, loader, dev):
    model.eval()
    tp = fn = fp = tn = vf = vt = 0
    ctp = cfn = cfp = ctn = 0
    for x, y, is_pv in loader:
        pred = (model(x.to(dev)).softmax(1)[:, 1] >= THRESHOLD).cpu()
        for p, t, pv in zip(pred.tolist(), y.tolist(), is_pv.tolist()):
            if pv == 2:
                ctp += p and t; cfn += (not p) and t; cfp += p and (not t); ctn += (not p) and (not t)
            elif pv == 1:
                tp += p and t; fn += (not p) and t; fp += p and (not t); tn += (not p) and (not t)
            else:
                vt += 1; vf += p
    rec = tp / max(1, tp + fn); prec = tp / max(1, tp + fp)
    return {'pv_recall': rec, 'pv_precision': prec, 'pv_false_alarm': fp / max(1, fp + tn),
            'vaipe_fa_rate': vf / max(1, vt), 'vaipe_fa': vf, 'vaipe_n': vt,
            'pv_cm': [[tn, fp], [fn, tp]],
            'cap_cm': [[ctn, cfp], [cfn, ctp]]}


@torch.inference_mode()
def collect_pv(model, loader, dev):
    model.eval(); ps, ys = [], []
    for x, y, src in loader:
        keep = (src == 1)
        if keep.any():
            ps += model(x.to(dev)).softmax(1)[:, 1].cpu()[keep].tolist(); ys += y[keep].tolist()
    return ps, ys


def f2(m):
    r, p = m['pv_recall'], m['pv_precision']
    return 5 * p * r / (4 * p + r) if 4 * p + r else 0.0


def rank(m):  # F2 on PharmaVision (recall-weighted) minus VAIPE false-alarm rate; recall breaks ties
    return (f2(m) - m['vaipe_fa_rate'], m['pv_recall'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--student', required=True, choices=[
        'efficientnet_b0', 'mobilenet_v3_large', 'efficientnet_b2',
        'convnext_nano', 'convnext_atto', 'convnext_femto', 'mobilenetv4_conv_small',
        'mobilenetv4_conv_medium', 'resnet34d',
    ])
    ap.add_argument('--run-name', required=True)
    ap.add_argument('--vaipe', action='store_true')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--patience', type=int, default=10)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--temperature', type=float, default=4.0)
    ap.add_argument('--alpha', type=float, default=0.5, help='KD weight on PharmaVision samples')
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--cv-folds', type=int, default=0, help='>0: k-fold CV on PV train+val, report last epoch')
    ap.add_argument('--final', action='store_true', help='train on all 440 PV (train+val), fixed epochs, save final.pt')
    ap.add_argument('--captured', choices=['none', 'lodo', 'kfold', 'all'], default='none',
                    help='lodo: train on captured drugs except --holdout-drug, evaluate on it; all: train on all captured')
    ap.add_argument('--holdout-drug', default='')
    ap.add_argument('--cap-fold', type=int, default=0, help='kfold: held-out fold 0..4, stratified by drug+condition')
    ap.add_argument('--cap-repeat', type=int, default=4, help='repeat factor of captured samples in train (0 = control)')
    ap.add_argument('--color-aug', action='store_true')
    ap.add_argument('--neighbor-p', type=float, default=0.0)
    ap.add_argument('--synth-p', type=float, default=0.0)
    ap.add_argument('--crop-scale', type=float, default=0.8)
    ap.add_argument('--defect-weight', type=float, default=1.0, help='CE class weight of the defective class')
    ap.add_argument('--cv-fold', type=int, default=0)
    ap.add_argument('--teacher', choices=['v2s', 'effb2'], default='v2s')
    ap.add_argument('--gpu-memory-fraction', type=float, default=0.2)
    a = ap.parse_args()
    global CROP_SCALE, COLOR_AUG, SYNTH_P, NEIGH_P, NEIGH_POOL
    CROP_SCALE, COLOR_AUG, SYNTH_P, NEIGH_P = a.crop_scale, a.color_aug, a.synth_p, a.neighbor_p
    NEIGH_POOL = build_neighbor_pool() if a.neighbor_p else []
    seed_all(a.seed)
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(a.gpu_memory_fraction)
    run = RUNS / a.run_name
    run.mkdir(parents=True)  # refuses to overwrite an existing run
    (run / 'config.json').write_text(json.dumps({**vars(a), 'threshold': THRESHOLD,
                                                  'hard_neg': HARD_NEG, 'test_used': False}, indent=2))
    cap = captured_items() if a.captured != 'none' else []
    if a.captured == 'lodo':
        assert a.holdout_drug in {d for _, _, d in cap}, 'need --holdout-drug'
        cap_tr = [(p, y) for p, y, d in cap if d != a.holdout_drug] * a.cap_repeat
        cap_ev = [(p, y) for p, y, d in cap if d == a.holdout_drug]
    elif a.captured == 'kfold':
        rng_f = random.Random(99); fold = {}
        for key in sorted({(d, y) for _, y, d in cap}):
            grp = sorted(str(p) for p, y, d in cap if (d, y) == key); rng_f.shuffle(grp)
            fold.update({g: i % 5 for i, g in enumerate(grp)})
        cap_tr = [(p, y) for p, y, d in cap if fold[str(p)] != a.cap_fold] * a.cap_repeat
        cap_ev = [(p, y) for p, y, d in cap if fold[str(p)] == a.cap_fold]
    else:
        cap_tr = [(p, y) for p, y, d in cap] * a.cap_repeat
        cap_ev = [(p, y) for p, y, d in cap]
    if a.cv_folds:
        tr_items, ho_items = pv_fold(a.cv_fold, a.cv_folds)
        tr, va = Data(True, a.vaipe, a.size, tr_items), Data(False, a.vaipe, a.size, ho_items)
    elif a.final:  # PV val is merged into training; its metrics below are sanity only (not held out)
        tr = Data(True, a.vaipe, a.size, pv_split(True) + pv_split(False), cap_tr)
        va = Data(False, a.vaipe, a.size, None, cap_ev)
    else:
        tr, va = Data(True, a.vaipe, a.size, None, cap_tr), Data(False, a.vaipe, a.size, None, cap_ev)
    labels = [s[1] for s in tr.s]
    w = {0: 1 / labels.count(0), 1: 1 / labels.count(1)}
    sampler = WeightedRandomSampler([w[l] for l in labels], len(labels), replacement=True,
                                    generator=torch.Generator().manual_seed(a.seed))
    tl = DataLoader(tr, a.batch_size, sampler=sampler, num_workers=4, drop_last=True)
    vl = DataLoader(va, 64, num_workers=2)
    print(f'train={len(tr)} (defective={labels.count(1)}, normal={labels.count(0)}) val={len(va)}', flush=True)
    teacher, student = build_teacher(dev, a.teacher), build_student(a.student).to(dev)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * len(tl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    print('teacher val:', json.dumps(evaluate(teacher, vl, dev)), flush=True)
    cw = torch.tensor([1.0, a.defect_weight], device=dev)
    best = last = None; bad = 0
    for ep in range(a.epochs):
        student.train(); tot = 0.0; t0 = time.time()
        for x, y, is_pv in tl:
            x, y, is_pv = x.to(dev), y.to(dev), (is_pv == 1).to(dev).float()
            with torch.no_grad():
                tlog = teacher(x)
            slog = student(x)
            ce = F.cross_entropy(slog, y, weight=cw)
            T = a.temperature
            kd = F.kl_div(F.log_softmax(slog / T, 1), F.softmax(tlog / T, 1), reduction='none').sum(1) * T * T
            kd = (kd * is_pv).sum() / is_pv.sum().clamp(min=1)
            loss = (1 - a.alpha) * ce + a.alpha * kd if is_pv.any() else ce
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            tot += float(loss.detach())
        m = evaluate(student, vl, dev)
        last = m
        better = best is None or rank(m) > rank(best)
        if better:
            best, bad = m, 0
            if not (a.cv_folds or a.final or a.captured in ('lodo', 'kfold')):
                torch.save({'epoch': ep, 'student': a.student, 'model': student.state_dict(), 'metrics': m,
                            'size': a.size, 'threshold': THRESHOLD}, run / 'best.pt')
        else:
            bad += 1
        rec = {'epoch': ep + 1, 'loss': tot / len(tl), 'sec': round(time.time() - t0, 1), 'improved': better, **m}
        with (run / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
        if bad >= a.patience and not (a.cv_folds or a.final or a.captured in ('lodo', 'kfold')):
            print('early stop', flush=True); break
    if a.final:
        torch.save({'student': a.student, 'model': student.state_dict(), 'metrics': last, 'size': a.size,
                    'threshold': THRESHOLD, 'epochs': a.epochs, 'seed': a.seed, 'vaipe': a.vaipe}, run / 'final.pt')
        print('final:', json.dumps(last), flush=True)
    elif a.cv_folds or a.captured in ('lodo', 'kfold'):  # fixed-epoch protocol: no checkpoint selection on the held-out fold
        ps, ys = collect_pv(student, vl, dev)
        (run / 'final.json').write_text(json.dumps({**last, 'oof_p': ps, 'oof_y': ys}))
        print('final:', json.dumps(last), flush=True)
    else:
        print('best:', json.dumps(best), flush=True)


if __name__ == '__main__':
    main()
