"""Train 3 recognizer candidates on VAIPE 50 classes and evaluate single models + cascade.

Candidates (same splits as train_recognition_50class.py, no test leakage: best epoch is
chosen on validation Macro F1, test is evaluated once at the end):
  1. dinov2_small      (336 px, last 6 blocks unfrozen, CLS+mean+max pooling + geometry)
  2. convnext_nano_288 (288 px + geometry)
  3. convnext_femto_336 (336 px + geometry) -> used as stage 1 of the cascade
Cascade: convnext_femto_336 -> dinov2_small, call stage 2 when max_prob < gate (mean of probs).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
from train_recognition_50class import DATA_DIR, VAIPE50Dataset, load_50_classes  # noqa: E402
import train_lightweight_encoders_geo as tle  # noqa: E402
from torchvision import transforms  # noqa: E402
from train_recognition_dinov2_scale_v3 import pad_to_square  # noqa: E402

SPECS = {
    'dinov2_small': dict(encoder='dinov2_small_224', size=336, backbone_lr=3e-5),
    'convnext_nano_288': dict(encoder='convnext_nano', size=288, backbone_lr=1e-4),
    'convnext_femto_336': dict(encoder='convnext_femto', size=336, backbone_lr=1e-4),
}


class DS(VAIPE50Dataset):
    """VAIPE50Dataset with configurable input size (letterbox + bicubic)."""

    def __init__(self, split, classes, size, geo_mean=None, geo_std=None):
        super().__init__(split, classes, 'dinov2', geo_mean, geo_std)
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        base = [transforms.Lambda(pad_to_square),
                transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC)]
        aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
               transforms.RandomRotation(15),
               transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08)] if split == 'train' else []
        self.transform = transforms.Compose(base + aug + [transforms.ToTensor(), norm])


def metrics(logits, labels, n_cls):
    pred = logits.argmax(1)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for t, p in zip(labels, pred):
        cm[t, p] += 1
    tp = np.diag(cm).astype(float)
    prec = np.divide(tp, cm.sum(0), out=np.zeros(n_cls), where=cm.sum(0) > 0)
    rec = np.divide(tp, cm.sum(1), out=np.zeros(n_cls), where=cm.sum(1) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(n_cls), where=(prec + rec) > 0)
    top5 = np.argsort(-logits, 1)[:, :5]
    return dict(acc=float(tp.sum() / cm.sum()), macro_f1=float(f1.mean()),
                top5=float(np.mean([l in t for l, t in zip(labels, top5)])),
                errors=int(cm.sum() - tp.sum()), n=int(cm.sum()),
                f1_ge_99=int((f1 >= 0.99).sum()))


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    zs, ys = [], []
    for x, g, y in loader:
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            z = model(x.to(device), g.to(device))
        zs.append(z.float().cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(zs), np.concatenate(ys)


def train_one(name, classes, args, device, out):
    spec = SPECS[name]
    size = spec['size']
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    tr = DS('train', classes, size)
    va = DS('validation', classes, size, tr.geo_mean, tr.geo_std)
    te = DS('test', classes, size, tr.geo_mean, tr.geo_std)
    model = tle.LightweightEncoderGeo(spec['encoder'], len(classes), pretrained=True, image_size=size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    from collections import Counter
    counts = Counter(int(r['class_id']) for r in tr.rows)
    sw = [(1.0 / counts[int(r['class_id'])]) ** 0.45 for r in tr.rows]
    lw = torch.tensor([(max(counts.values()) / counts[c]) ** 0.30 for c in classes], dtype=torch.float32, device=device)
    mk = lambda ds, **kw: DataLoader(ds, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True, **kw)
    tl = mk(tr, sampler=WeightedRandomSampler(sw, len(tr), replacement=True))
    vl, el = mk(va, shuffle=False), mk(te, shuffle=False)
    bb = [p for p in model.backbone.parameters() if p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith('backbone.')]
    opt = torch.optim.AdamW([{'params': bb, 'lr': spec['backbone_lr']}, {'params': head, 'lr': 3e-4}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * len(tl))
    best, hist = -1.0, []
    for ep in range(args.epochs):
        t0 = time.time(); model.train(); tot = 0.0
        for x, g, y in tl:
            x, g, y = x.to(device, non_blocking=True), g.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = model(x, g)
            loss = F.cross_entropy(z.float(), y, weight=lw, label_smoothing=0.05)
            loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(y)
        z, y = predict(model, vl, device)
        m = metrics(z, y, len(classes))
        hist.append(dict(epoch=ep + 1, loss=tot / len(tr), **m))
        if m['macro_f1'] > best:
            best = m['macro_f1']
            torch.save(dict(model=model.state_dict(), classes=classes, geo_mean=tr.geo_mean, geo_std=tr.geo_std,
                            image_size=size, encoder=spec['encoder'], epoch=ep + 1), out / f'{name}.pt')
        print(f"{name} {ep+1:02}/{args.epochs} loss={tot/len(tr):.4f} val_acc={m['acc']:.4%} F1={m['macro_f1']:.4%} {time.time()-t0:.0f}s"
              + (' BEST' if m['macro_f1'] >= best else ''), flush=True)
    state = torch.load(out / f'{name}.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    zv, yv = predict(model, vl, device)
    zt, yt = predict(model, el, device)
    np.savez(out / f'{name}_logits.npz', val=zv, val_y=yv, test=zt, test_y=yt)
    (out / f'{name}_history.json').write_text(json.dumps(hist, indent=1))
    # ONNX + CPU benchmark (batch 1, 4 threads)
    mc = model.cpu().eval()
    img, geo = torch.randn(1, 3, size, size), torch.randn(1, 6)
    onnx = out / f'{name}.onnx'
    torch.onnx.export(mc, (img, geo), str(onnx), input_names=['image', 'geometry'], output_names=['logits'],
                      opset_version=17, dynamo=False)
    o = ort.SessionOptions(); o.intra_op_num_threads = 4; o.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx), o, providers=['CPUExecutionProvider'])
    feed = {'image': img.numpy(), 'geometry': geo.numpy()}
    for _ in range(5): sess.run(None, feed)
    ts = []
    for _ in range(30):
        t0 = time.perf_counter(); sess.run(None, feed); ts.append((time.perf_counter() - t0) * 1000)
    del model, mc, opt
    torch.cuda.empty_cache()
    return dict(name=name, params=n_params, onnx_mib=onnx.stat().st_size / 2**20, ort_ms=float(np.median(ts)),
                epoch=state['epoch'], val=metrics(zv, yv, len(classes)), test=metrics(zt, yt, len(classes)))


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def cascade(stage1, stage2, gates, n_cls, ms1, ms2):
    res = []
    for gate in gates:
        row = dict(gate=gate)
        for split in ('val', 'test'):
            p1, p2 = softmax(stage1[split]), softmax(stage2[split])
            y = stage1[split + '_y']
            call = p1.max(1) < gate
            for mode in ('mean', 'replace'):
                p = p1.copy()
                p[call] = (p1[call] + p2[call]) / 2 if mode == 'mean' else p2[call]
                row[f'{split}_{mode}'] = metrics(np.log(p + 1e-9), y, n_cls)
            row[f'{split}_call_rate'] = float(call.mean())
        row['ms_avg'] = ms1 + row['test_call_rate'] * ms2
        res.append(row)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--seed', type=int, default=20261208)
    ap.add_argument('--names', nargs='+', default=list(SPECS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')
    classes = load_50_classes()
    results = {}
    for n in args.names:
        results[n] = train_one(n, classes, args, device, args.out)
        (args.out / 'results.json').write_text(json.dumps(results, indent=1))
    if 'convnext_femto_336' in results and 'dinov2_small' in results:
        s1 = dict(np.load(args.out / 'convnext_femto_336_logits.npz'))
        s2 = dict(np.load(args.out / 'dinov2_small_logits.npz'))
        results['cascade'] = cascade(s1, s2, [0.90, 0.95, 0.98], len(classes),
                                     results['convnext_femto_336']['ort_ms'], results['dinov2_small']['ort_ms'])
        (args.out / 'results.json').write_text(json.dumps(results, indent=1))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
