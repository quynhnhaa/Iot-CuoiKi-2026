"""Export defect student checkpoints to ONNX FP32 and evaluate on PharmaVision test, pillQC, VAIPE val, and PC CPU ORT latency."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageOps
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_defect_student as tds

ROOT = tds.ROOT
PV_MANIFEST = tds.PV_MANIFEST
VAIPE_VAL = tds.VAIPE_VAL
PILLQC_DIR = ROOT / 'data/external/pillQC/images'
THR = 0.40


def make_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def eval_probs(sess, rows, tf, path_key='image_path'):
    probs = []
    for i in range(0, len(rows), 32):
        batch = []
        for r in rows[i:i + 32]:
            with Image.open(ROOT / r[path_key]) as raw:
                batch.append(tf(ImageOps.exif_transpose(raw).convert('RGB')))
        x = torch.stack(batch).numpy()
        logits = sess.run(['logits'], {'image': x})[0]
        p = torch.from_numpy(logits).softmax(1)[:, 1].numpy()
        probs.extend(p.tolist())
    return np.array(probs, dtype=np.float32)


def binary_metrics(p, y):
    pred = p >= THR
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fa = fp / (fp + tn) if (fp + tn) else 0.0
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if (5 * tp + 4 * fn + fp) else 0.0
    return dict(
        n=int(len(y)),
        cm_normal_defective=[[tn, fp], [fn, tp]],
        defect_recall=rec,
        normal_false_alarm=fa,
        precision=prec,
        f2=f2,
    )


def load_eval_sets():
    with PV_MANIFEST.open(newline='') as f:
        pv_test = [r for r in csv.DictReader(f) if r['split'] == 'test']
    pillqc = []
    for label in ('normal', 'chip'):
        for p in sorted((PILLQC_DIR / label).glob('*.jpg')):
            pillqc.append({'image_path': str(p.relative_to(ROOT)), 'label': label})
    with VAIPE_VAL.open(newline='') as f:
        vaipe_val = list(csv.DictReader(f))[:500]
    return pv_test, pillqc, vaipe_val


def evaluate_run(run_dir, pv_test, pillqc, vaipe_val, threads=4):
    cfg = json.loads((run_dir / 'config.json').read_text())
    arch = cfg['student']
    size = int(cfg['size'])
    ckpt_path = run_dir / 'final.pt'
    if not ckpt_path.exists():
        ckpt_path = run_dir / 'best.pt'
    state = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    model = tds.build_student(arch, pretrained=False).eval()
    model.load_state_dict(state['model'], strict=True)
    params = sum(p.numel() for p in model.parameters())

    x_dummy = torch.randn(1, 3, size, size)
    with torch.no_grad():
        pt_out = model(x_dummy).numpy()
    onnx_path = run_dir / f'{arch}_{size}.onnx'
    torch.onnx.export(
        model,
        x_dummy,
        str(onnx_path),
        input_names=['image'],
        output_names=['logits'],
        dynamic_axes={'image': {0: 'batch'}, 'logits': {0: 'batch'}},
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])
    ort_out = sess.run(['logits'], {'image': x_dummy.numpy()})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))

    for _ in range(5):
        sess.run(['logits'], {'image': x_dummy.numpy()})
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(['logits'], {'image': x_dummy.numpy()})
        times.append((time.perf_counter() - t0) * 1000)

    tf = make_transform(size)
    pv_p = eval_probs(sess, pv_test, tf)
    pv_y = np.array([int(r['label'] == 'defective') for r in pv_test])
    pq_p = eval_probs(sess, pillqc, tf)
    pq_y = np.array([int(r['label'] == 'chip') for r in pillqc])
    vv_p = eval_probs(sess, vaipe_val, tf, path_key='crop_path')
    vv_fa = int((vv_p >= THR).sum())

    res = dict(
        run=run_dir.name,
        student=arch,
        image_size=size,
        parameters=params,
        onnx_mib=onnx_path.stat().st_size / 1024 ** 2,
        onnx_max_abs_diff=max_diff,
        ort_cpu_median_ms=float(np.median(times)),
        ort_cpu_mean_ms=float(np.mean(times)),
        threshold=THR,
        pharmavision_test=binary_metrics(pv_p, pv_y),
        pillqc_chip_vs_normal=binary_metrics(pq_p, pq_y),
        vaipe_val_500_fa_count=vv_fa,
        vaipe_val_500_fa_rate=vv_fa / len(vaipe_val),
    )
    (run_dir / 'eval_summary.json').write_text(json.dumps(res, indent=2) + '\n')
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    pv_test, pillqc, vaipe_val = load_eval_sets()
    results = {}
    for name in args.runs:
        run_dir = tds.RUNS / name
        results[name] = evaluate_run(run_dir, pv_test, pillqc, vaipe_val)
        print(json.dumps(results[name], indent=2), flush=True)
    args.output.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
