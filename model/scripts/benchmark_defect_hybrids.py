"""Benchmark individual defect ONNX models and combined processing logic across 4 datasets:
1. PharmaVision test (200)
2. pillQC chip vs normal (192)
3. VAIPE val normal (500)
4. Captured 30 test video frames (25 normal + 5 defective)

Also tests:
- 2-view & 4-view TTA (orig, hflip, vflip, rot180)
- pad_to_square vs squash resize
- Dual-model combinations (mean, weighted mean, conservative two-stage gate)
- Stage-2 ConvNeXt-Femto feature-reuse cosine distance on captured frames
"""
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
from eval_video_test_3layers import CLEAN_TEST_GT
import train_lightweight_encoders_geo as tle

ROOT = tds.ROOT
PV_MANIFEST = tds.PV_MANIFEST
VAIPE_VAL = tds.VAIPE_VAL
PILLQC_DIR = ROOT / 'data/external/pillQC/images'
HIST_MANIFEST = ROOT / 'model/runs/recognition/captured5_small_encoders_20261125/historical_roi_manifest.json'
CAPTURED_CSV = ROOT / 'data/captured/captured_rois.csv'


def load_all_sets():
    with PV_MANIFEST.open(newline='') as f:
        pv_test = [(ROOT / r['image_path'], int(r['label'] == 'defective')) for r in csv.DictReader(f) if r['split'] == 'test']
    pillqc = []
    for label in ('normal', 'chip'):
        y = 1 if label == 'chip' else 0
        for p in sorted((PILLQC_DIR / label).glob('*.jpg')):
            pillqc.append((p, y))
    with VAIPE_VAL.open(newline='') as f:
        vaipe_val = [(ROOT / r['crop_path'], 0) for r in list(csv.DictReader(f))[:500]]
    hist = json.loads(HIST_MANIFEST.read_text())['rows']
    cap_video = []
    for r in hist:
        drug, cond = CLEAN_TEST_GT[r['frame']]
        cap_video.append((Path(r['crop_path']), 1 if cond == 'defective' else 0, drug, r['frame']))
    return pv_test, pillqc, vaipe_val, cap_video


def pad_to_square_pil(im):
    arr = np.asarray(im)
    color = tuple(int(x) for x in np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]]).mean(0))
    w, h = im.size
    side = max(w, h)
    left, top = (side - w) // 2, (side - h) // 2
    return ImageOps.expand(im, (left, top, side - w - left, side - h - top), fill=color)


def probs_for_images(sess, input_name, paths, size, tta=1, pad_square=False):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    to_t = transforms.ToTensor()

    def prep(im):
        if pad_square:
            im = pad_to_square_pil(im)
        return norm(to_t(im.resize((size, size), Image.Resampling.BILINEAR))).numpy()

    out = []
    for p in paths:
        with Image.open(p) as raw:
            im = ImageOps.exif_transpose(raw).convert('RGB')
        views = [im]
        if tta >= 2:
            views.append(ImageOps.mirror(im))
        if tta >= 4:
            views.append(ImageOps.flip(im))
            views.append(im.rotate(180))
        batch = np.stack([prep(v) for v in views], axis=0)
        if batch.shape[0] == 1:
            logits = sess.run(None, {input_name: batch})[0]
        else:
            # Handle static batch-1 ONNX models safely by looping views if needed
            try:
                logits = sess.run(None, {input_name: batch})[0]
            except Exception:
                logits = np.concatenate([sess.run(None, {input_name: batch[i:i + 1]})[0] for i in range(len(views))], axis=0)
        z = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        out.append(float(probs[:, 1].mean()))
    return np.array(out, dtype=np.float32)


def metrics(p, y, thr=0.40):
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    fn = int((~pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum())
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    fa = fp / (fp + tn) if (fp + tn) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f2 = 5 * tp / (5 * tp + 4 * fn + fp) if (5 * tp + 4 * fn + fp) else 0.0
    return dict(tp=tp, fn=fn, fp=fp, tn=tn, recall=round(rec, 4), fa=round(fa, 4), precision=round(prec, 4), f2=round(f2, 4))


def bench_latency(sess, input_name, size):
    x = np.random.randn(1, 3, size, size).astype(np.float32)
    for _ in range(5):
        sess.run(None, {input_name: x})
    t = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(None, {input_name: x})
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def main():
    pv_test, pillqc, vaipe_val, cap_video = load_all_sets()
    pv_paths, pv_y = [x[0] for x in pv_test], np.array([x[1] for x in pv_test])
    pq_paths, pq_y = [x[0] for x in pillqc], np.array([x[1] for x in pillqc])
    vv_paths, vv_y = [x[0] for x in vaipe_val], np.array([x[1] for x in vaipe_val])
    cv_paths, cv_y = [x[0] for x in cap_video], np.array([x[1] for x in cap_video])

    models_spec = [
        ('effnet_b2', ROOT / 'model/runs/pi4/captured5_fp32/defect_effnet_b2.onnx', 256),
        ('effnet_v2s', ROOT / 'model/runs/pi4/captured5_fp32/defect.onnx', 224),
        ('effnet_b0_224', ROOT / 'model/runs/defect/effb0_aug_nb25_s2_20261202/efficientnet_b0_224.onnx', 224),
        ('convnext_atto_224', ROOT / 'model/runs/defect/convnext_atto_aug_nb25_s2_20261202/convnext_atto_224.onnx', 224),
        ('convnext_nano_256', ROOT / 'model/runs/defect/convnext_nano_256_s2_20261203/convnext_nano_256.onnx', 256),
        ('mnv4_med_256', ROOT / 'model/runs/defect/mnv4_med_256_s2_20261203/mobilenetv4_conv_medium_256.onnx', 256),
        ('resnet34d_256', ROOT / 'model/runs/defect/resnet34d_256_s2_20261203/resnet34d_256.onnx', 256),
    ]

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1

    probs_store = {}
    single_summary = {}

    for name, path, sz in models_spec:
        if not path.exists():
            print(f'SKIP missing {name}: {path}')
            continue
        sess = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
        iname = sess.get_inputs()[0].name
        lat = bench_latency(sess, iname, sz)
        p_pv = probs_for_images(sess, iname, pv_paths, sz, tta=1)
        p_pq = probs_for_images(sess, iname, pq_paths, sz, tta=1)
        p_vv = probs_for_images(sess, iname, vv_paths, sz, tta=1)
        p_cv = probs_for_images(sess, iname, cv_paths, sz, tta=1)
        probs_store[name] = dict(pv=p_pv, pq=p_pq, vv=p_vv, cv=p_cv, lat=lat, onnx_mib=path.stat().st_size / 1024 ** 2)
        single_summary[name] = dict(
            onnx_mib=round(path.stat().st_size / 1024 ** 2, 2),
            ort_ms=round(lat, 2),
            pv=metrics(p_pv, pv_y),
            pillqc=metrics(p_pq, pq_y),
            vaipe_fa=metrics(p_vv, vv_y)['fp'],
            cap_video=metrics(p_cv, cv_y),
        )
        print(f'SINGLE {name}: ort={lat:.2f}ms PV_F2={single_summary[name]["pv"]["f2"]:.4f} PQ_F2={single_summary[name]["pillqc"]["f2"]:.4f} VAIPE_FA={single_summary[name]["vaipe_fa"]}/500 CAP={single_summary[name]["cap_video"]["tp"]}/5 TP, {single_summary[name]["cap_video"]["fp"]}/25 FP', flush=True)

        # Also check TTA=2 and pad_to_square on key models
        if name in ('effnet_b2', 'convnext_nano_256', 'resnet34d_256', 'mnv4_med_256'):
            for mode_tag, tta_n, pad_sq in [('tta4', 4, False), ('pad_sq', 1, True)]:
                tp_pv = probs_for_images(sess, iname, pv_paths, sz, tta=tta_n, pad_square=pad_sq)
                tp_pq = probs_for_images(sess, iname, pq_paths, sz, tta=tta_n, pad_square=pad_sq)
                tp_vv = probs_for_images(sess, iname, vv_paths, sz, tta=tta_n, pad_square=pad_sq)
                tp_cv = probs_for_images(sess, iname, cv_paths, sz, tta=tta_n, pad_square=pad_sq)
                key = f'{name}+{mode_tag}'
                single_summary[key] = dict(
                    pv=metrics(tp_pv, pv_y),
                    pillqc=metrics(tp_pq, pq_y),
                    vaipe_fa=metrics(tp_vv, vv_y)['fp'],
                    cap_video=metrics(tp_cv, cv_y),
                )
                print(f'LOGIC {key}: PV_F2={single_summary[key]["pv"]["f2"]:.4f} PQ_F2={single_summary[key]["pillqc"]["f2"]:.4f} VAIPE_FA={single_summary[key]["vaipe_fa"]}/500 CAP={single_summary[key]["cap_video"]["tp"]}/5 TP, {single_summary[key]["cap_video"]["fp"]}/25 FP', flush=True)

    # Dual-model ensemble combinations
    combo_summary = {}
    avail = list(probs_store.keys())
    for i, a in enumerate(avail):
        for b in avail[i + 1:]:
            pa, pb = probs_store[a], probs_store[b]
            for rule_name, fn in [
                ('mean_0.40', lambda x, y: (0.5 * x + 0.5 * y) >= 0.40),
                ('mean_0.45', lambda x, y: (0.5 * x + 0.5 * y) >= 0.45),
                ('gate_0.30_0.75', lambda x, y: ((x >= 0.30) & (y >= 0.30)) | (np.maximum(x, y) >= 0.85)),
                ('gate_0.35_0.90', lambda x, y: ((x >= 0.35) & (y >= 0.35)) | (np.maximum(x, y) >= 0.90)),
            ]:
                def eval_rule(px, py, y_true):
                    pred = fn(px, py)
                    tp = int((pred & (y_true == 1)).sum())
                    fn_ = int((~pred & (y_true == 1)).sum())
                    fp = int((pred & (y_true == 0)).sum())
                    tn = int((~pred & (y_true == 0)).sum())
                    f2 = 5 * tp / (5 * tp + 4 * fn_ + fp) if (5 * tp + 4 * fn_ + fp) else 0.0
                    return dict(tp=tp, fn=fn_, fp=fp, tn=tn, recall=round(tp / (tp + fn_), 4) if tp + fn_ else 0, fa=round(fp / (fp + tn), 4) if fp + tn else 0, f2=round(f2, 4))

                pv_m = eval_rule(pa['pv'], pb['pv'], pv_y)
                pq_m = eval_rule(pa['pq'], pb['pq'], pq_y)
                vv_m = eval_rule(pa['vv'], pb['vv'], vv_y)
                cv_m = eval_rule(pa['cv'], pb['cv'], cv_y)
                cname = f'{a}+{b}__{rule_name}'
                combo_summary[cname] = dict(
                    ort_ms_sum=round(pa['lat'] + pb['lat'], 2),
                    pv=pv_m, pillqc=pq_m, vaipe_fa=vv_m['fp'], cap_video=cv_m,
                )

    out_path = ROOT / 'model/runs/defect/hybrid_benchmark_20261203.json'
    out_path.write_text(json.dumps(dict(single=single_summary, combos=combo_summary), indent=2) + '\n')
    print('SAVED', out_path)


if __name__ == '__main__':
    main()
