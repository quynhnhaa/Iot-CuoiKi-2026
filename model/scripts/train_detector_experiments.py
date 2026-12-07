"""Train and evaluate detector candidates (yolov8n, yolo12n, yolo11n_800) on VAIPE,
then benchmark 1-pass and +ROI counting on multipill + VAIPE test + PC ORT CPU latency.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageOps
from pycocotools.coco import COCO
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model'))
sys.path.insert(0, str(ROOT / 'model/scripts'))
sys.path.insert(0, str(ROOT / 'model/deploy/pi4'))

import run_nano_pill_suite as suite_mod
from compare_pill_detectors_coco import evaluate as coco_evaluate
from calibrate_pill_counting import CONFIDENCES, select_configuration
from evaluate_multipill_counts import folder_count, count_metrics
from src.common.counting_dust import filter_dust
import infer as pi4_infer

SUITE = ROOT / 'model/runs/detector/detector_experiments_20261204'

EXPERIMENTS = {
    'yolo11n_800': dict(weights=str(ROOT / 'model/runs/detector/nano_pill_comparison_20261125/yolo11n/weights/best.pt'), imgsz=800, batch=16, epochs=20, lr0=0.0005),
    'yolov8n_640': dict(weights=str(ROOT / 'model/checkpoints/yolov8n.pt'), imgsz=640, batch=16, epochs=30, lr0=0.001),
    'yolo12n_640': dict(weights=str(ROOT / 'model/checkpoints/yolo12n.pt'), imgsz=640, batch=16, epochs=30, lr0=0.001),
}


def train_exp(tag, spec, epochs=None, workers=4):
    run = SUITE / tag
    best = run / 'weights/best.pt'
    if (run / 'training_done.json').exists() and best.exists():
        return best
    weights = Path(spec['weights'])
    sz = spec['imgsz']
    ep = int(epochs or spec['epochs'])
    device = 0 if torch.cuda.is_available() else 'cpu'
    model = YOLO(str(weights))
    model.train(
        data=str(suite_mod.DATA),
        project=str(SUITE),
        name=tag,
        exist_ok=True,
        epochs=ep,
        imgsz=sz,
        batch=spec['batch'],
        workers=workers,
        seed=20261125,
        optimizer='AdamW',
        lr0=spec['lr0'],
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        deterministic=True,
        amp=True,
        patience=0,
        cache=False,
        save=True,
        save_period=-1,
        plots=False,
        verbose=False,
        nms=True,
        close_mosaic=min(10, max(0, ep // 3)),
        device=device,
    )
    suite_mod.write_json(run / 'training_done.json', dict(tag=tag, imgsz=sz, epochs=ep, best=str(best)))
    return best


def eval_vaipe(tag, spec, run):
    if (run / 'evaluation_done.json').exists():
        return json.loads((run / 'evaluation_done.json').read_text())
    sz = spec['imgsz']
    device = 0 if torch.cuda.is_available() else 'cpu'
    model = YOLO(str(run / 'weights/best.pt'))

    def run_split(split):
        part = 'val' if split == 'validation' else 'test'
        gt_path = ROOT / f'data/processed/vaipe/dino_coco/annotations/instances_{part}2017.json'
        gt = json.loads(gt_path.read_text())
        folder = ROOT / f'data/processed/vaipe/dino_coco/{part}2017'
        by_name = {Path(r['file_name']).name: r['id'] for r in gt['images']}
        raw = []
        for res in model.predict(source=str(folder), imgsz=sz, batch=8, conf=0.001, iou=0.45, max_det=300, nms=True, verbose=False, stream=True, save=False, device=device):
            iid = by_name[Path(res.path).name]
            for xyxy, sc in zip(res.boxes.xyxy.cpu().tolist(), res.boxes.conf.cpu().tolist()):
                x0, y0, x1, y1 = xyxy
                raw.append(dict(image_id=iid, category_id=0, bbox=[x0, y0, x1 - x0, y1 - y0], score=sc))
        return gt, raw

    gt_val, raw_val = run_split('validation')
    grid = [dict(split='validation', confidence=c, nms_iou=0.45, **suite_mod.count_report(gt_val, raw_val, c)['summary']) for c in CONFIDENCES]
    chosen = select_configuration(grid)
    selected = chosen['confidence']

    gt_test, raw_test = run_split('test')
    pred_path = run / 'test_predictions.json'
    pred_path.write_text(json.dumps(raw_test))
    rep_025 = suite_mod.count_report(gt_test, raw_test, 0.25)['summary']
    rep_sel = suite_mod.count_report(gt_test, raw_test, selected)['summary']
    coco = COCO(str(ROOT / 'data/processed/vaipe/dino_coco/annotations/instances_test2017.json'))
    coco_m = coco_evaluate(coco, tag, pred_path, {})

    out = dict(
        tag=tag,
        imgsz=sz,
        selected_confidence=selected,
        test_count_025=rep_025,
        test_count_selected=rep_sel,
        coco=coco_m,
    )
    suite_mod.write_json(run / 'evaluation_done.json', out)
    return out


def export_and_bench_onnx(tag, spec, run):
    sz = spec['imgsz']
    best_pt = run / 'weights/best.pt'
    onnx_path = run / 'weights/best.onnx'
    if not onnx_path.exists():
        m = YOLO(str(best_pt))
        exported = Path(m.export(format='onnx', imgsz=sz, batch=1, opset=17, dynamic=False, simplify=False, device='cpu'))
        assert exported == onnx_path

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name
    x_dummy = np.random.randn(1, 3, sz, sz).astype(np.float32)
    for _ in range(5):
        sess.run(None, {iname: x_dummy})
    times = []
    for _ in range(25):
        t0 = time.perf_counter()
        sess.run(None, {iname: x_dummy})
        times.append((time.perf_counter() - t0) * 1000)

    # Evaluate ONNX on 14 multipill images (both 1-pass and +ROI) using exact letterbox+decoder
    imgs = sorted(Path(ROOT / 'data/captured/multipill').rglob('*.JPG'))

    def letterbox_tensor(rgb, size):
        h, w = rgb.shape[:2]
        ratio = min(size / h, size / w)
        new_w, new_h = round(w * ratio), round(h * ratio)
        dw, dh = (size - new_w) / 2, (size - new_h) / 2
        resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR) if (new_w, new_h) != (w, h) else rgb
        padded = cv2.copyMakeBorder(resized, round(dh - 0.1), round(dh + 0.1), round(dw - 0.1), round(dw + 0.1), cv2.BORDER_CONSTANT, value=(114, 114, 114))
        return np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0, ratio, (dw, dh)

    def run_onnx_on_rgb(rgb, conf=0.25, iou=0.45):
        tensor, ratio, pad = letterbox_tensor(rgb, sz)
        out = sess.run(None, {iname: tensor})[0]
        raw = pi4_infer.decode_yolo11(out, conf, iou)
        if len(raw):
            raw[:, :4] = pi4_infer.restore_boxes(raw[:, :4], ratio, pad, (rgb.shape[1], rgb.shape[0]))
            raw = raw[(raw[:, 2] > raw[:, 0]) & (raw[:, 3] > raw[:, 1])]
        return raw

    mp_results = {}
    for refine in (False, True):
        records = []
        roi_calls = 0
        det_ms = []
        for path in imgs:
            gt = folder_count(path.parent.name)
            with Image.open(path) as raw_im:
                rgb = np.asarray(ImageOps.exif_transpose(raw_im).convert('RGB'))
            t0 = time.perf_counter()
            if not refine:
                dets = run_onnx_on_rgb(rgb, 0.25, 0.45)
                c = len(dets)
            else:
                h, w = rgb.shape[:2]
                cands = run_onnx_on_rgb(rgb, 0.05, 0.45)
                strong = [dict(bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)], score=float(sc), source='detector')
                          for x0, y0, x1, y1, sc in cands if sc >= 0.25]
                weak = [dict(bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)], score=float(sc))
                        for x0, y0, x1, y1, sc in cands if 0.05 <= sc < 0.25]

                def detect_crop(box):
                    l, t, r, b = box
                    sub = run_onnx_on_rgb(rgb[t:b, l:r], 0.25, 0.45)
                    return [dict(bbox=[float(x0), float(y0), float(x1 - x0), float(y1 - y0)], score=float(sc))
                            for x0, y0, x1, y1, sc in sub]

                ref = pi4_infer.refine_count(strong, weak, (w, h), detect_crop, max_regions=3)
                roi_calls += ref['roi_calls']
                c = len(ref['detections'])
            det_ms.append((time.perf_counter() - t0) * 1000)
            records.append(dict(gt_count=gt, pred_count=c, image=path.name))
        mp_results['with_roi' if refine else 'one_pass'] = dict(
            **count_metrics(records),
            roi_calls=roi_calls,
            median_ms=round(float(np.median(det_ms)), 2),
            max_ms=round(float(np.max(det_ms)), 2),
            misses=[r for r in records if r['gt_count'] != r['pred_count']],
        )

    info = dict(
        onnx_mib=round(onnx_path.stat().st_size / 1024 ** 2, 2),
        ort_cpu_median_ms=round(float(np.median(times)), 2),
        multipill=mp_results,
    )
    suite_mod.write_json(run / 'onnx_multipill_bench.json', info)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=None)
    ap.add_argument('--tags', nargs='+', default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    args = ap.parse_args()
    SUITE.mkdir(parents=True, exist_ok=True)
    summary = {}
    for tag in args.tags:
        spec = EXPERIMENTS[tag]
        print(f'=== DETECTOR {tag} ===', flush=True)
        train_exp(tag, spec, epochs=args.epochs)
        run = SUITE / tag
        ev = eval_vaipe(tag, spec, run)
        ox = export_and_bench_onnx(tag, spec, run)
        summary[tag] = dict(vaipe=ev, onnx=ox)
        print(json.dumps(summary[tag], indent=2), flush=True)
    suite_mod.write_json(SUITE / 'summary.json', summary)


if __name__ == '__main__':
    main()
