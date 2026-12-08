"""50-class VAIPE retrain of the 3 Pi 4 recognizer scenarios using the SAME training code as the Pi 4 package.

dinov2_small      -> train_small_encoders_geo.train      (20 ep, batch 8 x accum 4, 4 fixed augmentation views)
convnext_nano 288 -> train_lightweight_encoders_geo.train_vaipe11 (20 ep, batch 16 x accum 2, lr 1e-4)
convnext_femto 336-> same, size 336
Only the data (yolov7_50class CSVs, 50 classes, geometry stats from the 50-class train split) differs.
Best epoch by validation Macro F1; test evaluated once afterwards. Then cascade + ONNX CPU timing.
"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort, torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_mobilenet_vaipe_distillation as b
import train_lightweight_encoders_geo as tle
import train_small_encoders_geo as small
from compare_recognizers_50class import metrics, softmax, cascade

DATA = b.ROOT / 'data/processed/vaipe/recognition/yolov7_50class'


def load_splits():
    classes = [int(c) for c in json.loads((DATA / 'export-report.json').read_text())['selected_classes']]
    splits = {}
    for s in ('train', 'validation', 'test'):
        with (DATA / f'{s}.csv').open(newline='') as f:
            splits[s] = [r for r in csv.DictReader(f) if int(r['class_id']) in classes]
    b.audit_groups(splits)
    raw = np.stack([b.architecture.extract_geo_features(r) for r in splits['train']])
    return classes, splits, raw.mean(0).astype(np.float32), np.maximum(raw.std(0), 1e-5).astype(np.float32)


def bench(model, size, onnx):
    m = model.cpu().eval(); img, geo = torch.randn(1, 3, size, size), torch.randn(1, 6)
    torch.onnx.export(m, (img, geo), str(onnx), input_names=['image', 'geometry'], output_names=['logits'], opset_version=17, dynamo=False)
    o = ort.SessionOptions(); o.intra_op_num_threads = 4; o.inter_op_num_threads = 1
    s = ort.InferenceSession(str(onnx), o, providers=['CPUExecutionProvider']); f = {'image': img.numpy(), 'geometry': geo.numpy()}
    for _ in range(5): s.run(None, f)
    t = []
    for _ in range(30):
        a = time.perf_counter(); s.run(None, f); t.append((time.perf_counter() - a) * 1000)
    return float(np.median(t)), onnx.stat().st_size / 2**20


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args(); a.out.mkdir(parents=True)
    classes, splits, mean, std = load_splits(); n = len(classes)
    dev = torch.device('cuda'); torch.set_num_threads(4)
    results, logits = {}, {}
    plan = [('dinov2_small', 'small', 336), ('convnext_nano_288', 'convnext_nano', 288), ('convnext_femto_336', 'convnext_femto', 336)]
    for name, enc, size in plan:
        args = argparse.Namespace(seed=20261125, workers=a.workers, teacher_batch=4, output=a.out / name, epochs=20, size=size,
                                  kd_alpha=0.0, backbone_lr=1e-4)
        if enc == 'small':
            args.batch_size, args.accumulate = 8, 4; args.output = a.out
            small.train('dinov2_small', splits, classes, mean, std, args, dev)
            d = args.output / 'dinov2_small'; state = torch.load(d / 'best.pt', map_location='cpu', weights_only=False)
            model = small.SmallEncoderGeo('dinov2_small', n).to(dev); model.load_state_dict(state['model'])
            mk = lambda rows: small.EncoderViews(rows, classes, mean, std, encoder='dinov2_small')
        else:
            args.batch_size, args.accumulate = 16, 2
            tle.train_vaipe11(enc, splits, classes, mean, std, args, dev)
            d = args.output / enc; state = torch.load(d / 'best.pt', map_location='cpu', weights_only=False)
            model = tle.LightweightEncoderGeo(enc, n, image_size=size).to(dev); model.load_state_dict(state['model'])
            mk = lambda rows, size=size: tle.LightweightViews(rows, classes, mean, std, size=size)
        args.batch_size = 16
        zv, yv = b.outputs(model, mk(splits['validation']), args, dev); zt, yt = b.outputs(model, mk(splits['test']), args, dev)
        yv, yt = np.array(yv), np.array(yt); logits[name] = dict(val=zv, val_y=yv, test=zt, test_y=yt)
        ms, mib = bench(model, size, a.out / f'{name}.onnx')
        results[name] = dict(epoch=state['epoch'], ort_ms=ms, onnx_mib=mib, params=sum(p.numel() for p in model.parameters()),
                             val=metrics(zv, yv, n), test=metrics(zt, yt, n))
        np.savez(a.out / f'{name}_logits.npz', **logits[name]); del model; torch.cuda.empty_cache()
        (a.out / 'results.json').write_text(json.dumps(results, indent=1))
    results['cascade'] = cascade(logits['convnext_femto_336'], logits['dinov2_small'], [0.90, 0.95, 0.98], n,
                                 results['convnext_femto_336']['ort_ms'], results['dinov2_small']['ort_ms'])
    (a.out / 'results.json').write_text(json.dumps(results, indent=1)); print('DONE', flush=True)


if __name__ == '__main__':
    main()
