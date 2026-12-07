"""One-shot test of the locked MobileNetV3-L defect ONNX on PharmaVision test and pillQC (chip vs normal).

Nothing is tuned here: model, threshold (0.40) and preprocessing were fixed before opening these sets.
Refuses to overwrite an existing result directory.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np, onnxruntime as ort, torch
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / 'model/runs/defect/mobilenet_v3_large_final_pv440_vaipe_captured_20261125'
ONNX = RUN / 'defect_mobilenetv3l_224.onnx'
OUT = ROOT / 'model/reports/defect-student-test-20261125'
PV = ROOT / 'data/processed/pharmavision/manifest.csv'
PILLQC = ROOT / 'data/external/pillQC/images'
THR = 0.40
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def run(sess, rows):
    out = []
    for i in range(0, len(rows), 32):
        x = torch.stack([tf(ImageOps.exif_transpose(Image.open(ROOT / r['image_path'])).convert('RGB')) for r in rows[i:i + 32]])
        out += list(torch.from_numpy(sess.run(None, {'input': x.numpy()})[0]).softmax(1)[:, 1].numpy())
    return np.array(out)


def metrics(p, y):
    pred = p >= THR
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    fp, tn = int((pred & (y == 0)).sum()), int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0
    return {'confusion_rows_normal_defective': [[tn, fp], [fn, tp]], 'defect_recall': tp / (tp + fn),
            'normal_false_alarm': fp / (fp + tn), 'precision': prec,
            'f2': 5 * tp / (5 * tp + 4 * fn + fp) if 5 * tp + 4 * fn + fp else 0}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    sess = ort.InferenceSession(str(ONNX), providers=['CPUExecutionProvider'])
    allpv = list(csv.DictReader(PV.open(newline='')))
    test = [r for r in allpv if r['split'] == 'test']
    train_hashes = {r['sha256'] for r in allpv if r['split'] != 'test'}
    assert len(test) == 200 and not [r for r in test if r['sha256'] in train_hashes], 'test overlaps train'
    y = np.array([int(r['label'] == 'defective') for r in test]); p = run(sess, test)
    res = {'onnx_sha256': sha(ONNX), 'threshold': THR, 'pharmavision_test': {'n': 200, **metrics(p, y)}}
    prow = []
    for label in ('normal', 'chip'):
        for f in sorted((PILLQC / label).glob('*.jpg')):
            prow.append({'image_path': str(f.relative_to(ROOT)), 'src': label})
    assert len(prow) == 149 + 43
    pv_hashes = {r['sha256'] for r in allpv}
    assert not [r for r in prow if sha(ROOT / r['image_path']) in pv_hashes]
    py = np.array([int(r['src'] == 'chip') for r in prow]); pp = run(sess, prow)
    res['pillqc_chip_vs_normal'] = {'n': len(prow), **metrics(pp, py)}
    (OUT / 'summary.json').write_text(json.dumps(res, indent=2))
    with (OUT / 'predictions.csv').open('w', newline='') as f:
        w = csv.writer(f); w.writerow(['set', 'image_path', 'true', 'p_defective'])
        for r, yy, pr in zip(test, y, p): w.writerow(['pharmavision_test', r['image_path'], yy, f'{pr:.4f}'])
        for r, yy, pr in zip(prow, py, pp): w.writerow(['pillqc', r['image_path'], yy, f'{pr:.4f}'])
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
