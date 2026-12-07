"""Leave-one-out separability check on the 19 phone pilot photos (diagnostic only).

Labels come from filenames; all photos are one session with unrecorded physical-pill
grouping, so same-pill neighbours inflate scores. This does not measure machine accuracy.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.transforms import functional as TF

ROOT = Path(__file__).resolve().parents[2]
CAP = ROOT / 'data/captured'


def roi(record):
    im = ImageOps.exif_transpose(Image.open(ROOT / record['image_path'])).convert('RGB')
    boxes = [d['bbox'] for d in record['detections']]
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    m = .1 * max(x1 - x0, y1 - y0)
    return im.crop((max(0, x0 - m), max(0, y0 - m), min(im.width, x1 + m), min(im.height, y1 + m))), \
        (x1 - x0) * (y1 - y0) / (im.width * im.height)


def letterbox(im):
    im = ImageOps.contain(im, (224, 224), Image.Resampling.BICUBIC)
    canvas = Image.new('RGB', (224, 224), (124, 116, 104))
    canvas.paste(im, ((224 - im.width) // 2, (224 - im.height) // 2))
    return TF.normalize(TF.to_tensor(canvas), [.485, .456, .406], [.229, .224, .225])


def loo(features, labels):
    sim = features @ features.T
    np.fill_diagonal(sim, -9)
    pred = labels[sim.argmax(1)]
    return pred, sim


def main():
    records = json.loads((CAP / 'pilot-detector-results.json').read_text())['records']
    crops, areas = zip(*[roi(r) for r in records])
    drugs = np.array([r['filename_drug_name'] for r in records])
    cond = np.array([r['filename_condition'] for r in records])
    source = Path.home() / '.cache/torch/hub/facebookresearch_dinov2_main'
    weights = ROOT / 'model/.cache/torch/hub/checkpoints/dinov2_vits14_pretrain.pth'
    model = torch.hub.load(str(source), 'dinov2_vits14', source='local', pretrained=False)
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.eval().cuda()
    with torch.inference_mode():
        z = F.normalize(model(torch.stack([letterbox(c) for c in crops]).cuda()), dim=-1).cpu().numpy()
    pred, sim = loo(z, drugs)
    print('DINOv2 leave-one-out nearest-neighbour drug accuracy: %d/%d' % ((pred == drugs).sum(), len(drugs)))
    for r, c, p, dr in zip(records, cond, pred, drugs):
        if p != dr:
            print('  wrong:', Path(r['image_path']).name, '->', p)
    # nearest same-drug vs nearest other-drug similarity, to see margins
    for i in range(len(z)):
        same = sim[i][(drugs == drugs[i])]; other = sim[i][drugs != drugs[i]]
        print(f"{Path(records[i]['image_path']).stem:24s} same {same.max():.3f} other {other.max():.3f}")
    print('box area fraction of frame: min %.3f median %.3f max %.3f' %
          (min(areas), np.median(areas), max(areas)))


if __name__ == '__main__':
    main()
