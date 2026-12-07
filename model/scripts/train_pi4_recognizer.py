"""Train lai model nhan dien cho goi Pi 4 NCNN tu anh mau tren Web, roi xuat san goi OTA.

Chay boi model/scripts/train_worker.py qua --train-cmd. Doc bien moi truong do worker truyen:
    DATASET_DIR   thu muc da giai nen dataset.zip (dataset_manifest.json + anh theo ma thuoc)
    EXPORT_DIR    thu muc dau ra; MOI tep trong day duoc dong vao goi OTA
    TARGET_VERSION, JOB_ID
    RECOGNIZER    dinov2_small | convnext_femto | convnext_nano (chon tren Web)

Vi du cau hinh worker tren may GPU:
    .venv/bin/python model/scripts/train_worker.py --server-url http://<web>:8000 --api-key <TRAINER_KEY> \
        --train-cmd ".venv/bin/python model/scripts/train_pi4_recognizer.py \
                     --fixed-bundle model/runs/pi4/ncnn-spike/pill-ai-pi4-ncnn/bundle"

Cong thuc train giu nguyen nhu cac model dang co trong goi Pi 4 (doc tu ma nguon, khong viet lai theo tri nho):
- train_captured_small_encoders.py (DINOv2-S) va train_lightweight_encoders_geo.adapt_captured5 (ConvNeXt):
  nap checkpoint VAIPE11 strict, thay CosineClassifier(576 -> so lop), DINOv2-S chi mo 2 block cuoi + norm,
  ConvNeXt mo toan bo; lap moi anh 12 lan, lay mau can bang lop, lat ngang/doc, xoay 180, ColorJitter(.12,.12,.10),
  nhieu hinh hoc N(0, .08); AdamW backbone 2e-5 / head 5e-4, weight decay .01, cosine, label smoothing .05,
  microbatch 8 x tich luy 2, 6 epoch co dinh, lay epoch cuoi.

Khac voi ban goc (de khop voi luc chay tren Pi va co so lieu danh gia that):
- Crop: dung CHINH detector NCNN YOLO11n + ROI cua goi Pi va crop_bounds (le 8%) cho tung hop, dac trung
  hinh hoc tinh bang infer.geometry; ban goc dung YOLOv7 va gop tat ca hop thanh mot vung.
- Tach tap danh gia giu lai theo ANH (khong theo crop) de cac manh cua cung mot anh khong lot sang ca hai tap.
- Danh gia tap giu lai bang model NCNN da xuat, qua dung tien xu ly cua goi Pi (infer.recognition_tensor),
  cham tung crop nhu luc chay that. Ban goc khong co tap danh gia.
- Model xuat ra duoc giu nguyen la model da duoc danh gia (SHA-256 trong evaluation.json khop tep trong goi).
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parents[1]
PI4_NCNN_DIR = ROOT / 'model/deploy/pi4_ncnn'
# pi4_ncnn phai dung truoc de `import infer` lay dung infer.py cua goi NCNN.
for _path in (str(SCRIPT_DIR), str(PI4_NCNN_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import infer  # noqa: E402  (model/deploy/pi4_ncnn/infer.py)
import infer_ncnn  # noqa: E402
import train_mobilenet_vaipe_distillation as b  # noqa: E402

RUNS = ROOT / 'model/runs/recognition'
# Checkpoint VAIPE11 (11 lop) dung lam diem xuat phat, dung nhu ban dang trong goi Pi 4:
# - dinov2_small: train_captured_small_encoders.py dong 153.
# - convnext_*: checkpoint nguon cua captured5_convnext_femto_288_lr1e4_20261203 va
#   rec_v2_convnext_nano_288_cap5_20261204 (train_lightweight_encoders_geo.py, --size 288 --backbone-lr 1e-4).
RECOGNIZER_SPECS = {
    'dinov2_small': dict(
        source=RUNS / 'dinosmall_mobileclip2_vaipe11_20261125/dinov2_small/best.pt',
        family='small_encoder_geo',
        image_size=336,
    ),
    'convnext_femto': dict(
        source=RUNS / 'convnext_femto_288_lr1e4_vaipe11_20261203/convnext_femto/best.pt',
        family='lightweight_encoder_geo',
        image_size=288,
    ),
    'convnext_nano': dict(
        source=RUNS / 'rec_v2_convnext_nano_288_vaipe11_20261204/convnext_nano/best.pt',
        family='lightweight_encoder_geo',
        image_size=288,
    ),
}
# Cac tep co dinh lay tu goi NCNN hien tai (khong train lai).
FIXED_FILES = {
    'detector': 'detector_yolo11n',
    'defect': 'defect_effnet_b2',
}
EPOCHS = 6
REPEATS = 12
BATCH_SIZE = 8
ACCUMULATE = 2
BACKBONE_LR = 2e-5
HEAD_LR = 5e-4
WEIGHT_DECAY = .01
LABEL_SMOOTHING = .05
GEO_JITTER = .08
MIN_IMAGES_PER_CLASS = 3


def log(message: str) -> None:
    print(f'[TRAIN] {message}', flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------------------------
# 1. Doc dataset tu Web va cat crop bang detector cua goi Pi
# --------------------------------------------------------------------------------------------

def read_dataset(dataset_dir: Path) -> tuple[list[str], list[dict]]:
    """Tra ve (classes, images). Nhan lop giong train_worker: recognition_label, neu trong thi ma thuoc."""
    manifest = json.loads((dataset_dir / 'dataset_manifest.json').read_text(encoding='utf-8'))
    classes: list[str] = []
    images: list[dict] = []
    root = dataset_dir.resolve()
    for entry in manifest.get('images', []):
        label = str(entry.get('recognition_label') or '').strip() or str(entry.get('target_code') or '').strip()
        if not label:
            raise RuntimeError(f'Anh {entry.get("file")!r} khong co nhan lop (recognition_label/target_code)')
        path = (dataset_dir / str(entry['file'])).resolve()
        if root not in path.parents or not path.is_file():
            raise RuntimeError(f'Anh trong dataset_manifest.json khong hop le: {entry.get("file")!r}')
        if label not in classes:
            classes.append(label)
        images.append(dict(label=label, path=path, file=str(entry['file'])))
    if len(classes) < 2:
        raise RuntimeError(f'Can it nhat 2 lop thuoc de train nhan dien, hien co {len(classes)}: {classes}')
    return classes, images


def load_rgb(path: Path) -> Image.Image:
    # Giong infer.main / Predictor: xoay theo EXIF roi chuyen RGB.
    with Image.open(path) as raw:
        return ImageOps.exif_transpose(raw).convert('RGB')


def detect_crops(images: list[dict], fixed_bundle: Path, runtime_config: dict, crop_dir: Path) -> list[dict]:
    """Chay detector NCNN cua goi Pi tren tung anh; moi hop -> 1 crop (le 8%) + 6 dac trung hinh hoc."""
    infer_ncnn.use_ncnn()
    # Giu detector da nap giua cac anh (giong infer.Predictor).
    cache = infer.SessionCache(int(runtime_config['threads']))
    crop_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for index, item in enumerate(images):
        image = load_rgb(item['path'])
        rgb = np.asarray(image)
        detections, _sources, _baseline, _roi, _timing = infer.detect_yolo11n(
            rgb,
            fixed_bundle,
            int(runtime_config['threads']),
            float(runtime_config['confidence']),
            float(runtime_config['nms_iou']),
            bool(runtime_config['refine_roi']),
            cache=cache,
            roi_max_regions=int(runtime_config['roi_max_regions']),
        )
        item['detections'] = len(detections)
        for box_index, det in enumerate(detections):
            try:
                bounds = infer.crop_bounds(tuple(float(v) for v in det[:4]), image.size)
            except ValueError:
                continue
            crop = image.crop(bounds)
            crop_path = crop_dir / f'{index:05d}_{box_index:02d}.png'
            crop.save(crop_path)
            rows.append(dict(
                label=item['label'], image_index=index, image_file=item['file'], crop_path=crop_path,
                bounds=[int(v) for v in bounds], image_size=list(image.size), score=float(det[4]),
                geometry=infer.geometry(bounds, image.size).astype(np.float32),
            ))
    cache.close()
    return rows


def split_by_image(images: list[dict], classes: list[str], holdout_fraction: float, seed: int) -> set[int]:
    """Chon anh giu lai de danh gia: moi lop it nhat 1 anh, tach theo anh chu khong theo crop."""
    rng = random.Random(seed)
    holdout: set[int] = set()
    for label in classes:
        usable = [i for i, item in enumerate(images) if item['label'] == label and item.get('detections', 0) > 0]
        if len(usable) < MIN_IMAGES_PER_CLASS:
            raise RuntimeError(
                f'Lop "{label}" chi co {len(usable)} anh phat hien duoc vien thuoc; can it nhat '
                f'{MIN_IMAGES_PER_CLASS} anh (vua train vua danh gia). Hay tai them anh mau tren Web.'
            )
        rng.shuffle(usable)
        count = max(1, int(round(len(usable) * holdout_fraction)))
        count = min(count, len(usable) - 2)  # giu lai it nhat 2 anh de train
        holdout.update(usable[:count])
    return holdout


# --------------------------------------------------------------------------------------------
# 2. Model va train (cong thuc giu nguyen nhu ban trong goi Pi 4)
# --------------------------------------------------------------------------------------------

def build_model(name: str, source_state: dict, num_classes: int) -> nn.Module:
    spec = RECOGNIZER_SPECS[name]
    if spec['family'] == 'small_encoder_geo':
        from train_small_encoders_geo import SmallEncoderGeo

        # train_captured_small_encoders.adapt_model
        model = SmallEncoderGeo(name, 11, pretrained=False)
        model.load_state_dict(source_state['model'], strict=True)
        model.classifier = b.architecture.CosineClassifier(576, num_classes)
        model.backbone.requires_grad_(False)
        for block in model.backbone.blocks[-2:]:
            block.requires_grad_(True)
        model.backbone.norm.requires_grad_(True)
        return model
    from train_lightweight_encoders_geo import LightweightEncoderGeo

    # train_lightweight_encoders_geo.adapt_model (ConvNeXt: khong dong bang backbone)
    model = LightweightEncoderGeo(name, 11, pretrained=False, image_size=spec['image_size'])
    model.load_state_dict(source_state['model'], strict=True)
    model.classifier = b.architecture.CosineClassifier(576, num_classes)
    return model


def train_transform(size: int, train: bool) -> transforms.Compose:
    # DINOv2-S (CapturedDataset) va ConvNeXt (CapturedLightweightDataset) cung dung bicubic + chuan hoa ImageNet.
    tfm = [transforms.Lambda(b.architecture.pad_to_square),
           transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC)]
    if train:
        tfm.extend([transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(180),
                    transforms.ColorJitter(brightness=.12, contrast=.12, saturation=.10)])
    tfm.extend([transforms.ToTensor(), transforms.Normalize([.485, .456, .406], [.229, .224, .225])])
    return transforms.Compose(tfm)


class CropDataset(Dataset):
    def __init__(self, rows, classes, mean, std, size, train=False, repeats=1):
        self.rows = rows
        self.classes = classes
        self.mean = mean
        self.std = std
        self.train = train
        self.repeats = repeats
        self.transform = train_transform(size, train)

    def __len__(self):
        return len(self.rows) * self.repeats

    def __getitem__(self, index):
        row = self.rows[index % len(self.rows)]
        with Image.open(row['crop_path']) as raw:
            image = self.transform(raw.convert('RGB'))
        geo = (row['geometry'] - self.mean) / self.std
        if self.train:
            geo = geo + np.random.normal(0, GEO_JITTER, 6).astype(np.float32)
        return image, torch.from_numpy(geo.astype(np.float32)), self.classes.index(row['label'])


def train_model(model, rows, classes, mean, std, size, epochs, seed, device, workers, out_dir) -> list[dict]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model.to(device)
    counts = {c: sum(r['label'] == c for r in rows) for c in classes}
    if not all(counts.values()):
        raise RuntimeError(f'Co lop khong co crop nao de train: {counts}')
    ds = CropDataset(rows, classes, mean, std, size, train=True, repeats=REPEATS)
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    heads = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': BACKBONE_LR}, {'params': heads, 'lr': HEAD_LR}],
                                  weight_decay=WEIGHT_DECAY)
    steps = (len(ds) + BATCH_SIZE * ACCUMULATE - 1) // (BATCH_SIZE * ACCUMULATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps)
    history = []
    for epoch in range(epochs):
        start = time.perf_counter()
        model.train()
        # BatchNorm cua phan backbone bi dong bang giu che do eval (train_captured_small_encoders).
        for module in model.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in module.parameters()):
                module.eval()
        sampler = WeightedRandomSampler([1 / counts[r['label']] for r in rows] * REPEATS, len(ds), replacement=True,
                                        generator=torch.Generator().manual_seed(seed + epoch))
        data = DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=workers,
                          pin_memory=device.type == 'cuda')
        optimizer.zero_grad(set_to_none=True)
        total = 0.
        correct = samples = 0
        for step, (x, g, y) in enumerate(data):
            x, g, y = x.to(device), g.to(device), y.to(device)
            group_start = (step // ACCUMULATE) * ACCUMULATE
            group_samples = min(BATCH_SIZE * ACCUMULATE, len(ds) - group_start * BATCH_SIZE)
            with b.autocast(device):
                z = model(x, g)
            loss = F.cross_entropy(z.float(), y, label_smoothing=LABEL_SMOOTHING)
            (loss * (len(y) / group_samples)).backward()
            if (step + 1) % ACCUMULATE == 0 or step + 1 == len(data):
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(y)
            correct += int((z.argmax(1) == y).sum())
            samples += len(y)
        record = dict(epoch=epoch + 1, loss=total / samples, augmented_train_accuracy=correct / samples,
                      seconds=time.perf_counter() - start)
        history.append(record)
        (out_dir / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        log(f'epoch {epoch + 1}/{epochs} loss={record["loss"]:.4f} acc_aug={record["augmented_train_accuracy"]:.3f} '
            f'({record["seconds"]:.1f}s)')
    return history


# --------------------------------------------------------------------------------------------
# 3. Xuat NCNN, doi chieu voi PyTorch va danh gia tren tap giu lai
# --------------------------------------------------------------------------------------------

@contextlib.contextmanager
def working_directory(path: Path):
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def public_path(path: Path) -> str:
    """Duong dan ghi vao goi (di len web va xuong Pi): tuong doi theo repo, ngoai repo chi ghi ten,
    khong de lo thu muc ca nhan cua may GPU."""
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if ROOT in path.parents else path.name


def export_ncnn(model: nn.Module, size: int, work_dir: Path) -> tuple[Path, Path]:
    """Giong model/deploy/pi4_ncnn/convert.py: pnnx.export tren PyTorch FP32, CPU."""
    import pnnx

    work_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().float().eval()
    inputs = (torch.rand(1, 3, size, size), torch.rand(1, 6))
    with working_directory(work_dir):
        pnnx.export(model, str(work_dir / 'model.pt'), inputs, fp16=False)
    param, weights = work_dir / 'model.ncnn.param', work_dir / 'model.ncnn.bin'
    if not param.is_file() or not weights.is_file():
        raise RuntimeError(f'pnnx khong tao ra model.ncnn.param/.bin trong {work_dir}')
    return param, weights


def runtime_inputs(row: dict, spec: dict, mean: np.ndarray, std: np.ndarray) -> dict:
    """Tensor dau vao y het luc chay tren Pi (infer.predict -> recognition_feeds)."""
    with Image.open(row['crop_path']) as raw:
        crop = raw.convert('RGB')
    image = infer.recognition_tensor(crop, spec['size'], spec['interpolation'], spec['normalize'])
    geometry = ((row['geometry'] - mean) / std).astype(np.float32)[None]
    return {'image': image, 'geometry': geometry}


def metrics_for(labels: list[int], preds: list[int], classes: list[str]) -> dict:
    result = b.classification_metrics(labels, preds, classes)
    result['per_class_f1'] = {name: float(stats['f1']) for name, stats in result['per_class'].items()}
    result['per_class_support'] = {name: int(stats['support']) for name, stats in result['per_class'].items()}
    return result


def softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


# --------------------------------------------------------------------------------------------
# 4. Ghi EXPORT_DIR (moi tep o day vao goi OTA)
# --------------------------------------------------------------------------------------------

def copy_fixed_components(fixed_bundle: Path, export_dir: Path) -> dict:
    import ncnn

    fixed: dict[str, dict] = {}
    for component, stem in FIXED_FILES.items():
        param, weights = fixed_bundle / f'{stem}.ncnn.param', fixed_bundle / f'{stem}.ncnn.bin'
        for path in (param, weights):
            if not path.is_file():
                raise RuntimeError(f'Thieu tep co dinh {path.name} trong {fixed_bundle}')
        net = ncnn.Net()
        net.opt.use_vulkan_compute = False
        loadable = not (net.load_param(str(param)) or net.load_model(str(weights)))
        del net
        shutil.copy2(param, export_dir / param.name)
        shutil.copy2(weights, export_dir / weights.name)
        fixed[component] = dict(
            file=weights.name,
            sha256=sha256_file(export_dir / weights.name),
            param_file=param.name,
            param_sha256=sha256_file(export_dir / param.name),
            compatible=loadable,
            note=('Tep co dinh lay tu goi NCNN hien tai, khong phu thuoc danh sach lop; NCNN nap duoc.'
                  if loadable else 'NCNN khong nap duoc tep co dinh.'),
            source=public_path(fixed_bundle),
        )
    return fixed


def build_metadata(fixed_metadata: dict, name: str, classes: list[str], mean, std, size: int,
                   recognition_name: str, provenance: dict, export_dir: Path) -> dict:
    metadata = json.loads(json.dumps(fixed_metadata))
    metadata.update(
        recognition_name=recognition_name,
        classes=classes,
        geo_mean=[float(v) for v in mean],
        geo_std=[float(v) for v in std],
        recognition_input=[1, 3, size, size],
        recognizers={name: dict(
            # infer.py xin ten .onnx; NcnnSession nap <ten>.ncnn.param/.bin canh do.
            file=infer.RECOGNIZERS[name]['file'],
            image_size=size,
            classes=classes,
            **provenance,
        )},
        defect_models={k: v for k, v in (fixed_metadata.get('defect_models') or {}).items() if k == 'effnet_b2'},
        notes=('Closed-set prediction only; no actuator authorization. Recognizer retrained from Web sample '
               'images by train_pi4_recognizer.py; detector and defect copied unchanged.'),
    )
    metadata['sha256'] = {
        path.name: sha256_file(path)
        for path in sorted(export_dir.iterdir())
        if path.is_file() and path.name.endswith(('.ncnn.param', '.ncnn.bin'))
    }
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fixed-bundle', type=Path, required=True,
                        help='Bundle NCNN hien tai (co detector_yolo11n, defect_effnet_b2, metadata.json)')
    parser.add_argument('--dataset-dir', type=Path, default=os.environ.get('DATASET_DIR'))
    parser.add_argument('--export-dir', type=Path, default=os.environ.get('EXPORT_DIR'))
    parser.add_argument('--work-dir', type=Path, default=None, help='Mac dinh: <thu muc cha cua DATASET_DIR>/train_work')
    parser.add_argument('--recognizer', default=os.environ.get('RECOGNIZER', 'dinov2_small'), choices=sorted(RECOGNIZER_SPECS))
    parser.add_argument('--version', default=os.environ.get('TARGET_VERSION', 'dev'))
    parser.add_argument('--job-id', default=os.environ.get('JOB_ID', 'local'))
    parser.add_argument('--source-checkpoint', type=Path, default=None, help='Doi checkpoint VAIPE11 nguon (mac dinh theo model)')
    parser.add_argument('--runtime-config', type=Path, default=PI4_NCNN_DIR / 'runtime-config.json')
    parser.add_argument('--epochs', type=int, default=EPOCHS, help='Mac dinh 6 nhu cong thuc goc; chi giam khi thu nhanh')
    parser.add_argument('--holdout-fraction', type=float, default=.2)
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--parity-atol', type=float, default=1e-3, help='Lech xac suat toi da NCNN vs PyTorch')
    parser.add_argument('--gpu-memory-fraction', type=float, default=None)
    args = parser.parse_args(argv)
    if args.dataset_dir is None or args.export_dir is None:
        parser.error('Can DATASET_DIR va EXPORT_DIR (bien moi truong hoac --dataset-dir/--export-dir)')

    started = time.perf_counter()
    dataset_dir, export_dir, fixed_bundle = args.dataset_dir.resolve(), args.export_dir.resolve(), args.fixed_bundle.resolve()
    work_dir = (args.work_dir or dataset_dir.parent / 'train_work').resolve()
    if work_dir == export_dir or export_dir in work_dir.parents:
        parser.error('work-dir khong duoc nam trong EXPORT_DIR (moi tep trong EXPORT_DIR se bi dong goi)')
    export_dir.mkdir(parents=True, exist_ok=True)
    if any(export_dir.iterdir()):
        parser.error(f'EXPORT_DIR phai trong: {export_dir}')
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    name = args.recognizer
    spec = RECOGNIZER_SPECS[name]
    runtime_spec = infer.RECOGNIZERS[name]
    size = int(spec['image_size'])
    if int(runtime_spec['size']) != size:
        raise RuntimeError(f'Kich thuoc anh {name} khong khop goi Pi: {runtime_spec["size"]} != {size}')
    runtime_config = {**infer.DEFAULT_CONFIG, **json.loads(args.runtime_config.read_text(encoding='utf-8'))}
    fixed_metadata = json.loads((fixed_bundle / 'metadata.json').read_text(encoding='utf-8'))
    if fixed_metadata.get('format_version') != 1:
        raise RuntimeError('metadata.json cua fixed bundle khong phai format_version 1')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type == 'cuda' and args.gpu_memory_fraction:
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    log(f'job={args.job_id} version={args.version} recognizer={name} device={device}')

    # 1. Dataset -> crop bang detector cua goi Pi
    classes, images = read_dataset(dataset_dir)
    log(f'{len(images)} anh, {len(classes)} lop: {classes}')
    rows = detect_crops(images, fixed_bundle, runtime_config, work_dir / 'crops')
    no_detection = [item['file'] for item in images if item.get('detections', 0) == 0]
    if no_detection:
        log(f'{len(no_detection)} anh khong phat hien duoc vien nao, bo qua: {no_detection[:10]}')
    holdout_images = split_by_image(images, classes, args.holdout_fraction, args.seed)
    train_rows = [r for r in rows if r['image_index'] not in holdout_images]
    eval_rows = [r for r in rows if r['image_index'] in holdout_images]
    per_class = {c: dict(images=sum(i['label'] == c for i in images),
                         train_crops=sum(r['label'] == c for r in train_rows),
                         eval_crops=sum(r['label'] == c for r in eval_rows)) for c in classes}
    log(f'crop train={len(train_rows)} eval={len(eval_rows)} theo lop: {json.dumps(per_class, ensure_ascii=False)}')

    # 2. Train tu checkpoint VAIPE11
    source_path = (args.source_checkpoint or spec['source']).resolve()
    if not source_path.is_file():
        raise RuntimeError(f'Khong tim thay checkpoint nguon {source_path}')
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    if len(source['classes']) != 11:
        raise RuntimeError(f'Checkpoint nguon phai la VAIPE11 (11 lop), nhan {len(source["classes"])}')
    if int(source.get('image_size') or size) != size:
        raise RuntimeError(f'Checkpoint nguon co image_size {source.get("image_size")} khac {size}')
    mean = np.asarray(source['geo_mean'], np.float32)
    std = np.maximum(np.asarray(source['geo_std'], np.float32), 1e-5)
    model = build_model(name, source, len(classes))
    source_info = dict(source_checkpoint=public_path(source_path),
                       source_sha256=sha256_file(source_path), source_epoch=source.get('epoch'),
                       source_validation_macro_f1=(source.get('validation') or {}).get('macro_f1'))
    del source
    gc.collect()
    history = train_model(model, train_rows, classes, mean, std, size, args.epochs, args.seed, device,
                          args.workers, work_dir)
    torch.save(dict(model=model.state_dict(), encoder=name, image_size=size, classes=classes, geo_mean=mean,
                    geo_std=std, epoch=args.epochs, selection=f'fixed_epoch{args.epochs}', **source_info),
               work_dir / 'final.pt')

    # 3. Xuat NCNN va doi chieu voi PyTorch tren cung tensor cua runtime
    model = model.cpu().float().eval()
    param, weights = export_ncnn(model, size, work_dir / 'ncnn')
    rec_stem = Path(runtime_spec['file']).stem  # recognition_<name>
    shutil.copy2(param, export_dir / f'{rec_stem}.ncnn.param')
    shutil.copy2(weights, export_dir / f'{rec_stem}.ncnn.bin')
    session = infer_ncnn.NcnnSession(export_dir / runtime_spec['file'], int(runtime_config['threads']))
    check_rows = eval_rows + train_rows[:max(0, 32 - len(eval_rows))]
    eval_preds: list[int] = []
    eval_labels: list[int] = []
    max_prob_diff = 0.
    top1_mismatch = 0
    reference_case = None
    with torch.inference_mode():
        for index, row in enumerate(check_rows):
            feed = runtime_inputs(row, runtime_spec, mean, std)
            ncnn_logits = session.run(feed)
            torch_logits = model(torch.from_numpy(feed['image']), torch.from_numpy(feed['geometry'])).numpy()
            max_prob_diff = max(max_prob_diff, float(np.abs(softmax(ncnn_logits) - softmax(torch_logits)).max()))
            top1_mismatch += int(ncnn_logits.argmax() != torch_logits.argmax())
            if index < len(eval_rows):
                eval_preds.append(int(ncnn_logits.argmax()))
                eval_labels.append(classes.index(row['label']))
                if reference_case is None:
                    reference_case = (feed, torch_logits.astype(np.float32), float(np.abs(ncnn_logits - torch_logits).max()))
    del session
    log(f'doi chieu NCNN/PyTorch tren {len(check_rows)} crop: lech xac suat max={max_prob_diff:.2e}, '
        f'khac top-1={top1_mismatch}')
    if top1_mismatch or max_prob_diff > args.parity_atol:
        raise RuntimeError(f'NCNN lech PyTorch qua nguong (lech={max_prob_diff:.2e}, khac top-1={top1_mismatch})')
    metrics = metrics_for(eval_labels, eval_preds, classes)
    log(f'tap giu lai (NCNN, tung crop): accuracy={metrics["accuracy"]:.4f} macro_f1={metrics["macro_f1"]:.4f} '
        f'per_class={json.dumps(metrics["per_class_f1"], ensure_ascii=False)}')

    # 4. Ghi EXPORT_DIR
    fixed_components = copy_fixed_components(fixed_bundle, export_dir)
    smoke_dir = export_dir / 'smoke'
    smoke_dir.mkdir()
    assert reference_case is not None
    feed, reference_logits, observed_diff = reference_case
    np.save(smoke_dir / 'recognition_image.npy', feed['image'].astype(np.float32))
    np.save(smoke_dir / 'recognition_geometry.npy', feed['geometry'].astype(np.float32))
    np.save(smoke_dir / 'recognition_expected.npy', reference_logits)
    rec_weights = f'{rec_stem}.ncnn.bin'
    smoke_tests = [dict(
        runtime='ncnn',
        model=rec_weights,
        input='smoke/recognition_image.npy',
        extra_inputs=['smoke/recognition_geometry.npy'],
        expected_output='smoke/recognition_expected.npy',
        # Logit cosine (thang ~20); nguong rong hon nhieu lech FP32 do duoc nhung van bat duoc sai trong so.
        atol=max(0.05, 10 * observed_diff),
        expected_shape=[1, len(classes)],
        expected_class_index=int(reference_logits.argmax()),
    )]
    (export_dir / 'smoke_tests.json').write_text(json.dumps(smoke_tests, indent=2) + '\n')

    rec_sha = sha256_file(export_dir / rec_weights)
    recognition_name = f'web-job{args.job_id}-v{args.version}'
    provenance = dict(**source_info, epochs=args.epochs, selection=f'fixed_epoch{args.epochs}',
                      train_script='model/scripts/train_pi4_recognizer.py',
                      preprocessing=f'pad to square, bicubic {size}, ImageNet normalize')
    metadata = build_metadata(fixed_metadata, name, classes, mean, std, size, recognition_name, provenance, export_dir)
    (export_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + '\n')
    runtime_out = json.loads(args.runtime_config.read_text(encoding='utf-8'))
    runtime_out.update(recognizer=name, defect_model='effnet_b2', detector='yolo11n')
    (export_dir / 'runtime-config.json').write_text(json.dumps(runtime_out, indent=2) + '\n')
    (export_dir / 'config.json').write_text(json.dumps(dict(
        runtime='ncnn',
        package='model/deploy/pi4_ncnn',
        recognition=dict(recognizer=name, file=rec_weights, class_names=classes, image_size=size),
        detector=dict(file=f'{FIXED_FILES["detector"]}.ncnn.bin'),
        defect=dict(file=f'{FIXED_FILES["defect"]}.ncnn.bin', threshold=metadata.get('defect_threshold')),
    ), indent=2, ensure_ascii=False) + '\n')

    eval_hashes = sorted(sha256_file(images[i]['path']) for i in holdout_images)
    evaluation = dict(
        dataset_id=f'web-holdout-job{args.job_id}',
        dataset_fingerprint=hashlib.sha256('\n'.join(eval_hashes).encode()).hexdigest(),
        sample_count=len(eval_rows),
        evaluated_classes=classes,
        # dataset.zip chua anh cua MOI mau chuan, nen moi lan train deu hoc lai va danh gia ca lop cu.
        includes_previous_classes=True,
        recognition=dict(
            accuracy=metrics['accuracy'],
            macro_f1=metrics['macro_f1'],
            per_class_f1=metrics['per_class_f1'],
            per_class_support=metrics['per_class_support'],
            confusion_matrix=metrics['confusion_matrix'],
            model_file=rec_weights,
            model_sha256=rec_sha,
            recognizer=name,
            runtime='ncnn',
            protocol=('Anh giu lai (tach theo anh, khong dung de train); moi hop detector NCNN cua goi Pi la 1 mau; '
                      'tien xu ly infer.recognition_tensor; model NCNN da xuat.'),
        ),
        parity=dict(crops=len(check_rows), max_probability_diff=max_prob_diff, top1_mismatch=top1_mismatch),
        fixed_components=fixed_components,
        verifier=dict(status='not_included'),
        training=dict(classes=classes, per_class=per_class, images=len(images), images_without_detection=no_detection,
                      holdout_images=len(holdout_images), history=history, **provenance),
    )
    (export_dir / 'evaluation.json').write_text(json.dumps(evaluation, indent=2, ensure_ascii=False) + '\n')
    log(f'xong sau {time.perf_counter() - started:.0f}s: {sorted(p.name for p in export_dir.rglob("*") if p.is_file())}')
    print(f'Train {name} v{args.version}: accuracy={metrics["accuracy"]:.4f}, macro_f1={metrics["macro_f1"]:.4f} '
          f'tren {len(eval_rows)} crop giu lai ({len(holdout_images)} anh).', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
