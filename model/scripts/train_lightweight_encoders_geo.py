"""Lightweight timm encoders + 6D geometry on VAIPE11, then captured5 adaptation + ONNX benchmark."""
import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import timm
import torch
from PIL import Image
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

import train_mobilenet_vaipe_distillation as b

CLASSES_CAPTURED5 = ['0.pracetam800', '1.haxium40', '2.betahistin24at', '3.neuropyl800', "modom's"]
HIST_MANIFEST = b.ROOT / 'model/runs/recognition/captured5_small_encoders_20261125/historical_roi_manifest.json'

ENCODER_SPECS = {
    'convnext_femto': dict(timm_name='convnext_femto.d1_in1k', size=224),
    'convnext_nano': dict(timm_name='convnext_nano.in12k_ft_in1k', size=288),
    'mobilenetv4_hybrid_medium': dict(timm_name='mobilenetv4_hybrid_medium.e500_r224_in1k', size=224),
    'efficientformerv2_s1': dict(timm_name='efficientformerv2_s1.snap_dist_in1k', size=224),
    'dinov2_small_224': dict(timm_name='vit_small_patch14_dinov2.lvd142m', size=224, is_dino=True),
}


class LightweightViews(b.Views):
    def __init__(self, *args, size=224, **kw):
        super().__init__(*args, student=True, student_size=size, **kw)


class LightweightEncoderGeo(nn.Module):
    def __init__(self, encoder, num_classes, pretrained=False, image_size=None):
        super().__init__()
        if encoder not in ENCODER_SPECS:
            raise ValueError(f'Unknown encoder: {encoder}')
        self.encoder = encoder
        spec = ENCODER_SPECS[encoder]
        sz = int(image_size or spec['size'])
        cache = str(b.ROOT / 'model/runs/pretrained_cache')
        create_kw = dict(pretrained=pretrained, num_classes=0, cache_dir=cache)
        if spec.get('is_dino'):
            create_kw['img_size'] = sz
        self.backbone = timm.create_model(spec['timm_name'], **create_kw)
        if spec.get('is_dino'):
            self.backbone.requires_grad_(False)
            for block in self.backbone.blocks[-6:]:
                block.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
            width = 384 * 3
        else:
            was_training = self.backbone.training
            self.backbone.eval()
            with torch.no_grad():
                width = int(self.backbone(torch.zeros(1, 3, sz, sz)).shape[1])
            self.backbone.train(was_training)
        self.is_dino = bool(spec.get('is_dino'))
        self.vis_proj = nn.Sequential(nn.Linear(width, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.2))
        self.geo_proj = nn.Sequential(
            nn.Linear(6, 64), nn.LayerNorm(64), nn.GELU(),
            nn.Linear(64, 64), nn.LayerNorm(64), nn.GELU(),
        )
        self.fusion_norm = nn.LayerNorm(576)
        self.dropout = nn.Dropout(0.25)
        self.classifier = b.architecture.CosineClassifier(576, num_classes)

    def forward(self, image, geometry):
        if self.is_dino:
            tokens = self.backbone.forward_features(image)
            patches = tokens[:, self.backbone.num_prefix_tokens:]
            visual = torch.cat([tokens[:, 0], patches.mean(1), patches.amax(1)], dim=1)
        else:
            visual = self.backbone(image)
        fused = torch.cat([self.vis_proj(visual), self.geo_proj(geometry)], dim=1)
        return self.classifier(self.dropout(self.fusion_norm(fused)))


class CapturedLightweightDataset(Dataset):
    def __init__(self, rows, mean, std, size=224, train=False, repeats=1):
        self.rows = rows
        self.mean = mean
        self.std = std
        self.train = train
        self.repeats = repeats
        self.student = True
        tfm = [
            transforms.Lambda(b.architecture.pad_to_square),
            transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BICUBIC),
        ]
        if train:
            tfm.extend([
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(180),
                transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
            ])
        tfm.extend([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        self.transform = transforms.Compose(tfm)

    def __len__(self):
        return len(self.rows) * self.repeats

    def __getitem__(self, index):
        row = self.rows[index % len(self.rows)]
        with Image.open(b.ROOT / row['crop_path']) as raw:
            image = self.transform(raw.convert('RGB'))
        geo = (b.architecture.extract_geo_features(row) - self.mean) / self.std
        if self.train:
            geo = geo + np.random.normal(0, 0.08, 6).astype(np.float32)
        return image, torch.from_numpy(geo.astype(np.float32)), CLASSES_CAPTURED5.index(row['drug_name']), torch.zeros(5)


def adapt_model(encoder, source_state, image_size=None):
    model = LightweightEncoderGeo(encoder, 11, pretrained=False, image_size=image_size)
    model.load_state_dict(source_state, strict=True)
    model.classifier = b.architecture.CosineClassifier(576, len(CLASSES_CAPTURED5))
    if model.is_dino:
        model.backbone.requires_grad_(False)
        for block in model.backbone.blocks[-2:]:
            block.requires_grad_(True)
        model.backbone.norm.requires_grad_(True)
    return model


def export_onnx_and_benchmark(model, size, onnx_path, threads=4):
    model_cpu = model.cpu().eval()
    img = torch.randn(1, 3, size, size)
    geo = torch.randn(1, 6)
    with torch.no_grad():
        pt_out = model_cpu(img, geo).numpy()
    torch.onnx.export(
        model_cpu,
        (img, geo),
        str(onnx_path),
        input_names=['image', 'geometry'],
        output_names=['logits'],
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=['CPUExecutionProvider'])
    feed = {'image': img.numpy(), 'geometry': geo.numpy()}
    ort_out = sess.run(['logits'], feed)[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    for _ in range(5):
        sess.run(['logits'], feed)
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        sess.run(['logits'], feed)
        times.append((time.perf_counter() - t0) * 1000)
    return dict(
        onnx_mib=onnx_path.stat().st_size / 1024 ** 2,
        onnx_max_abs_diff=max_diff,
        ort_cpu_median_ms=float(np.median(times)),
        ort_cpu_mean_ms=float(np.mean(times)),
    )


def train_vaipe11(encoder, splits, classes, mean, std, args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    size = int(args.size or ENCODER_SPECS[encoder]['size'])
    model = LightweightEncoderGeo(encoder, len(classes), pretrained=True, image_size=size).to(device)
    params = [p for p in model.backbone.parameters() if p.requires_grad]
    head = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer = torch.optim.AdamW([{'params': params, 'lr': args.backbone_lr}, {'params': head, 'lr': 3e-4}], weight_decay=0.01)
    counts = np.array([sum(int(r['class_id']) == int(c) for r in splits['train']) for c in classes])
    row_weights = [(1 / counts[classes.index(int(row['class_id']))]) ** 0.45 for row in splits['train']]
    weights = torch.tensor((counts.max() / counts) ** 0.35, dtype=torch.float32, device=device)
    steps_per_epoch = (len(splits['train']) + args.batch_size * args.accumulate - 1) // (args.batch_size * args.accumulate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * steps_per_epoch)
    teacher_cache = None
    if args.kd_alpha > 0:
        cache_dir = b.ROOT / 'model/runs/recognition/mobilenet_vaipe11_336_20261125'
        teacher_cache = np.stack([np.load(cache_dir / f'teacher_train_view{v}.npy') for v in range(4)], axis=0)
    val = LightweightViews(splits['validation'], classes, mean, std, size=size)
    directory = args.output / encoder
    directory.mkdir(parents=True)
    provenance = dict(
        encoder=encoder,
        timm_name=ENCODER_SPECS[encoder]['timm_name'],
        parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        image_size=size,
        backbone_lr=args.backbone_lr,
        kd_alpha=args.kd_alpha,
    )
    torch.save(model.state_dict(), directory / 'initial.pt')
    (directory / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    history = []
    best = -1.0
    for epoch in range(args.epochs):
        start = time.perf_counter()
        model.train()
        total = 0.0
        samples = 0
        optimizer.zero_grad(set_to_none=True)
        ds = LightweightViews(splits['train'], classes, mean, std, size=size, view=epoch % 4, seed=args.seed, cache=teacher_cache)
        sampler = WeightedRandomSampler(row_weights, len(ds), replacement=True, generator=torch.Generator().manual_seed(args.seed + epoch))
        data = b.loader(ds, args, sampler)
        num_batches = len(data)
        for step, (x, g, y, t_log) in enumerate(data):
            x = x.to(device)
            g = g.to(device)
            y = y.to(device)
            t_log = t_log.to(device)
            group_start = (step // args.accumulate) * args.accumulate
            group_samples = min(args.batch_size * args.accumulate, len(ds) - group_start * args.batch_size)
            with b.autocast(device):
                z = model(x, g)
            if args.kd_alpha > 0:
                loss = b.distillation_loss(z.float(), t_log.float(), y, alpha=args.kd_alpha, temperature=4.0, weight=weights, label_smoothing=0.05)
            else:
                loss = F.cross_entropy(z.float(), y, weight=weights, label_smoothing=0.05)
            (loss * (len(y) / group_samples)).backward()
            if (step + 1) % args.accumulate == 0 or step + 1 == num_batches:
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError('Nonfinite gradient')
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(y)
            samples += len(y)
        z, y = b.outputs(model, val, args, device)
        metrics = b.classification_metrics(y, z.argmax(1), classes)
        record = dict(epoch=epoch + 1, loss=total / samples, accuracy=metrics['accuracy'], macro_f1=metrics['macro_f1'], seconds=time.perf_counter() - start)
        history.append(record)
        improved = metrics['macro_f1'] > best
        if improved:
            best = metrics['macro_f1']
            torch.save(
                dict(
                    model=model.state_dict(),
                    encoder=encoder,
                    classes=classes,
                    geo_mean=mean,
                    geo_std=std,
                    image_size=size,
                    architecture='lightweight_encoder_geo',
                    epoch=epoch + 1,
                    validation=metrics,
                ),
                directory / 'best.pt',
            )
        (directory / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(f"{encoder} {epoch+1:02}/{args.epochs} loss={record['loss']:.4f} acc={metrics['accuracy']:.4%} F1={metrics['macro_f1']:.4%} sec={record['seconds']:.1f}" + (' BEST' if improved else ''), flush=True)
    state = torch.load(directory / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(state['model'])
    evaluation = {}
    for split in ['train', 'validation']:
        z, y = b.outputs(model, LightweightViews(splits[split], classes, mean, std, size=size), args, device)
        evaluation[split] = b.classification_metrics(y, z.argmax(1), classes)
        if split == 'validation':
            np.savez(directory / 'validation_predictions.npz', logits=z, labels=y)
    result = dict(
        **provenance,
        selected_epoch=state['epoch'],
        checkpoint_mib=(directory / 'best.pt').stat().st_size / 1024 ** 2,
        validation=evaluation['validation'],
        clean_train=evaluation['train'],
    )
    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    del model, state, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return result


def adapt_captured5(encoder, source_path, rows, out_dir, args, device):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    source = torch.load(source_path, map_location='cpu', weights_only=False)
    mean = np.asarray(source['geo_mean'], np.float32)
    std = np.maximum(np.asarray(source['geo_std'], np.float32), 1e-5)
    size = int(source.get('image_size') or ENCODER_SPECS[encoder]['size'])
    model = adapt_model(encoder, source['model'], image_size=size).to(device)
    directory = out_dir / encoder
    directory.mkdir(parents=True)
    counts = {c: sum(r['drug_name'] == c for r in rows) for c in CLASSES_CAPTURED5}
    ds = CapturedLightweightDataset(rows, mean, std, size=size, train=True, repeats=12)
    backbone = [p for p in model.backbone.parameters() if p.requires_grad]
    heads = [p for name, p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer = torch.optim.AdamW([{'params': backbone, 'lr': 2e-5}, {'params': heads, 'lr': 5e-4}], weight_decay=0.01)
    steps = (len(ds) + 8 * 2 - 1) // (8 * 2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=6 * steps)
    del source
    history = []
    for epoch in range(6):
        start = time.perf_counter()
        model.train()
        sampler = WeightedRandomSampler([1 / counts[r['drug_name']] for r in rows] * 12, len(ds), replacement=True, generator=torch.Generator().manual_seed(args.seed + epoch))
        cap_args = argparse.Namespace(batch_size=8, workers=args.workers, seed=args.seed)
        data = b.loader(ds, cap_args, sampler)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        correct = samples = 0
        for step, (x, g, y, _) in enumerate(data):
            x = x.to(device)
            g = g.to(device)
            y = y.to(device)
            group_start = (step // 2) * 2
            group_samples = min(16, len(ds) - group_start * 8)
            with b.autocast(device):
                z = model(x, g)
            loss = F.cross_entropy(z.float(), y, label_smoothing=0.05)
            (loss * (len(y) / group_samples)).backward()
            if (step + 1) % 2 == 0 or step + 1 == len(data):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            total += float(loss.detach()) * len(y)
            correct += int((z.argmax(1) == y).sum())
            samples += len(y)
        record = dict(epoch=epoch + 1, loss=total / samples, augmented_train_accuracy=correct / samples, seconds=time.perf_counter() - start)
        history.append(record)
        (directory / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
        print(encoder, 'CAPTURED', epoch + 1, '/6', json.dumps(record), flush=True)
    state = dict(
        model=model.state_dict(),
        encoder=encoder,
        architecture='lightweight_encoder_geo',
        image_size=size,
        classes=CLASSES_CAPTURED5,
        geo_mean=mean,
        geo_std=std,
        epoch=6,
    )
    torch.save(state, directory / 'final.pt')
    eval_args = argparse.Namespace(batch_size=8, workers=args.workers)
    logits, labels = b.outputs(model, CapturedLightweightDataset(rows, mean, std, size=size), eval_args, device)
    train_metrics = b.classification_metrics(labels, logits.argmax(1), CLASSES_CAPTURED5)
    hist_rows = json.loads(HIST_MANIFEST.read_text())['rows']
    h_logits, h_labels = b.outputs(model, CapturedLightweightDataset(hist_rows, mean, std, size=size), eval_args, device)
    hist_metrics = b.classification_metrics(h_labels, h_logits.argmax(1), CLASSES_CAPTURED5)
    onnx_stats = export_onnx_and_benchmark(model, size, directory / f'{encoder}.onnx')
    result = dict(
        encoder=encoder,
        timm_name=ENCODER_SPECS[encoder]['timm_name'],
        parameters=sum(p.numel() for p in model.parameters()),
        image_size=size,
        clean_train=train_metrics,
        historical_30frames=hist_metrics,
        **onnx_stats,
    )
    (directory / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
    del model, optimizer, state
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=b.ROOT / 'model/runs/recognition/lightweight_encoders_vaipe11_20261202')
    parser.add_argument('--captured-output', type=Path, default=b.ROOT / 'model/runs/recognition/captured5_lightweight_20261202')
    parser.add_argument('--encoders', nargs='+', default=list(ENCODER_SPECS), choices=list(ENCODER_SPECS))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--accumulate', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=20261125)
    parser.add_argument('--size', type=int, default=None)
    parser.add_argument('--backbone-lr', type=float, default=3e-5)
    parser.add_argument('--kd-alpha', type=float, default=0.0)
    parser.add_argument('--gpu-memory-fraction', type=float, default=0.35)
    args = parser.parse_args()
    if args.output.exists() or args.captured_output.exists():
        parser.error('Fresh output directories required')
    args.teacher_batch = 4
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_num_threads(4)
    if device.type == 'cuda':
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    saved = torch.load(b.TEACHER, map_location='cpu', weights_only=False)
    classes = saved['classes']
    mean = np.asarray(saved['geo_mean'], np.float32)
    std = np.maximum(np.asarray(saved['geo_std'], np.float32), 1e-5)
    del saved
    splits, _ = b.read_splits(classes)
    splits.pop('test', None)
    b.audit_groups(splits)
    args.output.mkdir(parents=True)
    args.captured_output.mkdir(parents=True)
    with (b.ROOT / 'data/captured/captured_rois.csv').open() as f:
        cap_rows = [r for r in csv.DictReader(f) if r['condition'] == 'normal']
    vaipe_summary = {}
    cap_summary = {}
    for enc in args.encoders:
        vaipe_summary[enc] = train_vaipe11(enc, splits, classes, mean, std, args, device)
        cap_summary[enc] = adapt_captured5(enc, args.output / enc / 'best.pt', cap_rows, args.captured_output, args, device)
    (args.output / 'comparison.json').write_text(json.dumps(vaipe_summary, indent=2) + '\n')
    (args.captured_output / 'comparison.json').write_text(json.dumps(cap_summary, indent=2) + '\n')
    print('DONE VAIPE11 & CAPTURED5')


if __name__ == '__main__':
    main()
