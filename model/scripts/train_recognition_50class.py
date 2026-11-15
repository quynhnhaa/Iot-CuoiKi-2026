"""Train and benchmark 50-class fine-grained VAIPE pill recognition on GPU.

Models evaluated on the exact same train/validation/test splits:
1. Baseline: Standard ResNet-50 (320x320 direct resize, standard CrossEntropy)
2. Main Model: Scale-Aware DINOv2 ViT-B/14 (336x336 letterbox + [CLS+Mean+Max]
   patch pooling + 6-dim Physical Scale & Geometry Fusion + Cosine Classifier)

Checkpoints and metrics are stored in separate directories under
model/runs/recognition/ without overwriting existing 7-class, 11-class, or captured models.
"""
import argparse
import csv
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
from train_recognition_dinov2_scale_v3 import (  # noqa: E402
    CosineClassifier,
    ScaleAwareDINOv2,
    extract_geo_features,
    pad_to_square,
)

DATA_DIR = ROOT / 'data/processed/vaipe/recognition/yolov7_50class'
RUNS_DIR = ROOT / 'model/runs/recognition'


def load_50_classes() -> list[int]:
    meta = json.loads((DATA_DIR / 'export-report.json').read_text())
    return [int(c) for c in meta['selected_classes']]


class VAIPE50Dataset(Dataset):
    """Dataset for 50-class VAIPE ROIs supporting Scale-Aware DINOv2 and ResNet-50."""

    def __init__(self, split: str, classes: list[int], mode: str, geo_mean=None, geo_std=None):
        with (DATA_DIR / f'{split}.csv').open(newline='') as f:
            self.rows = list(csv.DictReader(f))
        self.split = split
        self.mode = mode
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        raw_geos = np.stack([extract_geo_features(r) for r in self.rows], axis=0)
        if geo_mean is None or geo_std is None:
            self.geo_mean = raw_geos.mean(axis=0)
            self.geo_std = np.maximum(raw_geos.std(axis=0), 1e-5)
        else:
            self.geo_mean = geo_mean
            self.geo_std = geo_std
        self.norm_geos = (raw_geos - self.geo_mean) / self.geo_std

        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if mode == 'dinov2':
            base = [
                transforms.Lambda(pad_to_square),
                transforms.Resize((336, 336), interpolation=transforms.InterpolationMode.BICUBIC),
            ]
            aug = [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08),
            ] if split == 'train' else []
            self.transform = transforms.Compose(base + aug + [transforms.ToTensor(), normalize])
        elif mode == 'resnet50':
            if split == 'train':
                self.transform = transforms.Compose([
                    transforms.Resize((352, 352)),
                    transforms.RandomCrop(320),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
                    transforms.ToTensor(),
                    normalize,
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((320, 320)),
                    transforms.ToTensor(),
                    normalize,
                ])
        else:
            raise ValueError(f'Unsupported mode: {mode}')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(ROOT / row['crop_path']) as im:
            img = im.convert('RGB')
        geo = self.norm_geos[idx].copy()
        if self.split == 'train':
            geo = geo + np.random.normal(0.0, 0.08, size=geo.shape).astype(np.float32)
        return self.transform(img), torch.from_numpy(geo), self.class_to_idx[int(row['class_id'])]


def compute_metrics(cm: np.ndarray, top5_hits: int, classes: list[int]) -> dict:
    """Compute Top-1, Top-5, Macro-F1, and per-class P/R/F1 from confusion matrix."""
    n_cls = len(classes)
    total = int(cm.sum())
    top1 = float(np.trace(cm) / total) if total > 0 else 0.0
    top5 = float(top5_hits / total) if total > 0 else 0.0

    per_class = {}
    f1s = []
    for i, cid in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        support = int(cm[i, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[str(cid)] = {
            'support': support,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'precision': round(prec, 6),
            'recall': round(rec, 6),
            'f1': round(f1, 6),
        }

    confused_pairs = []
    for i in range(n_cls):
        for j in range(n_cls):
            if i != j and cm[i, j] > 0:
                confused_pairs.append({
                    'true_class': int(classes[i]),
                    'pred_class': int(classes[j]),
                    'count': int(cm[i, j]),
                    'true_support': int(cm[i, :].sum()),
                })
    confused_pairs.sort(key=lambda x: (-x['count'], x['true_class']))

    return {
        'total_samples': total,
        'top1_acc': round(top1, 6),
        'top5_acc': round(top5, 6),
        'macro_f1': round(float(sum(f1s) / n_cls), 6),
        'total_errors': int(total - np.trace(cm)),
        'per_class': per_class,
        'top_confused_pairs': confused_pairs[:25],
        'confusion_matrix': cm.tolist(),
    }


def evaluate_model(model, loader, classes: list[int], device, amp_dtype, is_multimodal: bool, use_tta: bool = False) -> dict:
    """Evaluate classification accuracy, Top-5, Macro-F1, and confusion matrix."""
    model.eval()
    n_cls = len(classes)
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    top5_hits = 0

    with torch.inference_mode():
        for imgs, geos, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            geos = geos.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=device.type == 'cuda'):
                logits = model(imgs, geos) if is_multimodal else model(imgs)
                if use_tta:
                    flip_imgs = torch.flip(imgs, dims=[3])
                    logits_f = model(flip_imgs, geos) if is_multimodal else model(flip_imgs)
                    logits = 0.5 * (logits + logits_f)

            top5_idx = logits.topk(min(5, n_cls), dim=1).indices.cpu().numpy()
            preds = logits.argmax(1).cpu().numpy()
            lbl_np = labels.numpy()
            for t, p, t5 in zip(lbl_np, preds, top5_idx):
                cm[t, p] += 1
                if t in t5:
                    top5_hits += 1

    return compute_metrics(cm, top5_hits, classes)


def set_seed(seed: int = 20261111):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_resnet50_baseline(classes: list[int], device, amp_dtype, epochs: int = 10, batch_size: int = 64) -> dict:
    """Train standard ResNet-50 50-class baseline for direct comparison."""
    set_seed(20261111)
    run_dir = RUNS_DIR / 'resnet50_50class_baseline'
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = VAIPE50Dataset('train', classes, mode='resnet50')
    val_ds = VAIPE50Dataset('validation', classes, mode='resnet50', geo_mean=train_ds.geo_mean, geo_std=train_ds.geo_std)
    test_ds = VAIPE50Dataset('test', classes, mode='resnet50', geo_mean=train_ds.geo_mean, geo_std=train_ds.geo_std)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=6, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(model.fc.in_features, len(classes)))
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    criterion = nn.CrossEntropyLoss()

    best_f1 = -1.0
    best_epoch = -1
    t_start = time.time()
    print(f'\n=== BASELINE: ResNet-50 (320x320) | {epochs} epochs ===', flush=True)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for imgs, _, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype):
                loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach())

        val_m = evaluate_model(model, val_loader, classes, device, amp_dtype, is_multimodal=False, use_tta=False)
        improved = val_m['macro_f1'] > best_f1
        if improved:
            best_f1 = val_m['macro_f1']
            best_epoch = epoch + 1
            torch.save({'epoch': epoch, 'model': model.state_dict(), 'classes': classes}, run_dir / 'best.pt')
        mark = ' *BEST*' if improved else ''
        print(
            f"[ResNet50] Ep {epoch+1:02d}/{epochs:02d} ({time.time()-t0:.1f}s) | "
            f"Loss {total_loss/len(train_loader):.4f} | Val Acc {val_m['top1_acc']*100:.2f}% | "
            f"MacroF1 {val_m['macro_f1']*100:.2f}% | Top5 {val_m['top5_acc']*100:.2f}%{mark}",
            flush=True,
        )

    train_mins = (time.time() - t_start) / 60.0
    ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    val_final = evaluate_model(model, val_loader, classes, device, amp_dtype, is_multimodal=False, use_tta=True)
    test_final = evaluate_model(model, test_loader, classes, device, amp_dtype, is_multimodal=False, use_tta=True)
    print(
        f"[ResNet50 FINAL TTA (ep={best_epoch})] Val: Acc={val_final['top1_acc']*100:.2f}%, "
        f"MacroF1={val_final['macro_f1']*100:.2f}% | Test: Acc={test_final['top1_acc']*100:.2f}%, "
        f"MacroF1={test_final['macro_f1']*100:.2f}%, Top5={test_final['top5_acc']*100:.2f}%",
        flush=True,
    )
    return {
        'model_name': 'ResNet-50 Baseline (320x320 Resize)',
        'checkpoint': str((run_dir / 'best.pt').relative_to(ROOT)),
        'best_epoch': best_epoch,
        'train_minutes': round(train_mins, 2),
        'validation': val_final,
        'test': test_final,
    }


def train_dinov2_scale_aware(classes: list[int], device, amp_dtype, epochs: int = 12, batch_size: int = 32) -> dict:
    """Train Scale-Aware DINOv2 ViT-B/14 50-class main model."""
    set_seed(20261111)
    run_dir = RUNS_DIR / 'dinov2_scale_aware_50class'
    run_dir.mkdir(parents=True, exist_ok=True)

    train_ds = VAIPE50Dataset('train', classes, mode='dinov2')
    val_ds = VAIPE50Dataset('validation', classes, mode='dinov2', geo_mean=train_ds.geo_mean, geo_std=train_ds.geo_std)
    test_ds = VAIPE50Dataset('test', classes, mode='dinov2', geo_mean=train_ds.geo_mean, geo_std=train_ds.geo_std)

    counts = Counter(int(r['class_id']) for r in train_ds.rows)
    sample_weights = [(1.0 / counts[int(r['class_id'])]) ** 0.45 for r in train_ds.rows]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_ds), replacement=True)

    max_c = max(counts.values())
    loss_weights = torch.tensor([(max_c / counts[cid]) ** 0.30 for cid in classes], dtype=torch.float32, device=device)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=6, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=6, pin_memory=True)

    model = ScaleAwareDINOv2(num_classes=len(classes), unfreeze_blocks=6).to(device)
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = (
        list(model.vis_proj.parameters())
        + list(model.geo_proj.parameters())
        + list(model.fusion_norm.parameters())
        + list(model.classifier.parameters())
    )
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 3e-5},
        {'params': head_params, 'lr': 3e-4},
    ], weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(train_loader))
    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.05)

    best_f1 = -1.0
    best_epoch = -1
    history = []
    t_start = time.time()
    print(f'\n=== MAIN MODEL: Scale-Aware DINOv2 ViT-B/14 (336x336) | {epochs} epochs ===', flush=True)

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        for imgs, geos, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            geos = geos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype):
                loss = criterion(model(imgs, geos), labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach())

        val_m = evaluate_model(model, val_loader, classes, device, amp_dtype, is_multimodal=True, use_tta=False)
        improved = val_m['macro_f1'] > best_f1
        if improved:
            best_f1 = val_m['macro_f1']
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'geo_mean': train_ds.geo_mean,
                'geo_std': train_ds.geo_std,
                'classes': classes,
                'best_macro_f1': best_f1,
                'accuracy': val_m['top1_acc'],
            }, run_dir / 'best.pt')

        ep_time = time.time() - t0
        history.append({
            'epoch': epoch + 1,
            'train_loss': round(total_loss / len(train_loader), 4),
            'val_acc': val_m['top1_acc'],
            'val_macro_f1': val_m['macro_f1'],
            'val_top5': val_m['top5_acc'],
            'seconds': round(ep_time, 1),
        })
        mark = ' *BEST*' if improved else ''
        print(
            f"[DINOv2-SA] Ep {epoch+1:02d}/{epochs:02d} ({ep_time:.1f}s) | "
            f"Loss {total_loss/len(train_loader):.4f} | Val Acc {val_m['top1_acc']*100:.2f}% | "
            f"MacroF1 {val_m['macro_f1']*100:.2f}% | Top5 {val_m['top5_acc']*100:.2f}%{mark}",
            flush=True,
        )

    train_mins = (time.time() - t_start) / 60.0
    ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    val_final = evaluate_model(model, val_loader, classes, device, amp_dtype, is_multimodal=True, use_tta=True)
    test_final = evaluate_model(model, test_loader, classes, device, amp_dtype, is_multimodal=True, use_tta=True)
    print(
        f"[DINOv2-SA FINAL TTA (ep={best_epoch})] Val: Acc={val_final['top1_acc']*100:.2f}%, "
        f"MacroF1={val_final['macro_f1']*100:.2f}% | Test: Acc={test_final['top1_acc']*100:.2f}%, "
        f"MacroF1={test_final['macro_f1']*100:.2f}%, Top5={test_final['top5_acc']*100:.2f}%",
        flush=True,
    )
    return {
        'model_name': 'Scale-Aware DINOv2 ViT-B/14 (336x336 + Physical Scale)',
        'checkpoint': str((run_dir / 'best.pt').relative_to(ROOT)),
        'best_epoch': best_epoch,
        'train_minutes': round(train_mins, 2),
        'history': history,
        'validation': val_final,
        'test': test_final,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resnet-epochs', type=int, default=10)
    parser.add_argument('--dinov2-epochs', type=int, default=12)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    classes = load_50_classes()
    print(f'Running 50-class VAIPE Benchmark on {device} ({torch.cuda.get_device_name(0)}) | dtype={amp_dtype}', flush=True)

    res_resnet = train_resnet50_baseline(classes, device, amp_dtype, epochs=args.resnet_epochs)
    res_dinov2 = train_dinov2_scale_aware(classes, device, amp_dtype, epochs=args.dinov2_epochs)

    out_json = RUNS_DIR / 'dinov2_scale_aware_50class/benchmark_50class.json'
    payload = {
        'classes': classes,
        'num_classes': len(classes),
        'resnet50_baseline': res_resnet,
        'dinov2_scale_aware': res_dinov2,
    }
    out_json.write_text(json.dumps(payload, indent=2) + '\n')
    print(f'\nSaved full 50-class benchmark JSON to {out_json}', flush=True)


if __name__ == '__main__':
    main()
