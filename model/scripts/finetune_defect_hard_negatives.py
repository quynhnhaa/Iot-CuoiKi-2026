"""Fine-tune EfficientNetV2-S with Hard Negative Mining from VAIPE pills.

Objective:
  Dạy mô hình Tầng 3 (Defect Inspector) nhận biết các đặc trưng thiết kế chuẩn của thuốc
  (rãnh chia liều Class 91, chữ dập nổi Class 89, khớp nang Class 99) là NORMAL,
  nhằm triệt tiêu Defect False Alarm tận gốc tại tầng trích xuất đặc trưng (Feature Level).

Datasets:
  - Defective: 190 samples from PharmaVision train split
  - Normal (Standard): 190 samples from PharmaVision train split
  - Normal (Hard Negatives): ~400 samples from VAIPE train split (focusing on classes 91, 89, 99, 64)
  - Validation: 60 samples PharmaVision val (30 normal, 30 defect) + 200 samples VAIPE val

Output:
  - model/runs/defect/efficientnetv2s_hard_negatives_20261109/best.pt
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
PHARMAVISION_MANIFEST = ROOT / 'data/processed/pharmavision/manifest.csv'
VAIPE_TRAIN_CSV = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/train.csv'
VAIPE_VAL_CSV = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/validation.csv'
BASE_DEFECT_CKPT = ROOT / 'model/runs/defect/efficientnetv2s_finalblocks_cpu_20261027/best.pt'
IMAGENET_WEIGHTS = ROOT / 'model/checkpoints/efficientnet_v2_s_imagenet1k_v1.pth'
RUNS_DIR = ROOT / 'model/runs/defect'

CONFIG = {
    'epochs': 15,
    'patience': 5,
    'batch_size': 16,
    'image_size': 224,
    'learning_rate': 5e-5,
    'weight_decay': 1e-4,
    'seed': 20261109,
    'trainable_feature_blocks': [6, 7],
    'val_threshold': 0.40,
    'hard_negatives_per_class': {
        91: 150,  # score lines (rãnh chia liều)
        89: 100,  # embossed letters (chữ dập nổi)
        99: 80,   # capsule seam (khớp nối nang)
        64: 50,   # scored rim
        51: 30,   # smooth oval
        46: 20,   # smooth round
        10: 20    # small round
    }
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class MixedDefectDataset(Dataset):
    """Combines PharmaVision (normal + defect) and VAIPE train ROIs (hard normals)."""

    def __init__(self, pv_manifest, vaipe_csv, is_train=True, image_size=224, hard_neg_cfg=None):
        self.samples = []  # list of (path, label: 0=normal, 1=defective, source)

        # 1. Load PharmaVision
        with open(pv_manifest, newline='') as f:
            pv_rows = list(csv.DictReader(f))

        split = 'train' if is_train else 'validation'
        for r in pv_rows:
            if r['split'] == split:
                lbl = 1 if r['label'] == 'defective' else 0
                self.samples.append((ROOT / r['image_path'], lbl, 'pharmavision'))

        # 2. Load VAIPE normal samples
        if is_train and hard_neg_cfg:
            with open(vaipe_csv, newline='') as f:
                vaipe_rows = list(csv.DictReader(f))

            by_class = {}
            for r in vaipe_rows:
                cid = int(r['class_id'])
                by_class.setdefault(cid, []).append(ROOT / r['crop_path'])

            # Deterministic shuffle with seed
            rng = random.Random(CONFIG['seed'])
            for cid, quota in hard_neg_cfg.items():
                if cid in by_class:
                    c_paths = by_class[cid][:]
                    rng.shuffle(c_paths)
                    selected = c_paths[:quota]
                    for p in selected:
                        self.samples.append((p, 0, f'vaipe_{cid}'))
        elif not is_train:
            # For validation, take 200 fixed samples across classes from VAIPE val
            with open(vaipe_csv, newline='') as f:
                vval_rows = list(csv.DictReader(f))
            rng = random.Random(CONFIG['seed'] + 1)
            vval_shuffled = vval_rows[:]
            rng.shuffle(vval_shuffled)
            for r in vval_shuffled[:200]:
                self.samples.append((ROOT / r['crop_path'], 0, f'vaipe_val_{r["class_id"]}'))

        # Define transforms
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if is_train:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                norm
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                norm
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label, src = self.samples[idx]
        with Image.open(path) as raw:
            img = ImageOps.exif_transpose(raw).convert('RGB')
        return self.transform(img), label, src


def build_model(warm_start=True, device='cpu'):
    model = models.efficientnet_v2_s(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)

    if warm_start and BASE_DEFECT_CKPT.exists():
        print(f'Warm-starting from best PharmaVision checkpoint: {BASE_DEFECT_CKPT.name}')
        ckpt = torch.load(BASE_DEFECT_CKPT, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
    else:
        print(f'Initializing from ImageNet weights: {IMAGENET_WEIGHTS.name}')
        state = torch.load(IMAGENET_WEIGHTS, map_location='cpu', weights_only=True)
        # load matching features
        features_dict = {k: v for k, v in state.items() if not k.startswith('classifier')}
        model.load_state_dict(features_dict, strict=False)

    # Freeze blocks except final blocks and classifier
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for index in CONFIG['trainable_feature_blocks']:
        for parameter in model.features[index].parameters():
            parameter.requires_grad = True

    model.to(device)
    return model


def evaluate_model(model, loader, device, threshold=0.40):
    model.eval()
    pv_tp, pv_fn, pv_fp, pv_tn = 0, 0, 0, 0
    vaipe_total, vaipe_fa = 0, 0
    total_loss = 0.0

    criterion = nn.CrossEntropyLoss()

    with torch.inference_mode():
        for images, targets, sources in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            loss = criterion(logits, targets)
            total_loss += float(loss.item()) * len(targets)

            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = (probs >= threshold).astype(int)
            t_np = targets.cpu().numpy()

            for pred, t, src in zip(preds, t_np, sources):
                if src == 'pharmavision':
                    if t == 1 and pred == 1: pv_tp += 1
                    elif t == 1 and pred == 0: pv_fn += 1
                    elif t == 0 and pred == 1: pv_fp += 1
                    elif t == 0 and pred == 0: pv_tn += 1
                elif 'vaipe' in src:
                    vaipe_total += 1
                    if pred == 1:
                        vaipe_fa += 1

    pv_recall = pv_tp / (pv_tp + pv_fn) if (pv_tp + pv_fn) else 0.0
    pv_fa = pv_fp / (pv_fp + pv_tn) if (pv_fp + pv_tn) else 0.0
    vaipe_fa_rate = vaipe_fa / vaipe_total if vaipe_total else 0.0

    return {
        'loss': total_loss / len(loader.dataset),
        'pv_recall': pv_recall,
        'pv_false_alarm': pv_fa,
        'vaipe_fa_rate': vaipe_fa_rate,
        'vaipe_fa_count': vaipe_fa,
        'vaipe_total': vaipe_total,
        'pv_tp': pv_tp,
        'pv_fn': pv_fn,
        'pv_fp': pv_fp,
        'pv_tn': pv_tn
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='efficientnetv2s_hard_negatives_20261109')
    parser.add_argument('--epochs', type=int, default=CONFIG['epochs'])
    parser.add_argument('--lr', type=float, default=CONFIG['learning_rate'])
    parser.add_argument('--batch-size', type=int, default=CONFIG['batch_size'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    set_seed(CONFIG['seed'])
    device = torch.device(args.device)
    print(f'Starting Hard-Negative Defect Fine-tuning on: {device}')

    run_dir = RUNS_DIR / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Prepare Datasets
    train_dataset = MixedDefectDataset(
        PHARMAVISION_MANIFEST, VAIPE_TRAIN_CSV,
        is_train=True, image_size=CONFIG['image_size'],
        hard_neg_cfg=CONFIG['hard_negatives_per_class']
    )
    val_dataset = MixedDefectDataset(
        PHARMAVISION_MANIFEST, VAIPE_VAL_CSV,
        is_train=False, image_size=CONFIG['image_size']
    )

    # Count classes in train
    labels = [s[1] for s in train_dataset.samples]
    n_def = sum(labels)
    n_norm = len(labels) - n_def
    print(f'Train samples: total={len(train_dataset)} (defective={n_def}, normal={n_norm})')
    print(f'Val samples: total={len(val_dataset)}')

    # Balanced Sampler: give defective samples higher weight so batches are 50/50 balanced
    weight_def = 1.0 / n_def
    weight_norm = 1.0 / n_norm
    sample_weights = [weight_def if lbl == 1 else weight_norm for lbl in labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    # 2. Build Model
    model = build_model(warm_start=True, device=device)

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr, weight_decay=CONFIG['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    # Initial evaluation before fine-tuning
    print('\n=== INITIAL MODEL AUDIT (Before Fine-tuning) ===')
    init_val = evaluate_model(model, val_loader, device, threshold=CONFIG['val_threshold'])
    print(f'Initial: PV Recall={init_val["pv_recall"]*100:.1f}%, PV FA={init_val["pv_false_alarm"]*100:.1f}%, VAIPE Val FA={init_val["vaipe_fa_rate"]*100:.1f}% ({init_val["vaipe_fa_count"]}/{init_val["vaipe_total"]})')

    best_score = float('-inf')
    best_metrics = None
    best_epoch = -1
    bad_epochs = 0

    print('\n=== TRAINING PROGRESS ===')
    for epoch in range(args.epochs):
        model.train()
        # Freeze batchnorm in non-trainable layers
        for idx, block in enumerate(model.features):
            if idx not in CONFIG['trainable_feature_blocks']:
                block.eval()

        train_loss = 0.0
        for images, targets, _ in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item()) * len(targets)

        scheduler.step()
        train_loss /= len(train_dataset)

        # Validation evaluation
        val_res = evaluate_model(model, val_loader, device, threshold=CONFIG['val_threshold'])

        # Optimization Score:
        # We want PV Recall >= 0.90 (high priority) and VAIPE FA minimal.
        # Score = PV_Recall * 2.0 - VAIPE_FA_Rate
        # If PV_Recall < 0.90, heavily penalize.
        if val_res['pv_recall'] < 0.90:
            score = val_res['pv_recall'] - 1.0 - val_res['vaipe_fa_rate']
        else:
            score = val_res['pv_recall'] * 2.0 - val_res['vaipe_fa_rate']

        print(f'Epoch {epoch+1:2d}/{args.epochs}: Train Loss={train_loss:.4f} | PV Recall={val_res["pv_recall"]*100:.1f}%, PV FA={val_res["pv_false_alarm"]*100:.1f}% | VAIPE FA={val_res["vaipe_fa_rate"]*100:.1f}% ({val_res["vaipe_fa_count"]}/{val_res["vaipe_total"]}) | Score={score:.4f}')

        if score > best_score:
            best_score = score
            best_epoch = epoch + 1
            best_metrics = val_res
            bad_epochs = 0
            # Save best checkpoint
            torch.save({
                'epoch': epoch,
                'config': CONFIG,
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'best_metrics': best_metrics,
                'best_epoch': best_epoch
            }, run_dir / 'best.pt')
            print(f'  --> Saved new best checkpoint at epoch {epoch+1}!')
        else:
            bad_epochs += 1
            if bad_epochs >= CONFIG['patience']:
                print(f'Early stopping triggered after {bad_epochs} epochs without improvement.')
                break

    print(f'\n=== TRAINING COMPLETED ===')
    print(f'Best Epoch: {best_epoch}')
    print(f'Best Metrics: PV Recall={best_metrics["pv_recall"]*100:.1f}%, VAIPE FA={best_metrics["vaipe_fa_rate"]*100:.1f}%')
    print(f'Checkpoint saved to: {run_dir / "best.pt"}')


if __name__ == '__main__':
    main()
