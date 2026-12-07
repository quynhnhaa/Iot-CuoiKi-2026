"""Train Scale-Aware DINOv2 ViT-B/14 11-Class Pill Classifier (v3).

Key breakthroughs over ResNet-50 PIM:
1. Backbone: DINOv2 ViT-B/14 at 336x336 (576 patch tokens) with [CLS + Mean + Max] pooling
   -> captures fine embossed letters ("F 250", "5", "PANADOL", "TATANOL") and score lines.
2. Scale & Geometry Fusion: Feeds 6 physical/bbox scale features (relative diagonal, relative area,
   symmetric aspect ratio, log pixel size) so the model is no longer scale-blind between small
   vs large round tablets (Class 46 vs 7 vs 70 vs 51).
3. Aspect-Ratio Preserving Padding (Letterbox): Eliminates shape distortion during resize.
4. Cosine Classifier + Mild Class Weighting + Label Smoothing + bfloat16/fp16 mixed precision.
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
ROI = ROOT / 'data/processed/vaipe/recognition/yolov7_rois'
RUNS = ROOT / 'model/runs/recognition'
DINOV2_HUB = '/home/nhantq/.cache/torch/hub/facebookresearch_dinov2_main'

CLASSES = [64, 91, 89, 99, 51, 46, 10, 2, 7, 43, 70]
CLASS_TO_INDEX = {value: index for index, value in enumerate(CLASSES)}


def pad_to_square(pil_img):
    """Preserve true aspect ratio by padding shorter side with border edge average color."""
    w, h = pil_img.size
    max_wh = max(w, h)
    # Estimate background color from 4 corners
    arr = np.array(pil_img)
    corners = np.array([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]])
    pad_color = tuple(int(c) for c in corners.mean(axis=0))
    pad_left = (max_wh - w) // 2
    pad_top = (max_wh - h) // 2
    pad_right = max_wh - w - pad_left
    pad_bottom = max_wh - h - pad_top
    return ImageOps.expand(pil_img, border=(pad_left, pad_top, pad_right, pad_bottom), fill=pad_color)


def extract_geo_features(row):
    iw = max(1.0, float(row['img_w']))
    ih = max(1.0, float(row['img_h']))
    cw = max(1.0, float(int(row['crop_right']) - int(row['crop_left'])))
    ch = max(1.0, float(int(row['crop_bottom']) - int(row['crop_top'])))

    w_rel = cw / iw
    h_rel = ch / ih
    rel_diag = math.sqrt(w_rel ** 2 + h_rel ** 2)
    rel_area = math.sqrt(w_rel * h_rel)
    aspect_sym = max(cw, ch) / max(1.0, min(cw, ch))
    log_px_diag = math.log1p(math.sqrt(cw ** 2 + ch ** 2)) / 10.0

    return np.array([w_rel, h_rel, rel_diag, rel_area, aspect_sym, log_px_diag], dtype=np.float32)


class ScaleAware11Dataset(Dataset):
    def __init__(self, split, image_size=336, geo_mean=None, geo_std=None):
        csv_file = ROI / f'{split}_11class_geo.csv'
        with csv_file.open(newline='') as f:
            self.rows = list(csv.DictReader(f))
        self.split = split
        self.image_size = image_size

        raw_geos = np.stack([extract_geo_features(r) for r in self.rows], axis=0)
        if geo_mean is None or geo_std is None:
            self.geo_mean = raw_geos.mean(axis=0)
            self.geo_std = np.maximum(raw_geos.std(axis=0), 1e-5)
        else:
            self.geo_mean = geo_mean
            self.geo_std = geo_std

        self.norm_geos = (raw_geos - self.geo_mean) / self.geo_std

        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if split == 'train':
            self.transform = transforms.Compose([
                transforms.Lambda(pad_to_square),
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.08),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Lambda(pad_to_square),
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                normalize,
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(ROOT / row['crop_path']) as im:
            img = im.convert('RGB')
        geo = self.norm_geos[idx].copy()
        if self.split == 'train':
            # Add slight jitter to geo features to prevent over-reliance on exact numbers
            geo = geo + np.random.normal(0.0, 0.08, size=geo.shape).astype(np.float32)
        return self.transform(img), torch.from_numpy(geo), CLASS_TO_INDEX[int(row['class_id'])]


class CosineClassifier(nn.Module):
    def __init__(self, in_features, num_classes, init_scale=20.0):
        super().__init__()
        self.weight = nn.Parameter(torch.Tensor(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.scale = nn.Parameter(torch.tensor(init_scale))

    def forward(self, x):
        x_norm = F.normalize(x, p=2, dim=-1)
        w_norm = F.normalize(self.weight, p=2, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


class ScaleAwareDINOv2(nn.Module):
    def __init__(self, num_classes=11, unfreeze_blocks=6):
        super().__init__()
        self.backbone = torch.hub.load(DINOV2_HUB, 'dinov2_vitb14', source='local')
        # Freeze early layers, unfreeze last N blocks + final norm
        for param in self.backbone.parameters():
            param.requires_grad = False
        total_blocks = len(self.backbone.blocks)
        for blk in self.backbone.blocks[total_blocks - unfreeze_blocks:]:
            for param in blk.parameters():
                param.requires_grad = True
        for param in self.backbone.norm.parameters():
            param.requires_grad = True

        # Visual projection: [CLS (768) + Mean Patch (768) + Max Patch (768)] = 2304 -> 512
        self.vis_proj = nn.Sequential(
            nn.Linear(768 * 3, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.2),
        )

        # Geo metadata encoder: 6 -> 64
        self.geo_proj = nn.Sequential(
            nn.Linear(6, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        # Fusion & Cosine Classifier
        self.fusion_norm = nn.LayerNorm(512 + 64)
        self.dropout = nn.Dropout(0.25)
        self.classifier = CosineClassifier(512 + 64, num_classes)

    def forward(self, img, geo):
        feats = self.backbone.forward_features(img)
        cls_tok = feats['x_norm_clstoken']
        patches = feats['x_norm_patchtokens']
        mean_patch = patches.mean(dim=1)
        max_patch = patches.max(dim=1).values

        vis_cat = torch.cat([cls_tok, mean_patch, max_patch], dim=-1)
        vis_emb = self.vis_proj(vis_cat)
        geo_emb = self.geo_proj(geo)

        fused = self.fusion_norm(torch.cat([vis_emb, geo_emb], dim=-1))
        fused = self.dropout(fused)
        return self.classifier(fused)


def evaluate(model, loader, device, amp_dtype, use_tta=False):
    model.eval()
    cm = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    with torch.inference_mode():
        for imgs, geos, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            geos = geos.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=device.type == 'cuda'):
                logits = model(imgs, geos)
                if use_tta:
                    # Horizontal flip TTA
                    logits_flip = model(torch.flip(imgs, dims=[3]), geos)
                    logits = 0.5 * (logits + logits_flip)
            preds = logits.argmax(1).cpu().numpy()
            for t, p in zip(labels.numpy(), preds):
                cm[t, p] += 1

    f1_list = []
    for i in range(len(CLASSES)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        f1_list.append(f1)
    return {
        'macro_f1': sum(f1_list) / len(f1_list),
        'accuracy': float(np.trace(cm) / cm.sum()),
        'per_class_f1': {CLASSES[i]: f1_list[i] for i in range(len(CLASSES))},
        'confusion_matrix': cm,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='dinov2_scale_aware_11class_v3')
    parser.add_argument('--epochs', type=int, default=14)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--backbone-lr', type=float, default=3e-5)
    parser.add_argument('--head-lr', type=float, default=3e-4)
    parser.add_argument('--unfreeze-blocks', type=int, default=6)
    args = parser.parse_args()

    run_dir = RUNS / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f'Training Scale-Aware DINOv2 ViT-B/14 on {device} ({torch.cuda.get_device_name(0)}) | dtype={amp_dtype}')

    random.seed(20261111)
    np.random.seed(20261111)
    torch.manual_seed(20261111)
    torch.cuda.manual_seed_all(20261111)

    train_set = ScaleAware11Dataset('train', image_size=336)
    val_set = ScaleAware11Dataset('validation', image_size=336, geo_mean=train_set.geo_mean, geo_std=train_set.geo_std)

    counts = {cls: 0 for cls in CLASSES}
    for r in train_set.rows:
        counts[int(r['class_id'])] += 1
    print('Train counts:', counts)

    # Mild balanced sampler (power 0.45 so rare classes get ~3x boost without breaking distribution)
    sample_weights = [(1.0 / counts[int(r['class_id'])]) ** 0.45 for r in train_set.rows]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_set), replacement=True)

    # Mild class weights in loss
    max_c = max(counts.values())
    loss_weights = torch.tensor([(max_c / counts[cls]) ** 0.35 for cls in CLASSES], dtype=torch.float32).to(device)
    print('Loss weights:', {cls: round(float(loss_weights[i]), 2) for i, cls in enumerate(CLASSES)})

    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = ScaleAwareDINOv2(num_classes=len(CLASSES), unfreeze_blocks=args.unfreeze_blocks).to(device)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.vis_proj.parameters()) + list(model.geo_proj.parameters()) + \
                  list(model.fusion_norm.parameters()) + list(model.classifier.parameters())

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.backbone_lr},
        {'params': head_params, 'lr': args.head_lr},
    ], weight_decay=0.01)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.05)
    scaler = torch.amp.GradScaler('cuda', enabled=(amp_dtype == torch.float16))

    best_f1 = -1.0
    t_start = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0

        for imgs, geos, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            geos = geos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=amp_dtype, enabled=device.type == 'cuda'):
                logits = model(imgs, geos)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.detach())

        metrics = evaluate(model, val_loader, device, amp_dtype, use_tta=False)
        elapsed = time.time() - t0
        macro_f = metrics['macro_f1']
        acc = metrics['accuracy']
        improved = macro_f > best_f1
        if improved:
            best_f1 = macro_f
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'geo_mean': train_set.geo_mean,
                'geo_std': train_set.geo_std,
                'classes': CLASSES,
                'best_macro_f1': best_f1,
                'accuracy': acc,
                'confusion_matrix': metrics['confusion_matrix'].tolist(),
            }, run_dir / 'best.pt')

        star = ' *** BEST ***' if improved else ''
        f_str = f"ID70:{metrics['per_class_f1'][70]*100:.1f}% ID7:{metrics['per_class_f1'][7]*100:.1f}% ID46:{metrics['per_class_f1'][46]*100:.1f}% ID51:{metrics['per_class_f1'][51]*100:.1f}% ID89:{metrics['per_class_f1'][89]*100:.1f}% ID99:{metrics['per_class_f1'][99]*100:.1f}%"
        print(f'Epoch {epoch+1:02d}/{args.epochs:02d} ({elapsed:.1f}s) | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc*100:.2f}% | Macro F1: {macro_f*100:.2f}% | {f_str}{star}', flush=True)

    # Final TTA Evaluation on Best Checkpoint
    print(f'\nTraining complete in {(time.time()-t_start)/60:.2f} mins! Running TTA evaluation on best checkpoint...')
    best_ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=False)
    model.load_state_dict(best_ckpt['model'])
    tta_metrics = evaluate(model, val_loader, device, amp_dtype, use_tta=True)

    print(f'=== FINAL TTA EVALUATION (Accuracy: {tta_metrics["accuracy"]*100:.2f}% | Macro F1: {tta_metrics["macro_f1"]*100:.2f}%) ===')
    cm = tta_metrics['confusion_matrix']
    header = 'True\\Pred | ' + ' '.join(f'{c:>4}' for c in CLASSES)
    print(header)
    print('-' * len(header))
    for i, c in enumerate(CLASSES):
        print(f'Class {c:>2} | ' + ' '.join(f'{cm[i, j]:>4}' for j in range(11)))
    print('\nPer-Class Detailed Metrics (TTA):')
    for i, c in enumerate(CLASSES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        print(f'Class {c:>2}: N={cm[i,:].sum():>3} | Prec={prec*100:6.2f}% | Rec={rec*100:6.2f}% | F1={f1*100:6.2f}%')


if __name__ == '__main__':
    main()
