"""Train FGVC-PIM 11-Class v2 with Methods 1 & 2:
- Method 1: Class-Balanced Sampler + Weighted Cross-Entropy Loss (penalty on underrepresented classes)
- Method 2: CLAHE (Contrast Limited Adaptive Histogram Equalization) + Rotation Augmentation
- Warm-starts from 11-class v1 checkpoint to rapidly refine boundaries in 8 epochs.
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

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'model/vendor/FGVC-PIM'
sys.path.insert(0, str(VENDOR))
from models.builder import build_resnet50  # noqa: E402

CLASSES = [64, 91, 89, 99, 51, 46, 10, 2, 7, 43, 70]
CLASS_TO_INDEX = {value: index for index, value in enumerate(CLASSES)}
ROI = ROOT / 'data/processed/vaipe/recognition/yolov7_rois'
WEIGHTS_V1 = ROOT / 'model/runs/recognition/pim_resnet50_11class_20261111/best.pt'
RUNS = ROOT / 'model/runs/recognition'


def apply_clahe(pil_img):
    np_img = np.array(pil_img)
    lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)


class ROI11DatasetV2(Dataset):
    def __init__(self, split, image_size=320):
        csv_file = ROI / f'{split}_11class.csv'
        with csv_file.open(newline='') as f:
            self.rows = list(csv.DictReader(f))
        self.split = split
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        if split == 'train':
            self.transform = transforms.Compose([
                transforms.Lambda(apply_clahe),
                transforms.Resize((image_size + 40, image_size + 40)),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=90),
                transforms.ColorJitter(brightness=0.15, contrast=0.20, saturation=0.15),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Lambda(apply_clahe),
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                normalize,
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row['crop_path']) as im:
            image = im.convert('RGB')
        return self.transform(image), CLASS_TO_INDEX[int(row['class_id'])], int(row['class_id'])


def pim_loss_weighted(outputs, labels, weights, class_weights):
    loss = 0
    num_classes = len(CLASSES)
    for name, logits in outputs.items():
        if name.startswith('select_') and weights['select']:
            target = labels[:, None].expand(-1, logits.shape[1]).reshape(-1)
            loss = loss + weights['select'] * F.cross_entropy(logits.reshape(-1, num_classes), target, weight=class_weights)
        elif name.startswith('drop_') and weights['drop']:
            loss = loss + weights['drop'] * F.mse_loss(torch.tanh(logits), torch.full_like(logits, -1))
        elif name.startswith('layer'):
            loss = loss + weights['base'] * F.cross_entropy(logits.mean(1), labels, weight=class_weights)
        elif name == 'comb_outs':
            loss = loss + weights['combiner'] * F.cross_entropy(logits, labels, weight=class_weights)
    return loss


def macro_f1(confusion):
    values = []
    num_classes = len(CLASSES)
    for idx in range(num_classes):
        tp = confusion[idx, idx]
        fp = confusion[:, idx].sum() - tp
        fn = confusion[idx, :].sum() - tp
        denom = 2 * tp + fp + fn
        values.append(float(2 * tp / denom) if denom else 0.0)
    return sum(values) / len(values), values


def validate(model, loader, device):
    model.eval()
    num_classes = len(CLASSES)
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    with torch.inference_mode():
        for images, labels, _ in loader:
            images = images.to(device, non_blocking=True)
            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                logits = model(images)['comb_outs']
            pred = logits.argmax(1).cpu().numpy()
            for true, guess in zip(labels.numpy(), pred):
                confusion[true, guess] += 1
    f1, per_class = macro_f1(confusion)
    return {
        'macro_f1': f1,
        'accuracy': float(np.trace(confusion) / confusion.sum()),
        'per_class_f1': {str(cls): per_class[idx] for idx, cls in enumerate(CLASSES)},
        'confusion_matrix': confusion.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='pim_resnet50_11class_v2_balanced')
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.00005)
    args = parser.parse_args()

    run_dir = RUNS / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training PIM 11-Class v2 on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})')

    train_set = ROI11DatasetV2('train', image_size=320)
    val_set = ROI11DatasetV2('validation', image_size=320)

    # Method 1: Balanced Sampler
    counts = {cls: 0 for cls in CLASSES}
    for r in train_set.rows:
        counts[int(r['class_id'])] += 1

    sample_weights = [1.0 / counts[int(r['class_id'])] for r in train_set.rows]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_set), replacement=True)

    # Method 1: Class weights for loss
    max_c = max(counts.values())
    class_loss_weights = torch.tensor([(max_c / counts[cls]) ** 0.4 for cls in CLASSES], dtype=torch.float32).to(device)
    print('Class weights in loss:', {cls: round(float(class_loss_weights[i]), 2) for i, cls in enumerate(CLASSES)})

    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = build_resnet50(pretrained='', img_size=320, fpn_size=256, num_selects={'layer1': 32, 'layer2': 32, 'layer3': 32, 'layer4': 32}, num_classes=11)
    if WEIGHTS_V1.exists():
        ckpt = torch.load(WEIGHTS_V1, map_location='cpu', weights_only=False)
        model.load_state_dict(ckpt['model'])
        print(f'Loaded warm-start weights from {WEIGHTS_V1.name}')
    model.to(device)

    loss_weights_config = {'base': 0.5, 'select': 0.0, 'drop': 5.0, 'combiner': 1.0}
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    best_macro_f1 = -1.0
    start_time = time.time()

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0

        for batch, (images, labels, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                outputs = model(images)
                loss = pim_loss_weighted(outputs, labels, loss_weights_config, class_loss_weights)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.detach())

        val_metrics = validate(model, val_loader, device)
        epoch_time = time.time() - t0
        macro_f = val_metrics['macro_f1']
        acc = val_metrics['accuracy']
        improved = macro_f > best_macro_f1
        if improved:
            best_macro_f1 = macro_f
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'best_macro_f1': best_macro_f1,
                'confusion_matrix': val_metrics['confusion_matrix'],
                'classes': CLASSES,
            }, run_dir / 'best.pt')

        star = ' *** BEST ***' if improved else ''
        f70 = val_metrics['per_class_f1']['70'] * 100
        f7 = val_metrics['per_class_f1']['7'] * 100
        f46 = val_metrics['per_class_f1']['46'] * 100
        print(f'Epoch {epoch+1:02d}/{args.epochs:02d} ({epoch_time:.1f}s) | Val Acc: {acc*100:.2f}% | Macro F1: {macro_f*100:.2f}% (ID 70: {f70:.1f}%, ID 7: {f7:.1f}%, ID 46: {f46:.1f}%){star}', flush=True)

    print(f'Training PIM 11-Class v2 finished in {(time.time()-start_time)/60:.2f} mins! Best Macro F1: {best_macro_f1*100:.2f}%')
    print('Checkpoint saved to:', run_dir / 'best.pt')


if __name__ == '__main__':
    main()
