"""Train a specialized fine-grained classifier for the confusing round tablet trio:
Class 7 (Flat smooth white)
Class 46 (Flat smooth light pink)
Class 70 (Beveled raised edge white)

Key features:
- Resolution: 384x384
- Preprocessing: CLAHE (Contrast Limited Adaptive Histogram Equalization) on L channel
- Augmentation: Random 360-degree rotation, ColorJitter, RandomAffine
- Balanced Sampler: 1:1:1 sampling per batch
- Architecture: Pretrained ResNet-50 with high-resolution adaptive pooling
"""
import argparse
import csv
import json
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
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
ROI = ROOT / 'data/processed/vaipe/recognition/yolov7_rois'
RUNS = ROOT / 'model/runs/recognition'

TRIO_CLASSES = [7, 46, 70]
TRIO_TO_IDX = {cls: idx for idx, cls in enumerate(TRIO_CLASSES)}


def apply_clahe(pil_img):
    np_img = np.array(pil_img)
    lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)


class TrioDataset(Dataset):
    def __init__(self, split, image_size=384):
        csv_file = ROI / f'{split}_11class.csv'
        with csv_file.open(newline='') as f:
            all_rows = list(csv.DictReader(f))
        self.rows = [r for r in all_rows if int(r['class_id']) in TRIO_CLASSES]
        self.split = split
        self.image_size = image_size
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        if split == 'train':
            self.transform = transforms.Compose([
                transforms.Lambda(apply_clahe),
                transforms.Resize((image_size + 32, image_size + 32)),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(degrees=180),
                transforms.ColorJitter(brightness=0.15, contrast=0.20, saturation=0.20),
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

    def __getitem__(self, idx):
        row = self.rows[idx]
        with Image.open(ROOT / row['crop_path']) as im:
            img = im.convert('RGB')
        label = TRIO_TO_IDX[int(row['class_id'])]
        return self.transform(img), label, int(row['class_id'])


def build_trio_model():
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, len(TRIO_CLASSES)),
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', default='trio_specialist_resnet50_20261111')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0001)
    args = parser.parse_args()

    run_dir = RUNS / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Training Trio-Specialist on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"})')

    train_set = TrioDataset('train', image_size=384)
    val_set = TrioDataset('validation', image_size=384)
    print(f'Trio Dataset: {len(train_set)} train crops, {len(val_set)} validation crops across classes {TRIO_CLASSES}')

    # Balanced Sampler: compute weights inversely proportional to class frequencies
    class_counts = {cls: 0 for cls in TRIO_CLASSES}
    for r in train_set.rows:
        class_counts[int(r['class_id'])] += 1
    print('Train class counts:', class_counts)

    sample_weights = [1.0 / class_counts[int(r['class_id'])] for r in train_set.rows]
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_set), replacement=True)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=4, pin_memory=True)

    model = build_trio_model().to(device)

    # Class-weighted loss: give slightly more weight to Class 70
    max_c = max(class_counts.values())
    loss_weights = torch.tensor([(max_c / class_counts[cls]) ** 0.5 for cls in TRIO_CLASSES], dtype=torch.float32).to(device)
    print('Loss weights for [7, 46, 70]:', loss_weights.tolist())

    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs * len(train_loader))
    scaler = torch.amp.GradScaler('cuda', enabled=device.type == 'cuda')

    best_macro_f1 = -1.0
    start_time = time.time()

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for imgs, labels, _ in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                logits = model(imgs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += float(loss.detach())

        # Validation
        model.eval()
        cm = np.zeros((len(TRIO_CLASSES), len(TRIO_CLASSES)), dtype=np.int64)
        with torch.inference_mode():
            for imgs, labels, _ in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                    logits = model(imgs)
                preds = logits.argmax(1).cpu().numpy()
                for t, p in zip(labels.numpy(), preds):
                    cm[t, p] += 1

        f1_list = []
        for i in range(len(TRIO_CLASSES)):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
            f1_list.append(f1)
        macro_f1 = sum(f1_list) / len(f1_list)
        acc = np.trace(cm) / cm.sum()

        improved = macro_f1 > best_macro_f1
        if improved:
            best_macro_f1 = macro_f1
            torch.save({
                'epoch': epoch,
                'model': model.state_dict(),
                'best_macro_f1': best_macro_f1,
                'confusion_matrix': cm.tolist(),
                'classes': TRIO_CLASSES,
            }, run_dir / 'best.pt')

        f1_str = ' | '.join(f'ID {TRIO_CLASSES[i]}: {f1_list[i]*100:.1f}%' for i in range(len(TRIO_CLASSES)))
        star = ' *** BEST ***' if improved else ''
        print(f'Epoch {epoch+1:02d}/{args.epochs:02d} | Loss: {total_loss/len(train_loader):.4f} | Val Acc: {acc*100:.2f}% | Macro F1: {macro_f1*100:.2f}% ({f1_str}){star}', flush=True)

    print(f'Training Trio-Specialist done in {(time.time()-start_time)/60:.2f} mins! Best F1: {best_macro_f1*100:.2f}%')
    print('Checkpoint saved to:', run_dir / 'best.pt')


if __name__ == '__main__':
    main()
