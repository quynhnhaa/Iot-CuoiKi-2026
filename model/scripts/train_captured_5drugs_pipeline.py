"""Train/Adapt Layer 2 (5-Class Real Drugs) and Layer 3 (Defect Inspector) on data/captured static images.

STRICT DATA HYGIENE:
- Trains ONLY on the 44 static images in data/captured/{normal,defective}/
- NEVER touches data/captured/test/ (the independent 67s test video is strictly held out for end-to-end eval).
"""
import csv
import math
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
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
from train_recognition_dinov2_scale_v3 import ScaleAwareDINOv2, pad_to_square, extract_geo_features  # noqa: E402

CAPTURED_CSV = ROOT / 'data/captured/captured_rois.csv'
V3_WEIGHTS = ROOT / 'model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt'
DEFECT_V1_WEIGHTS = ROOT / 'model/runs/defect/efficientnetv2s_hard_negatives_20261109/best.pt'
PHARMA_CSV = ROOT / 'data/processed/pharmavision/manifest.csv'
VAIPE_TRAIN_CSV = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/train.csv'

CAPTURED_CLASSES = ['0.pracetam800', '1.haxium40', '2.betahistin24at', '3.neuropyl800', "modom's"]
CAPTURED_TO_IDX = {c: i for i, c in enumerate(CAPTURED_CLASSES)}


class Captured5ClassDataset(Dataset):
    def __init__(self, rows, geo_mean, geo_std, image_size=336, repeats=15):
        self.base_rows = rows
        self.repeats = repeats
        self.geo_mean = geo_mean
        self.geo_std = geo_std
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        self.transform = transforms.Compose([
            transforms.Lambda(pad_to_square),
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(degrees=180),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
            transforms.ToTensor(),
            normalize,
        ])

    def __len__(self):
        return len(self.base_rows) * self.repeats

    def __getitem__(self, idx):
        row = self.base_rows[idx % len(self.base_rows)]
        with Image.open(ROOT / row['crop_path']) as im:
            img = im.convert('RGB')
        geo = (extract_geo_features(row) - self.geo_mean) / self.geo_std
        geo = geo + np.random.normal(0.0, 0.08, size=geo.shape).astype(np.float32)
        return self.transform(img), torch.from_numpy(geo), CAPTURED_TO_IDX[row['drug_name']]


def train_layer2_5class(device):
    print('=== STEP 1: ADAPTING LAYER 2 (Scale-Aware DINOv2) FOR 5 CAPTURED REAL DRUGS ===')
    with open(CAPTURED_CSV) as f:
        # Train recognition ONLY on clean normal pills (34 images)
        normal_rows = [r for r in csv.DictReader(f) if r['condition'] == 'normal']

    ckpt = torch.load(V3_WEIGHTS, map_location='cpu', weights_only=False)
    model = ScaleAwareDINOv2(num_classes=11, unfreeze_blocks=2)
    # Load pretrained VAIPE features, skip 11-class head
    src_sd = {k: v for k, v in ckpt['model'].items() if not k.startswith('classifier.')}
    model.load_state_dict(src_sd, strict=False)
    # Replace 11-class head with 5-class CosineClassifier
    from train_recognition_dinov2_scale_v3 import CosineClassifier
    model.classifier = CosineClassifier(512 + 64, len(CAPTURED_CLASSES))

    # Freeze backbone except last 2 blocks + train projection & 5-class head
    for param in model.backbone.parameters():
        param.requires_grad = False
    for blk in model.backbone.blocks[-2:]:
        for param in blk.parameters():
            param.requires_grad = True
    for param in model.backbone.norm.parameters():
        param.requires_grad = True

    model.to(device)
    geo_mean, geo_std = ckpt['geo_mean'], ckpt['geo_std']

    dataset = Captured5ClassDataset(normal_rows, geo_mean, geo_std, image_size=336, repeats=12)
    counts = {c: sum(1 for r in normal_rows if r['drug_name'] == c) for c in CAPTURED_CLASSES}
    print('Normal image counts per real drug:', counts)

    base_weights = [1.0 / counts[r['drug_name']] for r in normal_rows]
    sample_weights = base_weights * 12
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(dataset), replacement=True)
    loader = DataLoader(dataset, batch_size=16, sampler=sampler, num_workers=4, pin_memory=True)

    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    head_params = list(model.vis_proj.parameters()) + list(model.geo_proj.parameters()) + \
                  list(model.fusion_norm.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': 2e-5},
        {'params': head_params, 'lr': 5e-4},
    ], weight_decay=0.01)

    epochs = 6
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for imgs, geos, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            geos = geos.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=amp_dtype):
                logits = model(imgs, geos)
                loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.detach())
            correct += int((logits.argmax(1) == labels).sum())
            total += len(labels)
        print(f'Epoch {epoch+1:02d}/{epochs:02d} | Loss: {total_loss/len(loader):.4f} | Train Aug Acc: {correct/total*100:.2f}%')

    out_dir = ROOT / 'model/runs/recognition/captured_5drugs_dinov2_v1'
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model': model.state_dict(),
        'classes': CAPTURED_CLASSES,
        'geo_mean': geo_mean,
        'geo_std': geo_std,
    }, out_dir / 'best.pt')
    print(f'Saved Layer 2 5-drug checkpoint in {time.time()-t0:.1f}s to {out_dir / "best.pt"}\n')


class DefectAdaptDataset(Dataset):
    def __init__(self, samples, image_size=224, is_train=True):
        self.samples = samples
        norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if is_train:
            self.tfm = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(180),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                norm,
            ])
        else:
            self.tfm = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                norm,
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, lbl = self.samples[idx]
        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert('RGB')
        return self.tfm(img), lbl


def train_layer3_defect(device):
    print('=== STEP 2: ADAPTING LAYER 3 (EfficientNetV2-S Defect) FOR REAL PILL DOMAIN ===')
    samples = []
    weights = []

    # 1. PharmaVision train (normal + defect)
    with open(PHARMA_CSV) as f:
        for r in csv.DictReader(f):
            if r['split'] == 'train':
                lbl = 1 if r['label'] == 'defective' else 0
                samples.append((ROOT / r['image_path'], lbl))
                weights.append(1.0)

    # 2. VAIPE Hard Negatives (preserve normal ability on scored tablets)
    with open(VAIPE_TRAIN_CSV) as f:
        vrows = [r for r in csv.DictReader(f) if int(r['class_id']) in (91, 89, 99)]
    rng = random.Random(20261111)
    rng.shuffle(vrows)
    for r in vrows[:150]:
        samples.append((ROOT / r['crop_path'], 0))
        weights.append(1.0)

    # 3. Captured real static images (34 normal, 10 defective) with higher replay weight
    with open(CAPTURED_CSV) as f:
        cap_rows = list(csv.DictReader(f))
    for r in cap_rows:
        lbl = 1 if r['condition'] == 'defective' else 0
        # Repeat captured images so the model adapts quickly to carton/betahistin texture without forgetting PharmaVision
        rep = 6 if r['drug_name'] == '2.betahistin24at' else 4
        for _ in range(rep):
            samples.append((ROOT / r['crop_path'], lbl))
            weights.append(2.0 if lbl == 1 else 1.5)

    # Balance 0 and 1 in sampler
    n0 = sum(1 for _, l in samples if l == 0)
    n1 = sum(1 for _, l in samples if l == 1)
    final_weights = [w * (1.0 / n0 if l == 0 else 1.0 / n1) for (_, l), w in zip(samples, weights)]
    print(f'Defect adaptation pool: {n0} normal entries, {n1} defective entries')

    ds = DefectAdaptDataset(samples, image_size=224, is_train=True)
    sampler = WeightedRandomSampler(final_weights, num_samples=len(ds), replacement=True)
    loader = DataLoader(ds, batch_size=16, sampler=sampler, num_workers=4, pin_memory=True)

    ckpt = torch.load(DEFECT_V1_WEIGHTS, map_location='cpu', weights_only=False)
    model = models.efficientnet_v2_s(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 2)
    model.load_state_dict(ckpt['model'])

    for p in model.features.parameters():
        p.requires_grad = False
    for idx in [6, 7]:
        for p in model.features[idx].parameters():
            p.requires_grad = True
    model.to(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=1e-4)
    epochs = 6
    criterion = nn.CrossEntropyLoss()
    t0 = time.time()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for imgs, lbls in loader:
            imgs, lbls = imgs.to(device), lbls.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda'):
                logits = model(imgs)
                loss = criterion(logits, lbls)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())
        print(f'Defect Epoch {epoch+1:02d}/{epochs:02d} | Loss: {total_loss/len(loader):.4f}')

    out_dir = ROOT / 'model/runs/defect/efficientnetv2s_captured_v2'
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({'model': model.state_dict()}, out_dir / 'best.pt')
    print(f'Saved Layer 3 adapted checkpoint in {time.time()-t0:.1f}s to {out_dir / "best.pt"}\n')


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    random.seed(20261111)
    np.random.seed(20261111)
    torch.manual_seed(20261111)
    train_layer2_5class(device)
    train_layer3_defect(device)


if __name__ == '__main__':
    main()
