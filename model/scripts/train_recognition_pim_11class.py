"""Train eleven-class FGVC-PIM on VAIPE ROI crops with GPU RTX 5060 Ti.

Expands the recognition catalog from 7 classes to 11 classes:
Base 7: [64, 91, 89, 99, 51, 46, 10]
Added 4: [2, 7, 43, 70] (morphologically similar distracters)

Warm-starts from the 7-class PIM checkpoint, preserving learned representations
while enabling fine-grained distinction between confusing pairs.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'model/vendor/FGVC-PIM'
sys.path.insert(0, str(VENDOR))
from models.builder import build_resnet50  # noqa: E402

CLASSES = [64, 91, 89, 99, 51, 46, 10, 2, 7, 43, 70]
CLASS_TO_INDEX = {value: index for index, value in enumerate(CLASSES)}
ROI = ROOT / 'data/processed/vaipe/recognition/yolov7_rois'
WEIGHTS_7CLASS = ROOT / 'model/runs/recognition/pim_resnet50_7class_20261026_v2/best.pt'
RUNS = ROOT / 'model/runs/recognition'

CONFIG = {
    'epochs': 15,
    'batch_size': 16,
    'accumulation': 1,
    'image_size': 320,
    'workers': 4,
    'learning_rate': 0.0001,
    'weight_decay': 0.0005,
    'fpn_size': 256,
    'num_selects': {'layer1': 32, 'layer2': 32, 'layer3': 32, 'layer4': 32},
    'loss_weights': {'base': 0.5, 'select': 0.0, 'drop': 5.0, 'combiner': 1.0},
    'seed': 20261111,
    'classes': CLASSES,
}


class ROI11Dataset(Dataset):
    def __init__(self, split, image_size):
        csv_file = ROI / f'{split}_11class.csv'
        with csv_file.open(newline='') as f:
            self.rows = list(csv.DictReader(f))
        self.split = split
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        if split == 'train':
            self.transform = transforms.Compose([
                transforms.Resize((360, 360)),
                transforms.RandomCrop(image_size),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
                transforms.ToTensor(),
                normalize,
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((360, 360)),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                normalize,
            ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / row['crop_path']) as im:
            image = im.convert('RGB')
        return self.transform(image), CLASS_TO_INDEX[int(row['class_id'])]


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def build_11class_model(config, warm_start=True):
    num_classes = len(CLASSES)
    model = build_resnet50(
        pretrained='',
        img_size=config['image_size'],
        fpn_size=config['fpn_size'],
        num_selects=config['num_selects'],
        num_classes=num_classes,
    )
    if warm_start and WEIGHTS_7CLASS.exists():
        ckpt = torch.load(WEIGHTS_7CLASS, map_location='cpu', weights_only=False)
        src_state = ckpt['model'] if 'model' in ckpt else ckpt
        dst_state = model.state_dict()
        loaded = 0
        expanded = 0

        for k, v in src_state.items():
            if k in dst_state:
                if dst_state[k].shape == v.shape:
                    dst_state[k].copy_(v)
                    loaded += 1
                elif 'classifier' in k:
                    # Warm start the first 7 classes in classifier heads
                    if v.dim() == 1:  # Bias
                        dst_state[k][:7].copy_(v[:7])
                    elif v.dim() == 2:  # Linear weight [classes, in_features]
                        dst_state[k][:7].copy_(v[:7])
                    elif v.dim() == 3:  # Conv weight [classes, in_features, 1]
                        dst_state[k][:7].copy_(v[:7])
                    expanded += 1

        model.load_state_dict(dst_state)
        print(f'Warm-started PIM 11-class: loaded {loaded} exact tensors, expanded {expanded} classifier heads from 7-class model.', flush=True)
    return model


def pim_loss(outputs, labels, weights):
    loss = 0
    num_classes = len(CLASSES)
    for name, logits in outputs.items():
        if name.startswith('select_') and weights['select']:
            target = labels[:, None].expand(-1, logits.shape[1]).reshape(-1)
            loss = loss + weights['select'] * F.cross_entropy(logits.reshape(-1, num_classes), target)
        elif name.startswith('drop_') and weights['drop']:
            loss = loss + weights['drop'] * F.mse_loss(torch.tanh(logits), torch.full_like(logits, -1))
        elif name.startswith('layer'):
            loss = loss + weights['base'] * F.cross_entropy(logits.mean(1), labels)
        elif name == 'comb_outs':
            loss = loss + weights['combiner'] * F.cross_entropy(logits, labels)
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
        for images, labels in loader:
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


def save_atomic(payload, path):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(payload, temporary)
    os.replace(temporary, path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--run-name', default='pim_resnet50_11class_20261111')
    p.add_argument('--epochs', type=int, default=15)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=0.0001)
    p.add_argument('--device', choices=['auto', 'cuda', 'cpu'], default='auto')
    return p.parse_args()


def main():
    args = parse_args()
    config = CONFIG.copy()
    config['epochs'] = args.epochs
    config['batch_size'] = args.batch_size
    config['learning_rate'] = args.lr

    run = RUNS / args.run_name
    run.mkdir(parents=True, exist_ok=True)

    device_name = 'cuda' if args.device == 'auto' and torch.cuda.is_available() else ('cpu' if args.device == 'auto' else args.device)
    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    device = torch.device(device_name)
    print(f'Training FGVC-PIM 11-Class on {device_name.upper()} ({torch.cuda.get_device_name(0) if device_name=="cuda" else "CPU"})')

    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    if device_name == 'cuda':
        torch.cuda.manual_seed_all(config['seed'])

    train_set = ROI11Dataset('train', config['image_size'])
    val_set = ROI11Dataset('validation', config['image_size'])
    print(f'Dataset: {len(train_set)} train crops, {len(val_set)} validation crops across 11 classes.')

    train_loader = DataLoader(
        train_set,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['workers'],
        pin_memory=(device.type == 'cuda'),
    )
    val_loader = DataLoader(
        val_set,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['workers'],
        pin_memory=(device.type == 'cuda'),
    )

    model = build_11class_model(config, warm_start=True).to(device)

    # Differential learning rate: slightly higher for new classifier heads
    classifier_params = []
    backbone_params = []
    for name, param in model.named_parameters():
        if 'classifier' in name:
            classifier_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {'params': backbone_params, 'lr': config['learning_rate']},
        {'params': classifier_params, 'lr': config['learning_rate'] * 3.0},
    ], weight_decay=config['weight_decay'])

    updates_per_epoch = math.ceil(len(train_loader) / config['accumulation'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'] * updates_per_epoch)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    manifest = {
        'status': 'running',
        'config': config,
        'classes': CLASSES,
        'device': device_name,
        'gpu_model': torch.cuda.get_device_name(0) if device_name == 'cuda' else 'N/A',
        'train_samples': len(train_set),
        'validation_samples': len(val_set),
        'warm_start_from': str(WEIGHTS_7CLASS),
    }
    (run / 'run-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

    best_f1 = -1.0
    print('Starting training loop...')
    total_start_time = time.time()

    for epoch in range(config['epochs']):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        optimizer.zero_grad(set_to_none=True)

        for batch, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.autocast(device_type='cuda', enabled=(device.type == 'cuda')):
                outputs = model(images)
                loss = pim_loss(outputs, labels, config['loss_weights']) / config['accumulation']

            scaler.scale(loss).backward()

            if (batch + 1) % config['accumulation'] == 0 or (batch + 1) == len(train_loader):
                prev_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= prev_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.detach()) * config['accumulation']

            if (batch + 1) % 150 == 0 or (batch + 1) == len(train_loader):
                cur_loss = total_loss / (batch + 1)
                print(f'Epoch {epoch+1:02d}/{config["epochs"]:02d} | Batch {batch+1:03d}/{len(train_loader)} | Loss: {cur_loss:.4f}', flush=True)

        val_metrics = validate(model, val_loader, device)
        epoch_time = time.time() - t0
        macro_f = val_metrics['macro_f1']
        acc = val_metrics['accuracy']
        improved = macro_f > best_f1
        if improved:
            best_f1 = macro_f

        checkpoint = {
            'epoch': epoch,
            'config': config,
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'best_macro_f1': best_f1,
            'classes': CLASSES,
        }
        save_atomic(checkpoint, run / 'last.pt')
        if improved:
            save_atomic(checkpoint, run / 'best.pt')

        record = {
            'epoch': epoch + 1,
            'train_loss': total_loss / len(train_loader),
            'lr': optimizer.param_groups[0]['lr'],
            'macro_f1': macro_f,
            'accuracy': acc,
            'per_class_f1': val_metrics['per_class_f1'],
            'epoch_time_sec': round(epoch_time, 2),
            'best_macro_f1': best_f1,
        }
        with (run / 'metrics.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')

        star = ' *** BEST ***' if improved else ''
        print(f'--> Epoch {epoch+1:02d} done in {epoch_time:.1f}s | Val Acc: {acc*100:.2f}% | Macro F1: {macro_f*100:.2f}% (Best: {best_f1*100:.2f}%){star}', flush=True)

    total_time = time.time() - total_start_time
    manifest = json.loads((run / 'run-manifest.json').read_text())
    manifest['status'] = 'completed'
    manifest['best_macro_f1'] = best_f1
    manifest['total_train_time_sec'] = round(total_time, 2)
    (run / 'run-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(f'\n======================================================')
    print(f'Training complete in {total_time/60:.2f} minutes!')
    print(f'Best Validation Macro F1: {best_f1*100:.2f}%')
    print(f'Checkpoint saved to: {run / "best.pt"}')
    print(f'======================================================')


if __name__ == '__main__':
    main()
