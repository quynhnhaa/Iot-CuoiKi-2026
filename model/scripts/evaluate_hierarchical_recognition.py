"""Evaluate Hierarchical Recognition (Method 3) combining PIM 11-Class and Trio-Specialist.

Architecture:
- Stage 1: PIM 11-Class base network classifies global features across 11 classes.
- Stage 2: When prediction falls into the confusing round-tablet trio {7, 46, 70} (or sum(p_trio) > threshold),
           the crop is routed to the Trio-Specialist ResNet-50 for high-resolution edge/color verification.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / 'model/vendor/FGVC-PIM'
sys.path.insert(0, str(VENDOR))
from models.builder import build_resnet50  # noqa: E402

CLASSES = [64, 91, 89, 99, 51, 46, 10, 2, 7, 43, 70]
CLASS_TO_INDEX = {v: i for i, v in enumerate(CLASSES)}

TRIO_CLASSES = [7, 46, 70]
TRIO_TO_IDX = {cls: idx for idx, cls in enumerate(TRIO_CLASSES)}
TRIO_GLOBAL_IDXS = [CLASS_TO_INDEX[c] for c in TRIO_CLASSES]


def apply_clahe(pil_img):
    np_img = np.array(pil_img)
    lab = cv2.cvtColor(np_img, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)


class ValDataset(Dataset):
    def __init__(self, pim_size=320, trio_size=384):
        with open(ROOT / 'data/processed/vaipe/recognition/yolov7_rois/validation_11class.csv') as f:
            self.rows = list(csv.DictReader(f))
        normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        self.pim_transform = transforms.Compose([
            transforms.Lambda(apply_clahe),
            transforms.Resize((pim_size, pim_size)),
            transforms.ToTensor(),
            normalize,
        ])
        self.trio_transform = transforms.Compose([
            transforms.Lambda(apply_clahe),
            transforms.Resize((trio_size, trio_size)),
            transforms.ToTensor(),
            normalize,
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        with Image.open(ROOT / r['crop_path']) as im:
            img = im.convert('RGB')
        pim_img = self.pim_transform(img)
        trio_img = self.trio_transform(img)
        label = CLASS_TO_INDEX[int(r['class_id'])]
        return pim_img, trio_img, label, int(r['class_id'])


def load_trio_model(weights_path, device):
    model = models.resnet50()
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, len(TRIO_CLASSES)),
    )
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()
    return model


def load_pim_model(weights_path, device):
    model = build_resnet50(pretrained='', img_size=320, fpn_size=256, num_selects={'layer1': 32, 'layer2': 32, 'layer3': 32, 'layer4': 32}, num_classes=11)
    ckpt = torch.load(weights_path, map_location='cpu', weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pim-weights', default='model/runs/recognition/pim_resnet50_11class_v2_balanced/best.pt')
    parser.add_argument('--fallback-pim-weights', default='model/runs/recognition/pim_resnet50_11class_20261111/best.pt')
    parser.add_argument('--trio-weights', default='model/runs/recognition/trio_specialist_resnet50_20261111/best.pt')
    parser.add_argument('--trio-threshold', type=float, default=0.35)
    parser.add_argument('--specialist-weight', type=float, default=0.65)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pim_path = Path(args.pim_weights) if Path(args.pim_weights).exists() else Path(args.fallback_pim_weights)
    trio_path = Path(args.trio_weights)

    print(f'Evaluating Hierarchical Recognition on {device}')
    print(f'PIM Backbone: {pim_path}')
    print(f'Trio Specialist: {trio_path}')

    pim_model = load_pim_model(pim_path, device)
    trio_model = load_trio_model(trio_path, device)

    dataset = ValDataset()
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    cm_base = np.zeros((11, 11), dtype=np.int64)
    cm_hierarchical = np.zeros((11, 11), dtype=np.int64)

    routed_to_specialist = 0

    with torch.inference_mode():
        for pim_imgs, trio_imgs, labels, _ in loader:
            pim_imgs = pim_imgs.to(device)
            trio_imgs = trio_imgs.to(device)

            with torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
                pim_logits = pim_model(pim_imgs)['comb_outs']
                pim_probs = F.softmax(pim_logits, dim=-1)

            trio_logits = trio_model(trio_imgs)
            trio_probs = F.softmax(trio_logits, dim=-1)

            for b in range(len(labels)):
                true_label = labels[b].item()
                base_pred = pim_probs[b].argmax().item()
                cm_base[true_label, base_pred] += 1

                # Check if sample should be routed to Trio-Specialist
                p_trio_sum = pim_probs[b, TRIO_GLOBAL_IDXS].sum().item()
                if base_pred in TRIO_GLOBAL_IDXS or p_trio_sum >= args.trio_threshold:
                    routed_to_specialist += 1
                    # Blend probabilities
                    p_sub = pim_probs[b, TRIO_GLOBAL_IDXS]
                    p_sub = p_sub / p_sub.sum()  # normalize among the 3
                    q_sub = trio_probs[b]

                    blended = (1.0 - args.specialist_weight) * p_sub + args.specialist_weight * q_sub
                    best_trio_idx = blended.argmax().item()
                    final_pred = TRIO_GLOBAL_IDXS[best_trio_idx]
                else:
                    final_pred = base_pred

                cm_hierarchical[true_label, final_pred] += 1

    print(f'\nTotal validation samples: {len(dataset)}')
    print(f'Samples routed to Trio-Specialist: {routed_to_specialist} ({routed_to_specialist/len(dataset)*100:.1f}%)')

    def print_report(cm, title):
        print(f'\n================= {title} =================')
        header = 'True\\Pred | ' + ' '.join(f'{c:>4}' for c in CLASSES)
        print(header)
        print('-' * len(header))
        for i, c in enumerate(CLASSES):
            print(f'Class {c:>2} | ' + ' '.join(f'{cm[i, j]:>4}' for j in range(11)))

        f1_list = []
        for i, c in enumerate(CLASSES):
            tp = cm[i, i]
            fp = cm[:, i].sum() - tp
            fn = cm[i, :].sum() - tp
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
            f1_list.append(f1)
            if c in TRIO_CLASSES:
                print(f'--> Class {c:>2} (Trio): Prec={prec*100:6.2f}% | Rec={rec*100:6.2f}% | F1={f1*100:6.2f}%')
            else:
                print(f'    Class {c:>2}:       Prec={prec*100:6.2f}% | Rec={rec*100:6.2f}% | F1={f1*100:6.2f}%')
        print(f'Overall Accuracy: {np.trace(cm)/cm.sum()*100:.2f}%')
        print(f'Macro F1: {sum(f1_list)/len(f1_list)*100:.2f}%')
        return sum(f1_list)/len(f1_list), np.trace(cm)/cm.sum()

    f1_b, acc_b = print_report(cm_base, f'BASE MODEL ({pim_path.stem})')
    f1_h, acc_h = print_report(cm_hierarchical, 'HIERARCHICAL RECOGNITION (Methods 1+2+3 Combined)')

    # Save results
    result_payload = {
        'base_macro_f1': f1_b,
        'base_accuracy': acc_b,
        'hierarchical_macro_f1': f1_h,
        'hierarchical_accuracy': acc_h,
        'confusion_matrix': cm_hierarchical.tolist(),
        'classes': CLASSES,
    }
    with open('model/runs/recognition/hierarchical_results.json', 'w') as f:
        json.dump(result_payload, f, indent=2)
    print('\nSaved hierarchical results to model/runs/recognition/hierarchical_results.json')


if __name__ == '__main__':
    main()
