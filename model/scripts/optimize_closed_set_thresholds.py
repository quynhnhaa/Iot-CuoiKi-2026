"""Thuật toán Học Ngưỡng Tự động theo Lớp (Per-Class Confidence & Margin Optimization).

Quét lưới tìm bộ tham số (tau_c, Delta_c) tối ưu trên tập Validation cho cả 7 lớp thuốc.
Tối đa hóa F0.5-score với ràng buộc triệt tiêu tối đa tỷ lệ lọt thuốc lạ (Impostor Leak Rate -> 0).

Xuất cấu hình ra: model/configs/recognition/class_thresholds.json
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
sys.path.insert(0, str(ROOT / 'model/src'))

from replay_ai_pipeline_cpu import PIM, safe_checkpoint
from train_recognition_pim import CLASSES, CLASS_TO_INDEX, build_model

ROIS_VAL_CSV = ROOT / 'data/processed/vaipe/recognition/yolov7_rois/validation.csv'
CONFIG_DIR = ROOT / 'model/configs/recognition'
CONFIG_FILE = CONFIG_DIR / 'class_thresholds.json'


def extract_validation_predictions(device):
    print("1. Đang trích xuất xác suất dự đoán của 1.943 ROIs Validation...")
    pim_ckpt = safe_checkpoint(PIM)
    pim = build_model(pim_ckpt['config'], load_imagenet=False).to(device)
    pim.load_state_dict(pim_ckpt['model'])
    pim.eval()

    from benchmark_closed_set_pipeline import ROIEvalDataset
    from torch.utils.data import DataLoader
    val_dataset = ROIEvalDataset(ROIS_VAL_CSV)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4)

    data = []
    with torch.inference_mode():
        for pim_inputs, _, class_ids, _, _ in val_loader:
            pim_inputs = pim_inputs.to(device)
            logits = pim(pim_inputs)['comb_outs']
            probs = F.softmax(logits, dim=1)
            sorted_probs, _ = torch.sort(probs, dim=1, descending=True)
            preds = probs.argmax(dim=1)
            for cid, p_idx, s_prob in zip(class_ids, preds, sorted_probs):
                top_p = float(s_prob[0])
                second_p = float(s_prob[1])
                data.append({
                    'gt': int(cid),
                    'pred': CLASSES[int(p_idx)],
                    'prob': top_p,
                    'second_prob': second_p,
                    'margin': top_p - second_p
                })

    return data


def optimize_class_threshold(samples, target_id, min_recall=0.90):
    """Tìm cặp (tau, delta) tối ưu cho một lớp mục tiêu target_id."""
    target_samples = [s for s in samples if s['gt'] == target_id]
    other_samples = [s for s in samples if s['gt'] != target_id]
    total_target = len(target_samples)
    total_other = len(other_samples)

    # Lưới tìm kiếm
    tau_grid = np.arange(0.50, 0.96, 0.02)
    delta_grid = np.arange(0.00, 0.51, 0.05)

    # Baseline (tau=0.50, delta=0.00)
    base_tp = sum(s['pred'] == target_id and s['prob'] >= 0.50 for s in target_samples)
    base_fp = sum(s['pred'] == target_id and s['prob'] >= 0.50 for s in other_samples)
    base_rec = base_tp / total_target if total_target > 0 else 0.0
    base_prec = base_tp / (base_tp + base_fp) if (base_tp + base_fp) > 0 else 0.0
    base_f05 = (1 + 0.5**2) * base_prec * base_rec / (0.5**2 * base_prec + base_rec) if (base_prec + base_rec) > 0 else 0.0

    best_candidate = {
        'tau': 0.50,
        'delta': 0.00,
        'tp': base_tp,
        'fp': base_fp,
        'recall': base_rec,
        'precision': base_prec,
        'f05': base_f05,
        'impostor_leak_rate': base_fp / total_other if total_other > 0 else 0.0
    }

    # Nếu baseline đã có FP = 0 và Recall >= 98%, giữ nguyên mức an toàn
    if base_fp == 0 and base_rec >= 0.98:
        return best_candidate, best_candidate

    candidates = []
    for tau in tau_grid:
        for delta in delta_grid:
            tp = sum(s['pred'] == target_id and s['prob'] >= tau and s['margin'] >= delta for s in target_samples)
            fp = sum(s['pred'] == target_id and s['prob'] >= tau and s['margin'] >= delta for s in other_samples)
            rec = tp / total_target if total_target > 0 else 0.0
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            f05 = (1 + 0.5**2) * prec * rec / (0.5**2 * prec + rec) if (prec + rec) > 0 else 0.0

            if rec >= min_recall:
                candidates.append({
                    'tau': float(tau),
                    'delta': float(delta),
                    'tp': tp,
                    'fp': fp,
                    'recall': rec,
                    'precision': prec,
                    'f05': f05,
                    'impostor_leak_rate': fp / total_other if total_other > 0 else 0.0
                })

    if not candidates:
        # Nếu không có điểm nào đạt min_recall, hạ dần yêu cầu để lấy điểm FP nhỏ nhất
        return best_candidate, best_candidate

    # Tiêu chí sắp xếp:
    # 1. FP càng nhỏ càng tốt (triệt tiêu thuốc lạ lọt)
    # 2. F0.5-score cao nhất
    # 3. Recall cao nhất
    candidates.sort(key=lambda x: (x['fp'], -x['f05'], -x['recall']))
    best_opt = candidates[0]

    return best_candidate, best_opt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cpu', action='store_true', help='Force CPU')
    parser.add_argument('--min-recall', type=float, default=0.90, help='Minimum recall constraint')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    print(f"=== BẮT ĐẦU TỐI ƯU HÓA NGƯỠNG THEO LỚP (DEVICE: {device}) ===")

    samples = extract_validation_predictions(device)

    print("\n2. Đang chạy thuật toán tối ưu có ràng buộc cho từng lớp...")
    print(f"   Ràng buộc tối thiểu: Recall >= {args.min_recall * 100:.1f}%, Tối thiểu hóa FP (Impostor Leak)\n")

    results = {}
    config_output = {
        'metadata': {
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': 'VAIPE 2022 Validation Split (1943 ROIs)',
            'model': 'FGVC-PIM ResNet-50 7-class',
            'min_recall_constraint': args.min_recall
        },
        'default_threshold': {
            'min_confidence': 0.50,
            'min_margin': 0.00
        },
        'classes': {}
    }

    print(f"{'Target ID':<10} | {'Baseline (Tau, Delta)':<22} | {'FP Cũ':<7} | {'Opt (Tau, Delta)':<20} | {'FP Mới':<7} | {'Recall':<8} | {'Cải thiện'}")
    print("-" * 105)

    for cid in CLASSES:
        base, opt = optimize_class_threshold(samples, cid, min_recall=args.min_recall)
        results[cid] = {'baseline': base, 'optimized': opt}

        config_output['classes'][str(cid)] = {
            'class_id': int(cid),
            'min_confidence': float(round(opt['tau'], 2)),
            'min_margin': float(round(opt['delta'], 2)),
            'expected_recall': float(round(opt['recall'], 4)),
            'expected_precision': float(round(opt['precision'], 4)),
            'expected_impostors': int(opt['fp'])
        }

        base_str = f"({base['tau']:.2f}, {base['delta']:.2f})"
        opt_str = f"({opt['tau']:.2f}, {opt['delta']:.2f})"
        status = "✓ Triệt tiêu 100%" if opt['fp'] == 0 and base['fp'] > 0 else ("Giữ nguyên" if base['fp'] == 0 else f"Giảm {base['fp'] - opt['fp']} ca")
        print(f"ID {cid:<7} | {base_str:<22} | {base['fp']:<7} | {opt_str:<20} | {opt['fp']:<7} | {opt['recall']*100:.2f}% | {status}")

    # Ghi file cấu hình
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(config_output, indent=2), encoding='utf-8')
    print(f"\n3. Đã xuất cấu hình tối ưu thành công ra: {CONFIG_FILE}")

    total_base_fp = sum(r['baseline']['fp'] for r in results.values())
    total_opt_fp = sum(r['optimized']['fp'] for r in results.values())
    print(f"\n=== TỔNG KẾT TOÀN HỆ THỐNG ===")
    print(f"- Tổng số ca lọt thuốc sai loại (Impostors) trước tối ưu: {total_base_fp} ca")
    print(f"- Tổng số ca lọt thuốc sai loại sau tối ưu: {total_opt_fp} ca (Giảm {(total_base_fp - total_opt_fp)/total_base_fp*100:.1f}%)")


if __name__ == '__main__':
    main()
