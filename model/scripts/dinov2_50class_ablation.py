"""Controlled continuation experiments; selection uses validation only, never test.

Trusted local checkpoints only: torch.load(..., weights_only=False) is required
for the original checkpoint's numpy geometry statistics.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from train_recognition_50class import (
    ROOT, DATA_DIR, VAIPE50Dataset, evaluate_model, load_50_classes, set_seed,
)
from train_recognition_dinov2_scale_v3 import ScaleAwareDINOv2, pad_to_square

SOURCE = ROOT / 'model/runs/recognition/dinov2_scale_aware_50class/best.pt'
OUTPUT = ROOT / 'model/runs/recognition/dinov2_50class_ablation_20261124'


@dataclass(frozen=True)
class Experiment:
    name: str = 'schedule'
    epochs: int = 12  # additional epochs, all runs start from the SAME 12-epoch checkpoint
    image_size: int = 336
    batch_size: int = 8
    effective_batch_size: int = 32
    workers: int = 2
    seed: int = 20261124
    balance: str = 'both'  # both / sampler / weighted / balanced_softmax
    warmup_epochs: int = 1
    backbone_lr: float = 5e-6
    head_lr: float = 5e-5
    smoothing: float = 0.05
    contrastive_weight: float = 0.
    attention: bool = False
    use_geometry: bool = True
    patience: int = 6


def experiments(batch_size=8, epochs=12):
    base = Experiment(batch_size=batch_size, epochs=epochs)
    return {c.name: c for c in [
        base,
        replace(base, name='sampler_only', balance='sampler'),
        replace(base, name='weighted_only', balance='weighted'),
        replace(base, name='balanced_softmax', balance='balanced_softmax', smoothing=0.),
        replace(base, name='resolution448', image_size=448),
        replace(base, name='supcon', contrastive_weight=0.1),
        replace(base, name='attention', attention=True),
        replace(base, name='no_geometry', use_geometry=False),
    ]}


def geometry_input(geo, enabled):
    return geo if enabled else torch.zeros_like(geo)


def classification_loss(logits, labels, counts, mode, smoothing=0.05):
    counts = counts.to(device=logits.device, dtype=torch.float32)
    if mode == 'balanced_softmax':
        return F.cross_entropy(logits.float() + counts.log(), labels, label_smoothing=smoothing)
    weights = (counts.max() / counts).pow(0.30) if mode in ('both', 'weighted') else None
    if mode not in ('both', 'weighted', 'sampler'):
        raise ValueError(f'Unknown balance mode: {mode}')
    return F.cross_entropy(logits.float(), labels, weight=weights, label_smoothing=smoothing)


def supervised_contrastive_loss(features, labels, temperature=0.1):
    """Two or more augmented views per sample; self-pairs are excluded."""
    b, views, dim = features.shape
    z = F.normalize(features.float().reshape(b * views, dim), dim=-1)
    repeated_labels = labels.repeat_interleave(views)
    off_diag = ~torch.eye(b * views, device=z.device, dtype=torch.bool)
    positive = repeated_labels[:, None].eq(repeated_labels[None, :]) & off_diag
    logits = z @ z.T / temperature
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    log_prob = logits - torch.logsumexp(logits.masked_fill(~off_diag, -torch.inf), dim=1, keepdim=True)
    per_anchor = -(log_prob.masked_fill(~positive, 0).sum(1) / positive.sum(1).clamp_min(1))
    return per_anchor[positive.any(1)].mean()


def audit_splits(data_dir=DATA_DIR, splits=('train', 'validation', 'test')):
    """Inspect manifests, missing crops, group/image leakage; no test pixels read."""
    result, groups, images = {}, {}, {}
    for split in splits:
        path = Path(data_dir) / f'{split}.csv'
        rows = list(csv.DictReader(path.open()))
        groups[split] = {r['group_id'] for r in rows}
        images[split] = {r['image_id'] for r in rows}
        counts = {}
        for r in rows:
            counts[r['class_id']] = counts.get(r['class_id'], 0) + 1
        result[split] = dict(rows=len(rows), groups=len(groups[split]), classes=len(counts),
                             counts=counts, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             missing_crops=sum(not (ROOT / r['crop_path']).is_file() for r in rows))
    for i, a in enumerate(splits):
        for b in splits[i+1:]:
            if groups[a] & groups[b]:
                raise ValueError(f'Overlapping group_id: {a}/{b}')
            if images[a] & images[b]:
                raise ValueError(f'Overlapping image_id: {a}/{b}')
    return result


class ExperimentDataset(Dataset):
    def __init__(self, split, classes, checkpoint, config):
        self.ds = VAIPE50Dataset(split, classes, 'dinov2', checkpoint['geo_mean'], checkpoint['geo_std'])
        self.rows = self.ds.rows
        self.two_views = split == 'train' and config.contrastive_weight > 0
        aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
               transforms.RandomRotation(15),
               transforms.ColorJitter(brightness=.1, contrast=.1, saturation=.08)] if split == 'train' else []
        self.ds.transform = transforms.Compose([
            transforms.Lambda(pad_to_square),
            transforms.Resize((config.image_size, config.image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            *aug, transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, index):
        image, geo, label = self.ds[index]
        if self.two_views:
            other, _, _ = self.ds[index]
            image = torch.stack([image, other])
        return image, geo, label


class AblationModel(ScaleAwareDINOv2):
    def __init__(self, classes, config):
        super().__init__(len(classes), unfreeze_blocks=6)
        self.use_geometry = config.use_geometry
        self.attention_enabled = config.attention
        if config.attention:
            self.patch_attention = nn.Linear(768, 1)
            nn.init.zeros_(self.patch_attention.weight)
            nn.init.zeros_(self.patch_attention.bias)

    def encode(self, image, geo):
        feats = self.backbone.forward_features(image)
        patches = feats['x_norm_patchtokens']
        pooled = patches.mean(1)
        if self.attention_enabled:
            weights = self.patch_attention(patches).softmax(dim=1)
            pooled = (weights * patches).sum(1)
        visual = self.vis_proj(torch.cat([feats['x_norm_clstoken'], pooled, patches.max(1).values], dim=-1))
        geometry = self.geo_proj(geometry_input(geo, self.use_geometry))
        return self.fusion_norm(torch.cat([visual, geometry], dim=-1))

    def forward(self, image, geo):
        return self.classifier(self.dropout(self.encode(image, geo)))


def load_model(checkpoint, config, device):
    model = AblationModel(checkpoint['classes'], config)
    missing, unexpected = model.load_state_dict(checkpoint['model'], strict=False)
    allowed = {'patch_attention.weight', 'patch_attention.bias'} if config.attention else set()
    if not set(missing).issubset(allowed) or unexpected:
        raise ValueError(f'Incompatible checkpoint: {missing=}, {unexpected=}')
    return model.to(device)


def write_json(path, value):
    temp = Path(str(path) + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def train(config: Experiment, output_root=OUTPUT, max_batches=None):
    """A run is immutable: existing names are rejected. max_batches is smoke-only."""
    if config.image_size % 14 or config.epochs < 1 or config.batch_size < 1:
        raise ValueError('image_size must be multiple of 14; epochs and batch_size positive')
    if config.effective_batch_size % config.batch_size:
        raise ValueError('effective_batch_size must be divisible by batch_size')
    audit = audit_splits()
    if any(v['missing_crops'] for v in audit.values()):
        raise FileNotFoundError('Missing ROI crops; inspect audit_splits()')
    set_seed(config.seed)
    run_dir = Path(output_root) / config.name
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(SOURCE, map_location='cpu', weights_only=False)
    if checkpoint['classes'] != load_50_classes():
        raise ValueError('Source checkpoint class order differs from manifests')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.bfloat16 if device.type == 'cuda' and torch.cuda.is_bf16_supported() else torch.float16
    smoke = max_batches is not None
    write_json(run_dir/'config.json', dict(**asdict(config), source=str(SOURCE), source_epoch=int(checkpoint['epoch'])+1,
               source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               manifest_audit=audit, smoke_only=smoke, torch_version=torch.__version__, device=str(device)))
    train_ds = ExperimentDataset('train', checkpoint['classes'], checkpoint, config)
    val_ds = ExperimentDataset('validation', checkpoint['classes'], checkpoint, config)
    counts_map = {c: sum(int(r['class_id']) == c for r in train_ds.rows) for c in checkpoint['classes']}
    counts = torch.tensor([counts_map[c] for c in checkpoint['classes']], device=device, dtype=torch.float32)
    sampler = None
    if config.balance in ('both','sampler'):
        sampler = WeightedRandomSampler([counts_map[int(r['class_id'])] ** -.45 for r in train_ds.rows], len(train_ds), True)
    loader = DataLoader(train_ds, batch_size=config.batch_size, sampler=sampler, shuffle=sampler is None,
                        num_workers=config.workers, pin_memory=device.type=='cuda')
    val_loader = DataLoader(val_ds, batch_size=config.batch_size, num_workers=config.workers)
    model = load_model(checkpoint, config, device)
    del checkpoint['model']
    backbone, head = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (backbone if name.startswith('backbone.') else head).append(p)
    optimizer = torch.optim.AdamW([{'params':backbone,'lr':config.backbone_lr},
                                  {'params':head,'lr':config.head_lr}], weight_decay=.01)
    accumulation = config.effective_batch_size // config.batch_size
    batches = min(len(loader), max_batches) if smoke else len(loader)
    updates_per_epoch = math.ceil(batches / accumulation)
    total_updates = config.epochs * updates_per_epoch
    warmup = min(config.warmup_epochs * updates_per_epoch, max(0, total_updates-1))
    def lr_factor(step):
        if step < warmup:
            return (step+1)/max(1,warmup)
        progress = min(1., (step-warmup)/max(1,total_updates-warmup-1))
        return .05 + .95 * .5 * (1+math.cos(math.pi*progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler('cuda', enabled=device.type=='cuda' and dtype==torch.float16)
    best, history, stale = -1., [], 0
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        for epoch in range(config.epochs):
            t0=time.monotonic(); model.train(); optimizer.zero_grad(set_to_none=True)
            total_loss=0.; seen=0
            for batch_index, (images, geos, labels) in enumerate(loader):
                if batch_index >= batches: break
                images, geos, labels = images.to(device), geos.to(device), labels.to(device)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type=='cuda'):
                    if config.contrastive_weight:
                        n, views, ch, h, w = images.shape
                        embeddings = model.encode(images.reshape(n*views,ch,h,w), geos.repeat_interleave(views,0))
                        logits=model.classifier(model.dropout(embeddings))
                        ce=classification_loss(logits,labels.repeat_interleave(views),counts,config.balance,config.smoothing)
                        loss=ce + config.contrastive_weight*supervised_contrastive_loss(embeddings.reshape(n,views,-1),labels)
                    else:
                        loss=classification_loss(model(images,geos),labels,counts,config.balance,config.smoothing)
                if not torch.isfinite(loss): raise FloatingPointError('Non-finite training loss')
                # Correctly normalize the final, potentially shorter accumulation window.
                window_start=(batch_index//accumulation)*accumulation
                window=min(accumulation,batches-window_start)
                scaler.scale(loss/window).backward()
                total_loss+=float(loss.detach())*len(labels); seen+=len(labels)
                if (batch_index+1)%accumulation==0 or batch_index+1==batches:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                    scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True); scheduler.step()
            eval_loader = [next(iter(val_loader))] if smoke else val_loader
            metrics=evaluate_model(model,eval_loader,checkpoint['classes'],device,dtype,True,False)
            row=dict(epoch=epoch+1, train_loss=total_loss/seen, val_acc=metrics['top1_acc'],
                     val_macro_f1=metrics['macro_f1'],seconds=time.monotonic()-t0,backbone_lr=optimizer.param_groups[0]['lr'])
            history.append(row); write_json(run_dir/'history.json',history)
            if metrics['macro_f1'] > best:
                best=metrics['macro_f1']; stale=0
                torch.save(dict(model=model.state_dict(), classes=checkpoint['classes'], geo_mean=checkpoint['geo_mean'],
                    geo_std=checkpoint['geo_std'], epoch=epoch+1,config=asdict(config)),run_dir/'best.pt')
                write_json(run_dir/'best_validation.json',metrics)
            else: stale+=1
            print(f"{config.name} {epoch+1}/{config.epochs} loss={row['train_loss']:.4f} val_acc={row['val_acc']:.4%} macro_f1={row['val_macro_f1']:.4%} {row['seconds']:.1f}s",flush=True)
            if stale>=config.patience: break
        best_ckpt=torch.load(run_dir/'best.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(best_ckpt['model']); del best_ckpt
        val=evaluate_model(model,eval_loader if smoke else val_loader,checkpoint['classes'],device,dtype,True,True)
        result=dict(name=config.name,smoke_only=smoke,validation=val,history=history,seconds=time.monotonic()-start,
                    peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20 if device.type=='cuda' else None,
                    checkpoint=str(run_dir/'best.pt'))
        write_json(run_dir/'result.json',result)
        return result
    finally:
        del model,optimizer
        if device.type=='cuda': torch.cuda.empty_cache()


def evaluate_selected(run_dir, confirmation):
    """Explicit final test operation; training never calls this function."""
    if confirmation != 'FINAL_TEST':
        raise ValueError('Pass FINAL_TEST only after locking the validation-selected configuration')
    run_dir=Path(run_dir)
    if (run_dir/'test_result.json').exists(): raise FileExistsError('Test was already evaluated for this run')
    metadata=json.loads((run_dir/'config.json').read_text())
    if metadata['smoke_only']: raise ValueError('Smoke run cannot be evaluated on test')
    config=Experiment(**{k:metadata[k] for k in Experiment.__dataclass_fields__})
    checkpoint=torch.load(run_dir/'best.pt',map_location='cpu',weights_only=False)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=load_model(checkpoint,config,device)
    ds=ExperimentDataset('test',checkpoint['classes'],checkpoint,config)
    loader=DataLoader(ds,batch_size=config.batch_size,num_workers=config.workers)
    dtype=torch.bfloat16 if device.type=='cuda' and torch.cuda.is_bf16_supported() else torch.float16
    result=evaluate_model(model,loader,checkpoint['classes'],device,dtype,True,True)
    write_json(run_dir/'test_result.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',choices=list(experiments()),default='schedule')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--output-root',type=Path,default=OUTPUT)
    args=p.parse_args()
    cfg=experiments(args.batch_size,args.epochs)[args.experiment]
    if args.smoke: cfg=replace(cfg,name=cfg.name+'_smoke',epochs=1,workers=0)
    train(cfg,args.output_root,max_batches=2 if args.smoke else None)
