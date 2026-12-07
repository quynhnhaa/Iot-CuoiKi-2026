"""Matched RepViT-M1.0 geometry / multiscale / attention-detail VAIPE11 experiments.
Validation only. Does not export, upload or change Pi deployment models.
"""
import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import timm
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
import train_mobilenet_vaipe_distillation as base

MODEL_NAME='repvit_m1_0.dist_450e_in1k'


def pooled_attention(features,scores):
    weights=F.softmax(scores.float().flatten(2),dim=-1).reshape_as(scores)
    pooled=(features.float()*weights).sum((2,3))
    return pooled,weights


def initial_for_variant(model,template):
    return {key:template[key].clone() for key in model.state_dict()}


class RepViTGeo(nn.Module):
    def __init__(self,num_classes,variant='baseline',pretrained=False):
        super().__init__()
        if variant not in ['baseline','multiscale','detail']:raise ValueError(variant)
        self.variant=variant
        self.backbone=timm.create_model(MODEL_NAME,pretrained=pretrained,num_classes=0,
            cache_dir=str(base.ROOT/'model/runs/pretrained_cache'))
        self.vis_proj=nn.Linear(448*2,512)
        self.vis_norm=nn.Sequential(nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2))
        self.geo_proj=nn.Sequential(nn.Linear(6,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,64),nn.LayerNorm(64),nn.GELU())
        self.fusion_norm=nn.LayerNorm(576);self.dropout=nn.Dropout(.25)
        self.classifier=base.architecture.CosineClassifier(576,num_classes)
        if variant!='baseline':
            self.early_proj=nn.Linear(112*2,512);self.mid_proj=nn.Linear(224*2,512)
        if variant=='detail':
            self.attention=nn.Conv2d(112,1,1)
            self.detail_proj=nn.Linear(112,512)
    @staticmethod
    def pool(x):return torch.cat([x.mean((2,3)),x.amax((2,3))],dim=1)
    def visual_features(self,image,return_attention=False):
        maps=self.backbone.forward_intermediates(image,indices=[1,2,3],intermediates_only=True)
        visual=self.vis_proj(self.pool(maps[-1]));terms=1;attention=None
        if self.variant!='baseline':
            visual=visual+self.early_proj(self.pool(maps[0]))+self.mid_proj(self.pool(maps[1]));terms=3
        if self.variant=='detail':
            detail,attention=pooled_attention(maps[0],self.attention(maps[0]))
            visual=visual+self.detail_proj(detail.to(visual.dtype));terms=4
        visual=self.vis_norm(visual/math.sqrt(terms))
        return (visual,attention) if return_attention else visual
    def forward(self,image,geometry):
        visual=self.visual_features(image)
        fused=torch.cat([visual,self.geo_proj(geometry)],dim=1)
        return self.classifier(self.dropout(self.fusion_norm(fused)))


def train_variant(variant,template,splits,classes,mean,std,args,device):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=RepViTGeo(len(classes),variant).to(device)
    model.load_state_dict(initial_for_variant(model,template),strict=True)
    head=[p for name,p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':3e-4},
        {'params':head,'lr':1e-3}],weight_decay=.01)
    counts=np.array([sum(int(r['class_id'])==int(c) for r in splits['train']) for c in classes])
    row_weights=[(1/counts[classes.index(int(r['class_id']))])**.45 for r in splits['train']]
    weights=torch.tensor((counts.max()/counts)**.35,dtype=torch.float32,device=device)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs*((len(splits['train'])+args.batch_size-1)//args.batch_size))
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not torch.cuda.is_bf16_supported())
    val=base.Views(splits['validation'],classes,mean,std,student=True,student_size=336)
    directory=args.output/variant;directory.mkdir();history=[];best=-1
    for epoch in range(args.epochs):
        start=time.perf_counter();model.train();total=0.;samples=0
        ds=base.Views(splits['train'],classes,mean,std,view=epoch%4,seed=args.seed,student=True,student_size=336)
        sampler=WeightedRandomSampler(row_weights,len(ds),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        for x,g,y,_ in base.loader(ds,args,sampler):
            x=x.to(device);g=g.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
            with base.autocast(device):z=model(x,g)
            loss=F.cross_entropy(z.float(),y,weight=weights,label_smoothing=.05)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();scheduler.step()
            total+=float(loss.detach())*len(y);samples+=len(y)
        logits,labels=base.outputs(model,val,args,device)
        metrics=base.classification_metrics(labels,logits.argmax(1),classes)
        record=dict(epoch=epoch+1,loss=total/samples,accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'],seconds=time.perf_counter()-start)
        history.append(record);improved=metrics['macro_f1']>best
        if improved:
            best=metrics['macro_f1']
            torch.save(dict(model=model.state_dict(),classes=classes,geo_mean=mean,geo_std=std,image_size=336,
                architecture='repvit_m1_0_geo',variant=variant,epoch=epoch+1,validation=metrics),directory/'best.pt')
        (directory/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(f"{variant} {epoch+1:02}/20 loss={record['loss']:.4f} acc={metrics['accuracy']:.4%} macroF1={metrics['macro_f1']:.4%} sec={record['seconds']:.1f}"+(' BEST' if improved else ''),flush=True)
    del optimizer;torch.cuda.empty_cache()
    state=torch.load(directory/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    evaluation={}
    for split in ['train','validation']:
        logits,labels=base.outputs(model,base.Views(splits[split],classes,mean,std,student=True,student_size=336),args,device)
        evaluation[split]=base.classification_metrics(labels,logits.argmax(1),classes)
        np.savez(directory/f'{split}_predictions.npz',logits=logits,labels=np.asarray(labels))
    assert evaluation['validation']==state['validation']
    assert len(history)==20 and state['validation']['macro_f1']==max(r['macro_f1'] for r in history)
    result=dict(parameters=sum(p.numel() for p in model.parameters()),selected_epoch=state['epoch'],
        checkpoint_mib=(directory/'best.pt').stat().st_size/1024**2,validation=evaluation['validation'],
        clean_train=evaluation['train'],pc_cpu_latency=base.cpu_latency(model,336))
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    del state,model;torch.cuda.empty_cache()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=base.ROOT/'model/runs/recognition/repvit_vaipe11_multiscale_detail_20261125')
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--gpu-memory-fraction',type=float,default=.22)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output must be new')
    args.epochs=20;args.views=4;args.teacher_batch=4;args.workers=2;args.seed=20261125;args.student_size=336
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    reference=json.loads((base.ROOT/'model/runs/recognition/mobilenet_vaipe11_336_20261125/comparison.json').read_text())
    saved=torch.load(base.TEACHER,map_location='cpu',weights_only=False)
    classes=[int(c) for c in saved['classes']];mean=np.asarray(saved['geo_mean'],np.float32);std=np.maximum(np.asarray(saved['geo_std'],np.float32),1e-5)
    assert base.digest(base.TEACHER)==reference['config']['teacher_sha256']
    splits,paths=base.read_splits(classes);assert {k:base.digest(v) for k,v in paths.items()}==reference['config']['split_sha256'];splits.pop('test');del saved
    # Official ImageNet pretrained checkpoint; shared template gives identical common tensors across variants.
    torch.manual_seed(args.seed)
    full=RepViTGeo(len(classes),'detail',pretrained=True)
    template=copy.deepcopy(full.state_dict())
    pretrained_cfg=full.backbone.pretrained_cfg;del full
    args.output.mkdir(parents=True)
    torch.save(template,args.output/'shared_initial_state.pt')
    config=vars(args).copy();config['output']=str(args.output)
    config.update(model_name=MODEL_NAME,pretrained_cfg=pretrained_cfg,classes=classes,
        counts={k:len(v) for k,v in splits.items()},split_sha256=reference['config']['split_sha256'],
        teacher_sha256=reference['config']['teacher_sha256'],validation_only=True,
        shared_initial_sha256=base.digest(args.output/'shared_initial_state.pt'),
        script_sha256=base.digest(Path(__file__)),base_trainer_sha256=base.digest(Path(base.__file__)),
        torch=torch.__version__,timm=timm.__version__,note='All3variants batch16; prior MobileNet batch32, so cross-backbone comparison also differs in batch/BN/step count. No reparameterization/export in this experiment.')
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('CONFIG',json.dumps(config),flush=True)
    results={'dinov2_teacher':reference['results']['dinov2_teacher'],'mobilenet_ce336':reference['results']['ce_only']}
    for variant in ['baseline','multiscale','detail']:
        results['repvit_'+variant]=train_variant(variant,template,splits,classes,mean,std,args,device)
        (args.output/'comparison.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
    print('COMPARISON',json.dumps({k:r['validation']['macro_f1'] for k,r in results.items()}),flush=True)


if __name__=='__main__':main()
