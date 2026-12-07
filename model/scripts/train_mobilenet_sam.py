"""MobileNet CE336 + SAM(AdamW), validation only; Pi models untouched."""
import argparse
import copy
import json
import random
import time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
import train_mobilenet_vaipe_distillation as b


@torch.no_grad()
def perturb_weights(parameters,rho):
    parameters=[p for p in parameters if p.grad is not None]
    norm=torch.linalg.vector_norm(torch.stack([p.grad.float().norm() for p in parameters])) if parameters else torch.tensor(0.)
    if not torch.isfinite(norm):raise FloatingPointError('Non-finite SAM gradient')
    saved=[(p,p.detach().clone()) for p in parameters]
    for p,_ in saved:p.add_(p.grad*(rho/(norm+1e-12)))
    return saved


@torch.no_grad()
def restore_weights(saved):
    for p,original in saved:p.copy_(original)


@contextmanager
def preserve_bn_buffers(model):
    buffers=[]
    for m in model.modules():
        if isinstance(m,nn.modules.batchnorm._BatchNorm):
            for name in ['running_mean','running_var','num_batches_tracked']:
                value=getattr(m,name,None)
                if value is not None:buffers.append((value,value.clone()))
    try:yield
    finally:
        with torch.no_grad():
            for value,original in buffers:value.copy_(original)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=b.ROOT/'model/runs/recognition/mobilenet336_sam_20261125')
    parser.add_argument('--rho',type=float,default=.05)
    parser.add_argument('--gpu-memory-fraction',type=float,default=.12)
    args=parser.parse_args()
    if args.output.exists():parser.error('Use a fresh output directory')
    if args.rho<0:parser.error('rho must be nonnegative')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        if not torch.cuda.is_bf16_supported():raise RuntimeError('This experiment requires BF16 GPU; no unverified FP16 scaler path')
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.set_num_threads(4)
    args.seed=20261125;args.batch_size=32;args.teacher_batch=4;args.workers=2;args.epochs=20;args.views=4;args.student_size=336
    reference=json.loads((b.ROOT/'model/runs/recognition/mobilenet_vaipe11_336_20261125/comparison.json').read_text())
    assert b.digest(Path(b.__file__))==reference['config']['environment']['script_sha256']
    saved=torch.load(b.TEACHER,map_location='cpu',weights_only=False)
    assert b.digest(b.TEACHER)==reference['config']['teacher_sha256']
    classes=saved['classes'];mean=np.asarray(saved['geo_mean'],np.float32);std=np.maximum(np.asarray(saved['geo_std'],np.float32),1e-5)
    splits,paths=b.read_splits(classes);assert {k:b.digest(v) for k,v in paths.items()}==reference['config']['split_sha256'];splits.pop('test');del saved
    args.output.mkdir(parents=True)
    config=vars(args).copy();config['output']=str(args.output)
    config.update(split_sha256=reference['config']['split_sha256'],teacher_sha256=reference['config']['teacher_sha256'],
        counts={k:len(v) for k,v in splits.items()},script_sha256=b.digest(Path(__file__)),base_sha256=b.digest(Path(b.__file__)),torch=torch.__version__,
        objective='SAM nonadaptive rho0.05 on weighted smoothed CE, AdamW same groups/LRs as CE336',
        bn='Both forwards use batch stats; second forward buffers restored after backward, only first pass commits BN updates',
        dropout='replay CPU/CUDA RNG for second pass, so same dropout masks; RNG stream advances once per batch',validation_only=True)
    config['objective']=f'SAM nonadaptive rho{args.rho} on weighted smoothed CE, AdamW'
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    torch.manual_seed(args.seed)
    initial=b.MobileNetGeo(len(classes),pretrained=True).state_dict();initial=copy.deepcopy(initial)
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=b.MobileNetGeo(len(classes)).to(device);model.load_state_dict(initial);del initial
    head=[p for name,p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':3e-4},{'params':head,'lr':1e-3}],weight_decay=.01)
    counts=np.array([sum(int(row['class_id'])==int(c) for row in splits['train']) for c in classes])
    row_weights=[(1/counts[classes.index(int(row['class_id']))])**.45 for row in splits['train']]
    weights=torch.tensor((counts.max()/counts)**.35,dtype=torch.float32,device=device)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=20*((len(splits['train'])+31)//32))
    val=b.Views(splits['validation'],classes,mean,std,student=True,student_size=336)
    best=-1.;history=[]
    print('CONFIG',json.dumps(config),flush=True)
    for epoch in range(20):
        model.train();start=time.perf_counter();total=robust=0.;samples=0
        ds=b.Views(splits['train'],classes,mean,std,view=epoch%4,seed=args.seed,student=True,student_size=336)
        sampler=WeightedRandomSampler(row_weights,len(ds),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        for x,g,y,_ in b.loader(ds,args,sampler):
            x=x.to(device);g=g.to(device);y=y.to(device);optimizer.zero_grad(set_to_none=True)
            cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None
            with b.autocast(device):z=model(x,g)
            loss=F.cross_entropy(z.float(),y,weight=weights,label_smoothing=.05);loss.backward()
            perturbed=perturb_weights(model.parameters(),args.rho);optimizer.zero_grad(set_to_none=True)
            # Reuse stochastic dropout masks for the sharpness calculation.
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:torch.cuda.set_rng_state(cuda_rng)
            try:
                with preserve_bn_buffers(model):
                    with b.autocast(device):z2=model(x,g)
                    loss2=F.cross_entropy(z2.float(),y,weight=weights,label_smoothing=.05);loss2.backward()
            finally:restore_weights(perturbed)
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise FloatingPointError('Non-finite second gradient')
            optimizer.step();scheduler.step()
            total+=float(loss.detach())*len(y);robust+=float(loss2.detach())*len(y);samples+=len(y)
        logits,labels=b.outputs(model,val,args,device);metrics=b.classification_metrics(labels,logits.argmax(1),classes)
        record=dict(epoch=epoch+1,loss=total/samples,perturbed_loss=robust/samples,accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'],seconds=time.perf_counter()-start)
        history.append(record);improved=metrics['macro_f1']>best
        if improved:
            best=metrics['macro_f1']
            torch.save(dict(model=model.state_dict(),classes=classes,geo_mean=mean,geo_std=std,image_size=336,architecture='mobilenet_v3_large_geo_meanmax',epoch=epoch+1,rho=args.rho,validation=metrics),args.output/'best.pt')
        (args.output/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(f"SAM {epoch+1:02}/20 loss={record['loss']:.4f} perturbed={record['perturbed_loss']:.4f} acc={metrics['accuracy']:.4%} F1={metrics['macro_f1']:.4%} sec={record['seconds']:.1f}"+(' BEST' if improved else ''),flush=True)
    state=torch.load(args.output/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    evaluation={}
    for split in ['train','validation']:
        z,y=b.outputs(model,b.Views(splits[split],classes,mean,std,student=True,student_size=336),args,device)
        evaluation[split]=b.classification_metrics(y,z.argmax(1),classes)
        np.savez(args.output/f'{split}_predictions.npz',logits=z,labels=y)
    assert evaluation['validation']==state['validation']
    result=dict(parameters=sum(p.numel() for p in model.parameters()),selected_epoch=state['epoch'],validation=evaluation['validation'],clean_train=evaluation['train'],pc_cpu_latency=b.cpu_latency(model,336))
    results={'dinov2_teacher':reference['results']['dinov2_teacher'],'ce336':reference['results']['ce_only'],'sam336':result}
    (args.output/'comparison.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
    print('COMPARISON',json.dumps({k:r['validation']['macro_f1'] for k,r in results.items()}),flush=True)


if __name__=='__main__':main()
