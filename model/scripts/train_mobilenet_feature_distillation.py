"""CE336 plus visual feature distillation, matched against existing CE336 4-view run.
No test evaluation or Pi bundle changes. Auxiliary adapter is training-only.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler
import train_mobilenet_vaipe_distillation as base


def feature_alignment_loss(student,teacher):
    return (1-F.cosine_similarity(student,teacher.detach(),dim=-1)).mean()


class FeatureViews(Dataset):
    def __init__(self,dataset,cache):
        self.dataset=dataset;self.cache=cache;self.student=dataset.student
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):
        image,geometry,label,_=self.dataset[index]
        return image,geometry,label,torch.from_numpy(self.cache[self.dataset.view,index].copy())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=base.ROOT/'model/runs/recognition/mobilenet_vaipe11_336_featurekd_20261125')
    parser.add_argument('--feature-weight',type=float,default=.5)
    parser.add_argument('--gpu-memory-fraction',type=float,default=.28)
    args=parser.parse_args()
    if args.output.exists():parser.error('Output must be new')
    if args.feature_weight<=0:parser.error('Feature weight must be positive')
    args.epochs=20;args.views=4;args.batch_size=32;args.teacher_batch=4;args.workers=2
    args.seed=20261125;args.student_size=336
    baseline=base.ROOT/'model/runs/recognition/mobilenet_vaipe11_336_20261125'
    reference=json.loads((baseline/'comparison.json').read_text())
    assert base.digest(Path(base.__file__))==reference['config']['environment']['script_sha256']
    saved=torch.load(base.TEACHER,map_location='cpu',weights_only=False)
    classes=[int(c) for c in saved['classes']]
    mean=np.asarray(saved['geo_mean'],np.float32);std=np.maximum(np.asarray(saved['geo_std'],np.float32),1e-5)
    splits,paths=base.read_splits(classes)
    assert {k:base.digest(v) for k,v in paths.items()}==reference['config']['split_sha256']
    assert base.digest(base.TEACHER)==reference['config']['teacher_sha256']
    splits.pop('test')  # Metadata audit only, never infer test images.
    args.output.mkdir(parents=True)
    config=vars(args).copy();config['output']=str(args.output)
    config.update(baseline=str(baseline),teacher_sha256=base.digest(base.TEACHER),
        split_sha256=reference['config']['split_sha256'],classes=classes,
        counts={k:len(v) for k,v in splits.items()},validation_only=True,
        objective='weighted smoothed CE + 0.5 * mean(1-cosine(adapter(student_visual),teacher_visual))',
        target='512d vis_proj GELU before dropout, teacher eval/frozen, same augmented336 pixels',
        adapter='512->512 linear bias=False, identity init, training-only; not used for inference',
        script_sha256=base.digest(Path(__file__)),trainer_sha256=base.digest(Path(base.__file__)),torch=torch.__version__)
    config['objective']=f'weighted smoothed CE + {args.feature_weight} * cosine_feature_loss'
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('CONFIG',json.dumps(config),flush=True)
    torch.set_num_threads(4)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.manual_seed(args.seed)
    initial_model=base.MobileNetGeo(len(classes),pretrained=True)
    initial=copy.deepcopy(initial_model.state_dict());del initial_model
    teacher=base.load_teacher(saved).to(device).eval();del saved
    cache=np.empty((args.views,len(splits['train']),512),np.float32)
    captured=[]
    handle=teacher.vis_proj[2].register_forward_hook(lambda module,inputs,output:captured.append(output.detach().float().cpu().numpy()))
    with torch.inference_mode():
        for view in range(args.views):
            start=time.perf_counter();captured.clear()
            dataset=base.Views(splits['train'],classes,mean,std,view=view,seed=args.seed)
            for x,g,y,_ in base.loader(dataset,args):
                with base.autocast(device):teacher(x.to(device),g.to(device))
            cache[view]=np.concatenate(captured)
            np.save(args.output/f'teacher_visual_view{view}.npy',cache[view])
            print('CACHE',view,'seconds',time.perf_counter()-start,flush=True)
    handle.remove();captured.clear();del teacher;torch.cuda.empty_cache()
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=base.MobileNetGeo(len(classes)).to(device);model.load_state_dict(initial);del initial
    # Avoid consuming the shared model RNG stream when creating auxiliary parameters.
    with torch.random.fork_rng(devices=[]):
        adapter=nn.Linear(512,512,bias=False);nn.init.eye_(adapter.weight)
    adapter=adapter.to(device)
    captured=[]
    handle=model.vis_proj[2].register_forward_hook(lambda module,inputs,output:captured.append(output))
    head=[p for n,p in model.named_parameters() if not n.startswith('backbone.')]
    optimizer=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':3e-4},
        {'params':head,'lr':1e-3},{'params':adapter.parameters(),'lr':1e-3}],weight_decay=.01)
    counts=np.array([sum(int(row['class_id'])==int(c) for row in splits['train']) for c in classes])
    row_weights=[(1/counts[classes.index(int(row['class_id']))])**.45 for row in splits['train']]
    weights=torch.tensor((counts.max()/counts)**.35,dtype=torch.float32,device=device)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs*((len(splits['train'])+args.batch_size-1)//args.batch_size))
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not torch.cuda.is_bf16_supported())
    val=base.Views(splits['validation'],classes,mean,std,student=True,student_size=336)
    directory=args.output/'feature_distilled';directory.mkdir()
    history=[];best=-1
    for epoch in range(args.epochs):
        start=time.perf_counter();model.train();adapter.train()
        ds=FeatureViews(base.Views(splits['train'],classes,mean,std,view=epoch%4,seed=args.seed,student=True,student_size=336),cache)
        sampler=WeightedRandomSampler(row_weights,len(ds),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        total=ce_total=feature_total=0.;samples=0
        for x,g,y,target in base.loader(ds,args,sampler):
            x=x.to(device);g=g.to(device);y=y.to(device);target=target.to(device)
            optimizer.zero_grad(set_to_none=True);captured.clear()
            with base.autocast(device):logits=model(x,g)
            visual=captured.pop()
            ce=F.cross_entropy(logits.float(),y,weight=weights,label_smoothing=.05)
            # FP32 loss/projection makes normalization stable under mixed precision.
            feature=feature_alignment_loss(adapter(visual.float()),target.float())
            loss=ce+args.feature_weight*feature
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();scheduler.step()
            total+=float(loss.detach())*len(y);ce_total+=float(ce.detach())*len(y);feature_total+=float(feature.detach())*len(y);samples+=len(y)
        # Remove capture during validation to avoid retaining all feature tensors.
        handle.remove();captured.clear()
        logits,labels=base.outputs(model,val,args,device)
        metrics=base.classification_metrics(labels,logits.argmax(1),classes)
        record=dict(epoch=epoch+1,loss=total/samples,ce_loss=ce_total/samples,feature_loss=feature_total/samples,
            accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'],seconds=time.perf_counter()-start)
        history.append(record)
        improved=metrics['macro_f1']>best
        if improved:
            best=metrics['macro_f1']
            torch.save(dict(model=model.state_dict(),classes=classes,geo_mean=mean,geo_std=std,image_size=336,
                architecture='mobilenet_v3_large_geo_meanmax',epoch=epoch+1,feature_weight=args.feature_weight,
                validation=metrics),directory/'best.pt')
            torch.save(adapter.state_dict(),directory/'training_adapter.pt')
        (directory/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(f"FEATURE_KD {epoch+1:02}/20 CE={record['ce_loss']:.4f} feature={record['feature_loss']:.4f} acc={metrics['accuracy']:.4%} F1={metrics['macro_f1']:.4%} sec={record['seconds']:.1f}"+(' BEST' if improved else ''),flush=True)
        handle=model.vis_proj[2].register_forward_hook(lambda module,inputs,output:captured.append(output))
    handle.remove();captured.clear();del cache,optimizer,adapter;torch.cuda.empty_cache()
    state=torch.load(directory/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    evaluation={}
    for split in ['train','validation']:
        logits,labels=base.outputs(model,base.Views(splits[split],classes,mean,std,student=True,student_size=336),args,device)
        evaluation[split]=base.classification_metrics(labels,logits.argmax(1),classes)
        np.savez(args.output/f'{split}_predictions.npz',logits=logits,labels=np.asarray(labels))
    assert evaluation['validation']==state['validation']
    result=dict(parameters=sum(p.numel() for p in model.parameters()),selected_epoch=state['epoch'],
        checkpoint_mib=(directory/'best.pt').stat().st_size/1024**2,validation=evaluation['validation'],
        clean_train=evaluation['train'],pc_cpu_latency=base.cpu_latency(model,336),training_only_adapter_parameters=512*512)
    results={'dinov2_teacher':reference['results']['dinov2_teacher'],'ce_4views':reference['results']['ce_only'],'feature_distilled':result}
    (args.output/'comparison.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
    print('COMPARISON',json.dumps({k:r['validation']['macro_f1'] for k,r in results.items()}),flush=True)


if __name__=='__main__':main()
