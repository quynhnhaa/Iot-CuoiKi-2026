"""DINOv2-S336 then MobileCLIP2-S0 native256 + geometry; validation-only."""
import argparse
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import WeightedRandomSampler
from torchvision import transforms
import timm
import open_clip
import train_mobilenet_vaipe_distillation as b


class EncoderViews(b.Views):
    def __init__(self,*args,encoder='dinov2_small',**kw):
        super().__init__(*args,student=True,student_size=336,**kw)
        if encoder=='mobileclip2_s0':
            self.base=transforms.Compose([transforms.Lambda(b.architecture.pad_to_square),transforms.Resize((256,256),interpolation=transforms.InterpolationMode.BILINEAR)])
            self.tensor=transforms.ToTensor()


class SmallEncoderGeo(nn.Module):
    def __init__(self,encoder,num_classes,pretrained=False):
        super().__init__();self.encoder=encoder
        cache=str(b.ROOT/'model/runs/pretrained_cache')
        if encoder=='dinov2_small':
            self.backbone=timm.create_model('vit_small_patch14_dinov2.lvd142m',pretrained=pretrained,num_classes=0,img_size=336,cache_dir=cache)
            self.backbone.requires_grad_(False)
            for block in self.backbone.blocks[-6:]:block.requires_grad_(True)
            self.backbone.norm.requires_grad_(True)
            width=384*3
        elif encoder=='mobileclip2_s0':
            # Construct official OpenCLIP architecture/load checkpoint; retain only image encoder.
            full=open_clip.create_model('MobileCLIP2-S0',pretrained='dfndr2b' if pretrained else None,cache_dir=cache)
            self.backbone=full.visual;del full;gc.collect()
            width=512
        else:raise ValueError(encoder)
        self.vis_proj=nn.Sequential(nn.Linear(width,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2))
        self.geo_proj=nn.Sequential(nn.Linear(6,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,64),nn.LayerNorm(64),nn.GELU())
        self.fusion_norm=nn.LayerNorm(576);self.dropout=nn.Dropout(.25)
        self.classifier=b.architecture.CosineClassifier(576,num_classes)
    def forward(self,image,geometry):
        if self.encoder=='dinov2_small':
            tokens=self.backbone.forward_features(image)
            patches=tokens[:,self.backbone.num_prefix_tokens:]
            visual=torch.cat([tokens[:,0],patches.mean(1),patches.amax(1)],dim=1)
        else:visual=self.backbone(image)
        fused=torch.cat([self.vis_proj(visual),self.geo_proj(geometry)],dim=1)
        return self.classifier(self.dropout(self.fusion_norm(fused)))


def train(encoder,splits,classes,mean,std,args,device):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=SmallEncoderGeo(encoder,len(classes),pretrained=True).to(device)
    params=[p for p in model.backbone.parameters() if p.requires_grad]
    head=[p for name,p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer=torch.optim.AdamW([{'params':params,'lr':3e-5},{'params':head,'lr':3e-4}],weight_decay=.01)
    counts=np.array([sum(int(r['class_id'])==int(c) for r in splits['train']) for c in classes])
    row_weights=[(1/counts[classes.index(int(row['class_id']))])**.45 for row in splits['train']]
    weights=torch.tensor((counts.max()/counts)**.35,dtype=torch.float32,device=device)
    steps_per_epoch=(len(splits['train'])+args.batch_size*args.accumulate-1)//(args.batch_size*args.accumulate)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=20*steps_per_epoch)
    val=EncoderViews(splits['validation'],classes,mean,std,encoder=encoder)
    directory=args.output/encoder;directory.mkdir()
    provenance=dict(encoder=encoder,parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        image_size=336 if encoder=='dinov2_small' else 256,pretrained='timm/vit_small_patch14_dinov2.lvd142m' if encoder=='dinov2_small' else 'timm/MobileCLIP2-S0-OpenCLIP (dfndr2b)',
        normalization='ImageNet mean/std' if encoder=='dinov2_small' else 'RGB [0,1], mean0/std1',
        trainable_backbone='last6blocks+norm' if encoder=='dinov2_small' else 'all image encoder; no text model',
        padding='pad preserving aspect; no center crop; augmentation after resize')
    torch.save(model.state_dict(),directory/'initial.pt');provenance['initial_sha256']=b.digest(directory/'initial.pt')
    (directory/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('MODEL',json.dumps(provenance),flush=True)
    history=[];best=-1
    for epoch in range(20):
        start=time.perf_counter();model.train();total=0.;samples=0;optimizer.zero_grad(set_to_none=True)
        ds=EncoderViews(splits['train'],classes,mean,std,encoder=encoder,view=epoch%4,seed=args.seed)
        sampler=WeightedRandomSampler(row_weights,len(ds),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        data=b.loader(ds,args,sampler);num_batches=len(data)
        for step,(x,g,y,_) in enumerate(data):
            x=x.to(device);g=g.to(device);y=y.to(device)
            # Each effective batch: weight microbatch CE by its sample count (last group handled).
            group_start=(step//args.accumulate)*args.accumulate
            group_samples=min(args.batch_size*args.accumulate,len(ds)-group_start*args.batch_size)
            with b.autocast(device):z=model(x,g)
            loss=F.cross_entropy(z.float(),y,weight=weights,label_smoothing=.05)
            (loss*(len(y)/group_samples)).backward()
            if (step+1)%args.accumulate==0 or step+1==num_batches:
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise FloatingPointError('Nonfinite gradient')
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            total+=float(loss.detach())*len(y);samples+=len(y)
        z,y=b.outputs(model,val,args,device);metrics=b.classification_metrics(y,z.argmax(1),classes)
        record=dict(epoch=epoch+1,loss=total/samples,accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'],seconds=time.perf_counter()-start)
        history.append(record);improved=metrics['macro_f1']>best
        if improved:
            best=metrics['macro_f1']
            torch.save(dict(model=model.state_dict(),encoder=encoder,classes=classes,geo_mean=mean,geo_std=std,
                image_size=provenance['image_size'],architecture='small_encoder_geo',epoch=epoch+1,validation=metrics),directory/'best.pt')
        (directory/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(f"{encoder} {epoch+1:02}/20 loss={record['loss']:.4f} acc={metrics['accuracy']:.4%} F1={metrics['macro_f1']:.4%} sec={record['seconds']:.1f}"+(' BEST' if improved else ''),flush=True)
    state=torch.load(directory/'best.pt',map_location='cpu',weights_only=False);model.load_state_dict(state['model'])
    evaluation={}
    for split in ['train','validation']:
        z,y=b.outputs(model,EncoderViews(splits[split],classes,mean,std,encoder=encoder),args,device)
        evaluation[split]=b.classification_metrics(y,z.argmax(1),classes)
        np.savez(directory/f'{split}_predictions.npz',logits=z,labels=y)
    assert evaluation['validation']==state['validation']
    result=dict(**provenance,selected_epoch=state['epoch'],checkpoint_mib=(directory/'best.pt').stat().st_size/1024**2,
        validation=evaluation['validation'],clean_train=evaluation['train'],pc_cpu_latency=b.cpu_latency(model,provenance['image_size']))
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    del model,state,optimizer;gc.collect();torch.cuda.empty_cache()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=b.ROOT/'model/runs/recognition/dinosmall_mobileclip2_vaipe11_20261125')
    parser.add_argument('--batch-size',type=int,default=8);parser.add_argument('--accumulate',type=int,default=4)
    parser.add_argument('--gpu-memory-fraction',type=float,default=.15)
    args=parser.parse_args()
    if args.output.exists():parser.error('Fresh output required')
    args.seed=20261125;args.workers=2;args.teacher_batch=4
    torch.set_num_threads(4);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':
        if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 required for this experiment')
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    ref=json.loads((b.ROOT/'model/runs/recognition/mobilenet_vaipe11_336_20261125/comparison.json').read_text())
    saved=torch.load(b.TEACHER,map_location='cpu',weights_only=False);assert b.digest(b.TEACHER)==ref['config']['teacher_sha256']
    classes=saved['classes'];mean=np.asarray(saved['geo_mean'],np.float32);std=np.maximum(np.asarray(saved['geo_std'],np.float32),1e-5)
    splits,paths=b.read_splits(classes);assert {k:b.digest(v) for k,v in paths.items()}==ref['config']['split_sha256'];splits.pop('test');del saved
    args.output.mkdir(parents=True)
    config=vars(args).copy();config['output']=str(args.output)
    config.update(script_sha256=b.digest(Path(__file__)),base_sha256=b.digest(Path(b.__file__)),
        teacher_sha256=ref['config']['teacher_sha256'],split_sha256=ref['config']['split_sha256'],counts={k:len(v) for k,v in splits.items()},
        epochs=20,views=4,backbone_lr=3e-5,head_lr=3e-4,validation_only=True,torch=torch.__version__,timm=timm.__version__,open_clip=open_clip.__version__,
        caveat='Different native preprocessing, frozen blocks and microbatch8 accumulation4 vs priorCNNbatch32. Weighted CE averaged per microbatch; not numerically identical to global weighted CE. BatchNorm sees8 in MobileCLIP. Model-specific comparison, not isolated backbone ablation.')
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    results={'dinov2_base':ref['results']['dinov2_teacher'],'mobilenet_ce336':ref['results']['ce_only']}
    for encoder in ['dinov2_small','mobileclip2_s0']:
        results[encoder]=train(encoder,splits,classes,mean,std,args,device)
        (args.output/'comparison.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
    print('COMPARISON',json.dumps({k:r['validation']['macro_f1'] for k,r in results.items()}),flush=True)


if __name__=='__main__':main()
