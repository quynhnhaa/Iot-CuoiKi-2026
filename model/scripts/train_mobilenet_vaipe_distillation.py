"""Matched CE vs KD MobileNetV3-Large+geometry on VAIPE11; preserves existing Pi bundle."""
import argparse
import copy
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
from torchvision import models,transforms
from PIL import Image
import train_recognition_dinov2_scale_v3 as architecture

ROOT=Path(__file__).resolve().parents[2]
TEACHER=ROOT/'model/runs/recognition/dinov2_scale_aware_11class_v3/best.pt'
ROI=ROOT/'data/processed/vaipe/recognition/yolov7_rois'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def distillation_loss(student,teacher,labels,alpha=.5,temperature=4.,weight=None,label_smoothing=0.):
    if not 0<=alpha<=1 or temperature<=0:raise ValueError('Invalid KD parameters')
    ce=F.cross_entropy(student,labels,weight=weight,label_smoothing=label_smoothing)
    kd=F.kl_div(F.log_softmax(student/temperature,-1),F.softmax(teacher.detach()/temperature,-1),reduction='batchmean')*temperature**2
    return (1-alpha)*ce+alpha*kd


def audit_groups(splits):
    groups={name:{r['group_id'] for r in rows} for name,rows in splits.items()}
    for a in groups:
        for b in groups:
            if a<b and groups[a]&groups[b]:raise ValueError(f'group overlap: {a}/{b}')
    return {k:len(v) for k,v in groups.items()}


def classification_metrics(labels,preds,classes):
    cm=np.zeros((len(classes),len(classes)),dtype=np.int64)
    for y,p in zip(labels,preds):cm[int(y),int(p)]+=1
    details={}
    for i,c in enumerate(classes):
        tp=int(cm[i,i]);n=int(cm[i].sum());pred=int(cm[:,i].sum())
        precision=tp/pred if pred else 0.;recall=tp/n if n else 0.
        details[str(c)]=dict(support=n,precision=precision,recall=recall,f1=2*tp/(n+pred) if n+pred else 0.)
    return dict(accuracy=float(np.trace(cm)/cm.sum()) if cm.sum() else 0.,
                macro_f1=float(np.mean([x['f1'] for x in details.values()])),per_class=details,confusion_matrix=cm.tolist())


class MobileNetGeo(nn.Module):
    def __init__(self,num_classes,pretrained=False):
        super().__init__()
        weights=models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        self.backbone=models.mobilenet_v3_large(weights=weights).features
        self.vis_proj=nn.Sequential(nn.Linear(960*2,512),nn.LayerNorm(512),nn.GELU(),nn.Dropout(.2))
        self.geo_proj=nn.Sequential(nn.Linear(6,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,64),nn.LayerNorm(64),nn.GELU())
        self.fusion_norm=nn.LayerNorm(576)
        self.dropout=nn.Dropout(.25)
        self.classifier=architecture.CosineClassifier(576,num_classes)
    def forward(self,image,geometry):
        features=self.backbone(image)
        visual=torch.cat([features.mean((2,3)),features.amax((2,3))],dim=1)
        fused=torch.cat([self.vis_proj(visual),self.geo_proj(geometry)],dim=1)
        return self.classifier(self.dropout(self.fusion_norm(fused)))


class Views(Dataset):
    def __init__(self,rows,classes,mean,std,view=-1,seed=20261125,student=False,cache=None,student_size=224):
        self.rows=rows;self.classes=classes;self.mean=mean;self.std=std
        self.view=view;self.seed=seed;self.student=student;self.cache=cache;self.student_size=student_size
        self.mapping={int(c):i for i,c in enumerate(classes)}
        self.base=transforms.Compose([transforms.Lambda(architecture.pad_to_square),transforms.Resize((336,336),interpolation=transforms.InterpolationMode.BICUBIC)])
        self.augment=transforms.Compose([transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(15),transforms.ColorJitter(brightness=.10,contrast=.10,saturation=.08)])
        self.tensor=transforms.Compose([transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        with Image.open(ROOT/row['crop_path']) as raw:image=self.base(raw.convert('RGB'))
        geo=(architecture.extract_geo_features(row)-self.mean)/self.std
        if self.view>=0:
            seed=self.seed+self.view*100000+index
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed);image=self.augment(image)
            geo=geo+np.random.default_rng(seed).normal(0,.03,6).astype(np.float32)
        image=self.tensor(image)
        if self.student and self.student_size!=336:image=F.interpolate(image[None],size=(self.student_size,self.student_size),mode='bilinear',align_corners=False)[0]
        logits=np.zeros(len(self.classes),np.float32) if self.cache is None else self.cache[self.view,index]
        return image,torch.from_numpy(geo.astype(np.float32)),self.mapping[int(row['class_id'])],torch.from_numpy(logits.copy())


def loader(dataset,args,sampler=None):
    return DataLoader(dataset,batch_size=args.batch_size if dataset.student else args.teacher_batch,
                      shuffle=False,sampler=sampler,num_workers=args.workers,pin_memory=True)


def autocast(device):
    return torch.autocast('cuda',dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,enabled=device.type=='cuda')


@torch.inference_mode()
def outputs(model,dataset,args,device):
    all_logits=[];labels=[]
    model.eval()
    for x,g,y,_ in loader(dataset,args):
        with autocast(device):z=model(x.to(device),g.to(device))
        all_logits.append(z.float().cpu().numpy());labels.extend(y.tolist())
    return np.concatenate(all_logits),labels


def load_teacher(saved):
    original=torch.hub.load
    def local(repo,entry,*a,**kw):
        return original(repo,entry,source='local',pretrained=False)
    with patch.object(torch.hub,'load',side_effect=local):
        model=architecture.ScaleAwareDINOv2(num_classes=len(saved['classes']),unfreeze_blocks=0)
    model.load_state_dict(saved['model'],strict=True)
    model.requires_grad_(False)
    return model.eval()


def read_splits(classes):
    paths={'train':ROI/'train_11class_geo.csv','validation':ROI/'validation_11class_geo.csv',
           'test':ROOT/'data/processed/vaipe/recognition/yolov7_50class/test.csv'}
    splits={}
    for split,path in paths.items():
        with path.open(newline='') as f:splits[split]=[r for r in csv.DictReader(f) if int(r['class_id']) in classes]
        if set(int(r['class_id']) for r in splits[split])!=set(classes):raise ValueError('Missing classes: '+split)
    audit_groups(splits)
    return splits,paths


def train_variant(name,alpha,initial,splits,classes,mean,std,cache,args,device):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    model=MobileNetGeo(len(classes)).to(device);model.load_state_dict(initial)
    head=[p for n,p in model.named_parameters() if not n.startswith('backbone.')]
    optimizer=torch.optim.AdamW([{'params':model.backbone.parameters(),'lr':3e-4},{'params':head,'lr':1e-3}],weight_decay=.01)
    counts=np.array([sum(int(r['class_id'])==int(c) for r in splits['train']) for c in classes])
    row_weights=[(1/counts[classes.index(int(r['class_id']))])**.45 for r in splits['train']]
    weights=torch.tensor((counts.max()/counts)**.35,dtype=torch.float32,device=device)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs*((len(splits['train'])+args.batch_size-1)//args.batch_size))
    scaler=torch.amp.GradScaler('cuda',enabled=device.type=='cuda' and not torch.cuda.is_bf16_supported())
    val=Views(splits['validation'],classes,mean,std,student=True,student_size=args.student_size)
    directory=args.output/name;directory.mkdir(exist_ok=True)
    best=-1.;history=[];start=time.perf_counter()
    for epoch in range(args.epochs):
        t=time.perf_counter();view=epoch%args.views
        dataset=Views(splits['train'],classes,mean,std,view,args.seed,True,cache,student_size=args.student_size)
        sampler=WeightedRandomSampler(row_weights,len(dataset),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        model.train();total=0.;samples=0
        for x,g,y,teacher_logits in loader(dataset,args,sampler):
            x=x.to(device);g=g.to(device);y=y.to(device);teacher_logits=teacher_logits.to(device)
            optimizer.zero_grad(set_to_none=True)
            with autocast(device):z=model(x,g)
            loss=distillation_loss(z.float(),teacher_logits.float(),y,alpha=alpha,temperature=args.temperature,weight=weights,label_smoothing=.05)
            scaler.scale(loss).backward();scaler.step(optimizer);scaler.update();scheduler.step()
            total+=float(loss.detach())*len(y);samples+=len(y)
        logits,labels=outputs(model,val,args,device)
        metrics=classification_metrics(labels,logits.argmax(1),classes)
        record=dict(epoch=epoch+1,loss=total/samples,seconds=time.perf_counter()-t,
                    accuracy=metrics['accuracy'],macro_f1=metrics['macro_f1'])
        history.append(record)
        improved=metrics['macro_f1']>best
        if improved:
            best=metrics['macro_f1']
            torch.save(dict(model=model.state_dict(),classes=classes,geo_mean=mean,geo_std=std,
                            image_size=args.student_size,architecture='mobilenet_v3_large_geo_meanmax',epoch=epoch+1,
                            alpha=alpha,temperature=args.temperature,validation=metrics),directory/'best.pt')
        (directory/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(f"{name} {epoch+1:02}/{args.epochs} loss={record['loss']:.4f} val_acc={metrics['accuracy']:.4%} macro_f1={metrics['macro_f1']:.4%} sec={record['seconds']:.1f}"+(' BEST' if improved else ''),flush=True)
    print(name,'finished minutes',(time.perf_counter()-start)/60,flush=True)
    del model,optimizer;torch.cuda.empty_cache()


@torch.inference_mode()
def cpu_latency(model,size,threads=4,repetitions=20):
    torch.set_num_threads(threads);model=model.cpu().float().eval()
    image=torch.randn(1,3,size,size);geo=torch.zeros(1,6)
    for _ in range(5):model(image,geo)
    times=[]
    for _ in range(repetitions):
        t=time.perf_counter();model(image,geo);times.append((time.perf_counter()-t)*1000)
    return dict(host='training PC CPU, not Raspberry Pi',threads=threads,batch=1,image_size=size,
                repetitions=repetitions,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'model/runs/recognition/mobilenet_vaipe11_distillation_20261125')
    parser.add_argument('--epochs',type=int,default=20);parser.add_argument('--views',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=32);parser.add_argument('--teacher-batch',type=int,default=4)
    parser.add_argument('--workers',type=int,default=2);parser.add_argument('--seed',type=int,default=20261125)
    parser.add_argument('--temperature',type=float,default=4.);parser.add_argument('--alpha',type=float,default=.5)
    parser.add_argument('--gpu-memory-fraction',type=float,default=.16)
    parser.add_argument('--student-size',type=int,choices=[224,336],default=224)
    parser.add_argument('--validation-only',action='store_true',help='Do not evaluate test split; compare validation-selected checkpoints only')
    args=parser.parse_args()
    if args.output.exists():parser.error('Output must be new; choose a fresh directory')
    args.output.mkdir(parents=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type=='cuda':torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.set_num_threads(4)
    saved=torch.load(TEACHER,map_location='cpu',weights_only=False)
    classes=[int(c) for c in saved['classes']];mean=np.asarray(saved['geo_mean'],np.float32);std=np.maximum(np.asarray(saved['geo_std'],np.float32),1e-5)
    splits,paths=read_splits(classes)
    config=vars(args).copy();config['output']=str(args.output)
    config.update(classes=classes,teacher=str(TEACHER),teacher_sha256=digest(TEACHER),
                  split_sha256={k:digest(p) for k,p in paths.items()},counts={k:len(v) for k,v in splits.items()},
                  group_counts=audit_groups(splits),comparison=f'same ROI geometry and classes; teacher336/student{args.student_size}; no TTA; historical benchmark, not new camera test',
                  augmentation=f'deterministic paired views; flip/rotation15/color jitter; resize336 before augmentation; student tensor size {args.student_size}',environment=dict(torch=torch.__version__,script_sha256=digest(Path(__file__))))
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    print('CONFIG',json.dumps(config),flush=True)
    # Download once, and use bit-identical ImageNet/student head initialization for both arms.
    torch.manual_seed(args.seed)
    initial_model=MobileNetGeo(len(classes),pretrained=True)
    initial=copy.deepcopy(initial_model.state_dict());del initial_model
    teacher=load_teacher(saved).to(device);teacher_params=sum(p.numel() for p in teacher.parameters())
    del saved
    cache=np.empty((args.views,len(splits['train']),len(classes)),np.float32)
    for view in range(args.views):
        t=time.perf_counter()
        data=Views(splits['train'],classes,mean,std,view,args.seed)
        logits,_=outputs(teacher,data,args,device);cache[view]=logits
        np.save(args.output/f'teacher_train_view{view}.npy',logits)
        print(f'CACHE teacher view {view+1}/{args.views} seconds={time.perf_counter()-t:.1f}',flush=True)
    val_logits,val_labels=outputs(teacher,Views(splits['validation'],classes,mean,std),args,device)
    teacher_validation=classification_metrics(val_labels,val_logits.argmax(1),classes)
    np.save(args.output/'teacher_validation_logits.npy',val_logits)
    print('TEACHER validation',teacher_validation['accuracy'],teacher_validation['macro_f1'],flush=True)
    del teacher;torch.cuda.empty_cache()
    train_variant('ce_only',0.,initial,splits,classes,mean,std,cache,args,device)
    train_variant('distilled',args.alpha,initial,splits,classes,mean,std,cache,args,device)
    del initial,cache;torch.cuda.empty_cache()
    if args.validation_only:
        results={'dinov2_teacher':dict(parameters=teacher_params,validation=teacher_validation)}
        for name in ['ce_only','distilled']:
            path=args.output/name/'best.pt';state=torch.load(path,map_location='cpu',weights_only=False)
            model=MobileNetGeo(len(classes));model.load_state_dict(state['model']);model.eval()
            results[name]=dict(parameters=sum(p.numel() for p in model.parameters()),
                checkpoint_mib=path.stat().st_size/1024**2,selected_epoch=state['epoch'],
                validation=state['validation'],pc_cpu_latency=cpu_latency(model,args.student_size))
            del model,state
        (args.output/'comparison.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
        print('VALIDATION_COMPARISON',json.dumps({k:v['validation']['macro_f1'] for k,v in results.items()}),flush=True)
        return
    # Test only after both students have been selected by validation.
    results={}
    teacher=load_teacher(torch.load(TEACHER,map_location='cpu',weights_only=False)).to(device)
    logits,labels=outputs(teacher,Views(splits['test'],classes,mean,std),args,device)
    results['dinov2_teacher']=dict(parameters=teacher_params,checkpoint_mib=TEACHER.stat().st_size/1024**2,
                                  validation=teacher_validation,test=classification_metrics(labels,logits.argmax(1),classes))
    results['dinov2_teacher']['pc_cpu_latency']=cpu_latency(teacher,336)
    del teacher;torch.cuda.empty_cache()
    for name in ['ce_only','distilled']:
        path=args.output/name/'best.pt';state=torch.load(path,map_location='cpu',weights_only=False)
        model=MobileNetGeo(len(classes));model.load_state_dict(state['model']);model=model.to(device).eval()
        logits,labels=outputs(model,Views(splits['test'],classes,mean,std,student=True,student_size=args.student_size),args,device)
        results[name]=dict(parameters=sum(p.numel() for p in model.parameters()),checkpoint_mib=path.stat().st_size/1024**2,
                           selected_epoch=state['epoch'],validation=state['validation'],test=classification_metrics(labels,logits.argmax(1),classes))
        results[name]['pc_cpu_latency']=cpu_latency(model,args.student_size)
        del model,state;torch.cuda.empty_cache()
    (args.output/'comparison.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
    print('COMPARISON',json.dumps({k:dict(parameters=v['parameters'],test_accuracy=v['test']['accuracy'],test_macro_f1=v['test']['macro_f1'],cpu=v['pc_cpu_latency']['median_ms']) for k,v in results.items()}),flush=True)


if __name__=='__main__':main()
