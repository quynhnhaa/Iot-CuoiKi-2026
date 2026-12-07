"""Adapt VAIPE11 DINOsmall/MobileCLIP2 to captured5 like existing DINO-B.
6 fixed epochs on34normal photos; historical30frames evaluated after training.
No test-driven selection, detector/defect/Pi packages unchanged.
"""
import argparse
import csv
import gc
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset,WeightedRandomSampler
from torchvision import transforms
from PIL import Image,ImageOps
from train_small_encoders_geo import SmallEncoderGeo
import train_mobilenet_vaipe_distillation as b

CLASSES=['0.pracetam800','1.haxium40','2.betahistin24at','3.neuropyl800',"modom's"]


def adapt_model(encoder,source):
    model=SmallEncoderGeo(encoder,11,pretrained=False)
    model.load_state_dict(source,strict=True)
    model.classifier=b.architecture.CosineClassifier(576,5)
    model.backbone.requires_grad_(False)
    if encoder=='dinov2_small':
        for block in model.backbone.blocks[-2:]:block.requires_grad_(True)
        model.backbone.norm.requires_grad_(True)
    else:
        model.backbone.trunk.stages[-1].requires_grad_(True)
        model.backbone.trunk.final_conv.requires_grad_(True)
        model.backbone.trunk.head.requires_grad_(True)
        model.backbone.head.requires_grad_(True)
    return model


class CapturedDataset(Dataset):
    def __init__(self,rows,mean,std,encoder,train=False,repeats=1):
        self.rows=rows;self.mean=mean;self.std=std;self.encoder=encoder;self.train=train;self.repeats=repeats;self.student=True
        size=336 if encoder=='dinov2_small' else 256
        interpolation=transforms.InterpolationMode.BICUBIC if encoder=='dinov2_small' else transforms.InterpolationMode.BILINEAR
        tfm=[transforms.Lambda(b.architecture.pad_to_square),transforms.Resize((size,size),interpolation=interpolation)]
        if train:tfm.extend([transforms.RandomHorizontalFlip(),transforms.RandomVerticalFlip(),transforms.RandomRotation(180),transforms.ColorJitter(brightness=.12,contrast=.12,saturation=.10)])
        tfm.append(transforms.ToTensor())
        if encoder=='dinov2_small':tfm.append(transforms.Normalize([.485,.456,.406],[.229,.224,.225]))
        self.transform=transforms.Compose(tfm)
    def __len__(self):return len(self.rows)*self.repeats
    def __getitem__(self,index):
        row=self.rows[index%len(self.rows)]
        with Image.open(b.ROOT/row['crop_path']) as raw:image=self.transform(raw.convert('RGB'))
        geo=(b.architecture.extract_geo_features(row)-self.mean)/self.std
        if self.train:geo=geo+np.random.normal(0,.08,6).astype(np.float32)
        return image,torch.from_numpy(geo.astype(np.float32)),CLASSES.index(row['drug_name']),torch.zeros(5)


def train(encoder,source_path,rows,args,device):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    source=torch.load(source_path,map_location='cpu',weights_only=False)
    mean=np.asarray(source['geo_mean'],np.float32);std=np.maximum(np.asarray(source['geo_std'],np.float32),1e-5)
    model=adapt_model(encoder,source['model']).to(device)
    directory=args.output/encoder;directory.mkdir()
    torch.save(model.state_dict(),directory/'captured_initial.pt')
    counts={c:sum(r['drug_name']==c for r in rows) for c in CLASSES}
    assert all(counts.values())
    ds=CapturedDataset(rows,mean,std,encoder,True,repeats=12)
    backbone=[p for p in model.backbone.parameters() if p.requires_grad]
    heads=[p for name,p in model.named_parameters() if not name.startswith('backbone.')]
    optimizer=torch.optim.AdamW([{'params':backbone,'lr':2e-5},{'params':heads,'lr':5e-4}],weight_decay=.01)
    steps=((len(ds)+args.batch_size*args.accumulate-1)//(args.batch_size*args.accumulate))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=6*steps)
    provenance=dict(source=str(source_path),source_sha256=b.digest(source_path),source_vaipe_epoch=source['epoch'],
        source_vaipe_validation=source['validation'],classes=CLASSES,counts=counts,parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        initial_sha256=b.digest(directory/'captured_initial.pt'),epochs=6,selection='fixed last epoch6, no validation/test selection',
        adaptation='DINO last2blocks+norm; Mobile laststage+finalconv+imageprojection. Frozen BN eval; native preprocessing retained.')
    (directory/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    del source;history=[]
    for epoch in range(6):
        start=time.perf_counter();model.train()
        for module in model.backbone.modules():
            if isinstance(module,nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in module.parameters()):module.eval()
        sampler=WeightedRandomSampler([1/counts[r['drug_name']] for r in rows]*12,len(ds),replacement=True,generator=torch.Generator().manual_seed(args.seed+epoch))
        data=b.loader(ds,args,sampler);optimizer.zero_grad(set_to_none=True);total=0.;correct=samples=0
        for step,(x,g,y,_) in enumerate(data):
            x=x.to(device);g=g.to(device);y=y.to(device)
            group_start=(step//args.accumulate)*args.accumulate
            group_samples=min(args.batch_size*args.accumulate,len(ds)-group_start*args.batch_size)
            with b.autocast(device):z=model(x,g)
            loss=F.cross_entropy(z.float(),y,label_smoothing=.05);(loss*(len(y)/group_samples)).backward()
            if (step+1)%args.accumulate==0 or step+1==len(data):
                if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):raise FloatingPointError('Nonfinite gradient')
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
            total+=float(loss.detach())*len(y);correct+=int((z.argmax(1)==y).sum());samples+=len(y)
        record=dict(epoch=epoch+1,loss=total/samples,augmented_train_accuracy=correct/samples,seconds=time.perf_counter()-start);history.append(record)
        (directory/'history.json').write_text(json.dumps(history,indent=2)+'\n')
        print(encoder,'CAPTURED',epoch+1,'/6',json.dumps(record),flush=True)
    state=dict(model=model.state_dict(),encoder=encoder,architecture='small_encoder_geo',image_size=336 if encoder=='dinov2_small' else 256,
        classes=CLASSES,geo_mean=mean,geo_std=std,epoch=6,source_checkpoint=str(source_path),source_sha256=provenance['source_sha256'],selection='fixed_epoch6')
    torch.save(state,directory/'final.pt')
    logits,labels=b.outputs(model,CapturedDataset(rows,mean,std,encoder),args,device)
    train_metrics=b.classification_metrics(labels,logits.argmax(1),CLASSES)
    result=dict(**provenance,clean_train=train_metrics,checkpoint=str(directory/'final.pt'),checkpoint_mib=(directory/'final.pt').stat().st_size/1024**2)
    (directory/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    del model,optimizer,state;gc.collect();torch.cuda.empty_cache()
    return result


def make_historical_rois(out):
    # Historical GT imported only after both models finish, never used to train/select.
    from eval_video_test_3layers import CLEAN_TEST_GT
    from infer_yolov7_cpu_safe import load_detector,detect
    detector=load_detector();directory=out/'historical_rois';directory.mkdir()
    rows=[];misses=[]
    for fname,(drug,condition) in CLEAN_TEST_GT.items():
        path=b.ROOT/'data/captured/test/extracted_frames'/fname
        detections=detect(detector,path)['detections']
        if not detections:misses.append(fname);continue
        with Image.open(path) as raw:im=ImageOps.exif_transpose(raw).convert('RGB')
        iw,ih=im.size
        x0=min(d['bbox'][0] for d in detections);y0=min(d['bbox'][1] for d in detections)
        x1=max(d['bbox'][0]+d['bbox'][2] for d in detections);y1=max(d['bbox'][1]+d['bbox'][3] for d in detections)
        margin=.08*max(x1-x0,y1-y0);cl=max(0,int(x0-margin));ct=max(0,int(y0-margin));cr=min(iw,int(x1+margin));cb=min(ih,int(y1+margin))
        crop=directory/fname;im.crop((cl,ct,cr,cb)).save(crop,quality=100,subsampling=0)
        rows.append(dict(drug_name=drug,condition=condition,crop_path=str(crop),frame=fname,crop_left=cl,crop_top=ct,crop_right=cr,crop_bottom=cb,img_w=iw,img_h=ih,num_boxes=len(detections)))
    (out/'historical_roi_manifest.json').write_text(json.dumps(dict(rows=rows,missed_frames=misses,total_frames=len(CLEAN_TEST_GT),protocol='YOLOv7 union of all boxes+8%margin, historical frame-level recognition, not per-fragment counting accuracy'),indent=2)+'\n')
    del detector;return rows,misses,len(CLEAN_TEST_GT)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=b.ROOT/'model/runs/recognition/captured5_small_encoders_20261125')
    parser.add_argument('--gpu-memory-fraction',type=float,default=.20)
    args=parser.parse_args()
    if args.output.exists():parser.error('Fresh output required')
    args.seed=20261125;args.batch_size=8;args.accumulate=2;args.workers=2;args.teacher_batch=4
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(4)
    if device.type=='cuda':
        if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 required')
        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    manifest=b.ROOT/'data/captured/captured_rois.csv'
    with manifest.open() as f:all_rows=list(csv.DictReader(f))
    rows=[r for r in all_rows if r['condition']=='normal']
    assert len(rows)==34 and len(all_rows)==44 and set(r['drug_name'] for r in rows)==set(CLASSES)
    for row in rows:
        image=(b.ROOT/row['image_path']).resolve();crop=(b.ROOT/row['crop_path']).resolve()
        assert image.is_relative_to(b.ROOT/'data/captured/normal') and crop.is_relative_to(b.ROOT/'data/captured/processed_rois/normal')
        assert image.is_file() and crop.is_file()
    args.output.mkdir(parents=True)
    sources={name:b.ROOT/f'model/runs/recognition/dinosmall_mobileclip2_vaipe11_20261125/{name}/best.pt' for name in ['dinov2_small','mobileclip2_s0']}
    config=vars(args).copy();config['output']=str(args.output)
    config.update(script_sha256=b.digest(Path(__file__)),encoder_script_sha256=b.digest(b.ROOT/'model/scripts/train_small_encoders_geo.py'),manifest_sha256=b.digest(manifest),
        normal_count=34,defective_excluded=10,classes=CLASSES,source_hashes={k:b.digest(v) for k,v in sources.items()},
        train_image_sha256={r['image_path']:b.digest(b.ROOT/r['image_path']) for r in rows},
        caveat='No captured validation split; fixed6epochs mirrors original. Train metrics not generalization. Historical30frame test reused previously; correlated frames, no new independent camera claim. Accumulation8x2 differs BN from originalbatch16.')
    (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    results={}
    for name,source in sources.items():
        results[name]=train(name,source,rows,args,device)
        (args.output/'training-results.json').write_text(json.dumps(dict(config=config,results=results),indent=2)+'\n')
    historical,misses,total=make_historical_rois(args.output)
    cases={'dinov2_base':b.ROOT/'model/runs/recognition/captured_5drugs_dinov2_v1/best.pt',**{k:args.output/k/'final.pt' for k in sources}}
    evaluation={}
    for name,path in cases.items():
        state=torch.load(path,map_location='cpu',weights_only=False)
        if name=='dinov2_base':model=b.load_teacher(state)
        else:model=SmallEncoderGeo(name,5,False);model.load_state_dict(state['model'],strict=True)
        model.to(device).eval();encoder='dinov2_small' if name=='dinov2_base' else name
        logits,labels=b.outputs(model,CapturedDataset(historical,np.asarray(state['geo_mean'],np.float32),np.maximum(np.asarray(state['geo_std'],np.float32),1e-5),encoder),args,device)
        metrics=b.classification_metrics(labels,logits.argmax(1),CLASSES)
        records=[dict(frame=row['frame'],truth=row['drug_name'],prediction=CLASSES[int(pred)],condition=row['condition'],num_boxes=row['num_boxes']) for row,pred in zip(historical,logits.argmax(1))]
        evaluation[name]=dict(metrics=metrics,detected_frames=len(historical),total_frames=total,missed_frames=misses,records=records,
            parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=b.digest(path),pc_cpu_latency=b.cpu_latency(model,336 if name!='mobileclip2_s0' else 256))
        print('HISTORICAL',name,metrics['accuracy'],metrics['macro_f1'],flush=True)
        del state,model;gc.collect();torch.cuda.empty_cache()
    (args.output/'comparison.json').write_text(json.dumps(dict(config=config,training=results,historical_evaluation=evaluation),indent=2)+'\n')
    print('DONE',flush=True)


if __name__=='__main__':main()
