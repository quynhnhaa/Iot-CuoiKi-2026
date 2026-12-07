"""Confidence/NMS calibration on validation only, followed by a frozen test comparison.

Every pill OR separate fragment counts as one. Raw candidates are cached BEFORE
NMS; no object-size filter is applied. This does not retrain YOLOv7 weights.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import nms
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'))
from src.common.pill_counting import score_image,summarize,iou

OUT=ROOT/'model/runs/counting/calibration_20261124_v2'
CONFIDENCES=[.10,.15,.20,.25,.30,.40,.50,.60,.70]
NMS_IOUS=[.35,.45,.55,.65,.75]
FLOOR=.01


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,data):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


def suppress_candidates(raw,confidence,nms_iou,width,height):
    """NMS uses unclipped xyxy, matching online single-class YOLOv7 semantics."""
    if not 0<confidence<=1 or not 0<nms_iou<=1:raise ValueError('Invalid thresholds')
    data=torch.as_tensor(np.asarray(raw),dtype=torch.float32)
    if data.ndim!=2 or data.shape[1]!=5:raise ValueError('Expected Nx5 xyxy+score candidates')
    valid=torch.isfinite(data).all(1) & (data[:,4]>confidence)
    valid &= (data[:,2]>data[:,0]) & (data[:,3]>data[:,1])
    data=data[valid]
    if not len(data):return []
    keep=nms(data[:,:4],data[:,4],nms_iou)[:300]
    kept=data[keep].clone()
    kept[:,[0,2]]=kept[:,[0,2]].clamp(0,width).round()
    kept[:,[1,3]]=kept[:,[1,3]].clamp(0,height).round()
    return [dict(bbox=[x0,y0,x1-x0,y1-y0],score=score) for x0,y0,x1,y1,score in kept.tolist()
            if x1>x0 and y1>y0]


def select_configuration(rows):
    if not rows or any(r.get('split')!='validation' for r in rows):
        raise ValueError('Selection requires nonempty validation-only results')
    return max(rows,key=lambda r:(r['exact_objects_rate'],r['exact_count_rate'],
        -(r['missed_objects']+r['extra_objects']),
        -(abs(r['confidence']-.25)+abs(r['nms_iou']-.45))))


def gt_path(split):
    filename='instances_val2017.json' if split=='validation' else 'instances_test2017.json'
    if split not in ('validation','test'):raise ValueError('Unsupported split')
    return ROOT/'data/processed/vaipe/dino_coco/annotations'/filename


def decode_candidates(raw,ih,iw,tensor_shape,floor=.01):
    if raw.shape[1]!=6:raise ValueError('Only single-class YOLOv7 supported')
    # Native YOLOv7 nc=1 ignores class confidence because cls_loss is zero.
    scores=raw[:,4]
    keep=scores>floor
    raw=raw[keep];scores=scores[keep]
    xyxy=torch.empty_like(raw[:,:4])
    xyxy[:,:2]=raw[:,:2]-raw[:,2:4]/2
    xyxy[:,2:4]=raw[:,:2]+raw[:,2:4]/2
    th,tw=tensor_shape
    gain=min(th/ih,tw/iw);px=(tw-iw*gain)/2;py=(th-ih*gain)/2
    xyxy[:,[0,2]]=(xyxy[:,[0,2]]-px)/gain
    xyxy[:,[1,3]]=(xyxy[:,[1,3]]-py)/gain
    return torch.cat([xyxy,scores[:,None]],1).cpu().numpy()


def cache_candidates(split,out,device):
    from infer_yolov7_cpu_safe import load_detector,letterbox,CHECKPOINT
    path=gt_path(split);gt=json.loads(path.read_text())
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    archive=out/f'{split}_raw.npz';meta_path=out/f'{split}_raw_meta.json'
    fingerprint=dict(split=split,annotations_sha256=digest(path),checkpoint_sha256=digest(CHECKPOINT),
        weights_field='model',score_rule='yolov7_nc1_objectness_only_v2',image_size=640,candidate_floor=FLOOR,coordinate_format='unclipped original xyxy+score',
        nms_applied=False,device=str(device),nms_backend='torchvision.ops.nms CPU during sweep')
    if archive.exists() and meta_path.exists():
        old=json.loads(meta_path.read_text())
        for key in ['split','annotations_sha256','checkpoint_sha256','weights_field','image_size','candidate_floor','score_rule','nms_applied']:
            if old[key]!=fingerprint[key]:raise ValueError(f'Cache mismatch: {key}')
        print('Reuse raw cache',split,flush=True)
        return gt,archive
    model=load_detector().to(device).eval()
    candidates={};start=time.monotonic()
    image_dir=ROOT/'data/processed/vaipe/dino_coco'/('val2017' if split=='validation' else 'test2017')
    for index,meta in enumerate(gt['images']):
        image_path=image_dir/Path(meta['file_name']).name
        with Image.open(image_path) as im:
            rgb=np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        ih,iw=rgb.shape[:2]
        if (iw,ih)!=(meta['width'],meta['height']):raise ValueError('EXIF/GT shape mismatch')
        resized=letterbox(rgb,640,stride=int(model.stride.max()))[0]
        tensor=torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).to(device).float().unsqueeze(0)/255
        with torch.inference_mode():
            raw=model(tensor)[0][0]
            candidates[str(meta['id'])]=decode_candidates(raw,ih,iw,tensor.shape[2:],FLOOR)
        if (index+1)%100==0 or index+1==len(gt['images']):
            status=dict(stage='export_raw',split=split,images_done=index+1,images_total=len(gt['images']),seconds=time.monotonic()-start)
            write_json(out/'progress.json',status);print(status,flush=True)
    del model
    if device.type=='cuda':torch.cuda.empty_cache()
    temp=out/f'{split}_raw.tmp.npz';np.savez_compressed(temp,**candidates);temp.replace(archive)
    fingerprint.update(images=len(candidates),seconds=time.monotonic()-start)
    write_json(meta_path,fingerprint)
    return gt,archive


def evaluate_cache(gt,raw,confidence,nms_iou):
    grouped={image['id']:[] for image in gt['images']}
    for ann in gt['annotations']:
        if ann.get('iscrowd',0):raise ValueError('Crowd annotation lacks exact count')
        grouped[ann['image_id']].append({'bbox':ann['bbox']})
    records=[]
    for image in gt['images']:
        key=image['id'];objects=grouped[key]
        pred=suppress_candidates(raw[str(key)],confidence,nms_iou,image['width'],image['height'])
        row=score_image(key,objects,pred)
        boxes=[a['bbox'] for a in objects]
        row.update(file_name=image['file_name'],bbox_overlap_proxy=any(iou(a,b)>0 for i,a in enumerate(boxes) for b in boxes[i+1:]),
                   small_bbox_proxy=any(a[2]*a[3]/(image['width']*image['height'])<.0016 for a in boxes))
        records.append(row)
    return dict(summary=summarize(records),records=records,
        strata={name:summarize([r for r in records if r[name]]) for name in ['bbox_overlap_proxy','small_bbox_proxy']})


def read_cache(path):
    # Pickle is disabled. Materialize once to avoid repeated ZIP decoding per grid cell.
    with np.load(path,allow_pickle=False) as archive:
        return {key:archive[key] for key in archive.files}


def tune(out,device):
    out=Path(out)
    lock=out/'selection.json'
    if lock.exists():raise FileExistsError('Validation selection already frozen; do not rerun after viewing test')
    gt,path=cache_candidates('validation',out,device)
    raw=read_cache(path);rows=[];total=len(CONFIDENCES)*len(NMS_IOUS)
    for conf in CONFIDENCES:
        for threshold in NMS_IOUS:
            r=evaluate_cache(gt,raw,conf,threshold)
            row=dict(split='validation',confidence=conf,nms_iou=threshold,**r['summary'])
            rows.append(row);write_json(out/'validation_grid.json',rows)
            print(f"grid {len(rows)}/{total} conf={conf} nms={threshold} exact_objects={row['exact_objects_rate']:.4%} exact_count={row['exact_count_rate']:.4%}",flush=True)
    chosen=select_configuration(rows)
    lock_data=dict(selection_split='validation',objective='max exact_objects, then exact_count, then min missed+extra, then nearest .25/.45',
                   selected=chosen,grid_sha256=digest(out/'validation_grid.json'),
                   validation_annotations_sha256=digest(gt_path('validation')),
                   cache_meta=json.loads((out/'validation_raw_meta.json').read_text()),
                   scope='VAIPE only. bbox proxies are NOT manually verified touching or fragment labels.')
    write_json(lock,lock_data)
    for name,conf,threshold in [('baseline',.25,.45),('selected',chosen['confidence'],chosen['nms_iou'])]:
        write_json(out/f'validation_{name}.json',evaluate_cache(gt,raw,conf,threshold))
    write_json(out/'progress.json',dict(stage='validation_complete',selected=chosen))
    print('FROZEN SELECTION',chosen,flush=True)
    return chosen


def final_test(out,device):
    out=Path(out);lock_path=out/'selection.json'
    if not lock_path.exists():raise ValueError('Freeze validation selection first')
    if (out/'test_comparison.json').exists():raise FileExistsError('Test comparison already exists; no reselection')
    lock=json.loads(lock_path.read_text());selected=lock['selected']
    if lock['selection_split']!='validation' or lock['validation_annotations_sha256']!=digest(gt_path('validation')):
        raise ValueError('Invalid validation lock')
    if lock['grid_sha256']!=digest(out/'validation_grid.json'):raise ValueError('Grid changed after freezing')
    gt,path=cache_candidates('test',out,device)
    test_meta=json.loads((out/'test_raw_meta.json').read_text())
    if test_meta['checkpoint_sha256']!=lock['cache_meta']['checkpoint_sha256']:
        raise ValueError('Checkpoint changed between validation/test')
    raw=read_cache(path);results={}
    for name,conf,threshold in [('baseline',.25,.45),('selected',selected['confidence'],selected['nms_iou'])]:
        report=evaluate_cache(gt,raw,conf,threshold);report.update(confidence=conf,nms_iou=threshold)
        write_json(out/f'test_{name}.json',report);results[name]=report['summary']
    comparison=dict(selection_sha256=digest(lock_path),validation_selected=selected,test=results,
                    protocol='Same model, preprocessing, raw candidates and CPU NMS for baseline/selected. No tuning on test.',
                    camera_status='Not validated on camera, touching or fragments; need manually labelled data.')
    write_json(out/'test_comparison.json',comparison)
    write_json(out/'progress.json',dict(stage='completed',comparison=results))
    print('FINAL TEST',json.dumps(results,indent=2),flush=True)
    return comparison


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['tune','test','all'],default='tune')
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    a=p.parse_args();torch.set_num_threads(8)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device)
    if a.stage in ('tune','all'):tune(a.output,device)
    if a.stage in ('test','all'):final_test(a.output,device)
