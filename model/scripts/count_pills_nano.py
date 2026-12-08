"""YOLO11n per-image counter with opt-in automatic ROI refinement.

Example: .venv/bin/python model/scripts/count_pills_nano.py --refine-roi
Use --folder-labels ONLY for N-vien development folders, never as model input.
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'))
from src.common.counting_roi import refine_count
from src.common.counting_dust import filter_dust

DEFAULT_WEIGHTS=ROOT/'model/runs/detector/nano_pill_comparison_20261125/yolo11n/weights/best.pt'


def decode(result):
    return [dict(bbox=[float(x0),float(y0),float(x1-x0),float(y1-y0)],score=float(score),category_id=1)
            for (x0,y0,x1,y1),score in zip(result.boxes.xyxy.cpu().tolist(),result.boxes.conf.cpu().tolist())]


def count_image(model,path,device='cpu',refine=False,max_regions=3,suppress_dust=False):
    from PIL import Image,ImageOps
    import numpy as np
    with Image.open(path) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
    bgr=np.asarray(image)[:,:,::-1].copy()
    args=dict(imgsz=640,conf=.05,iou=.45,batch=1,device=device,quantize=None,nms=True,verbose=False,save=False)
    start=time.perf_counter()
    candidates=decode(model.predict(source=bgr,**args)[0])
    baseline=[o for o in candidates if o['score']>=.25]
    base_ms=(time.perf_counter()-start)*1000
    def detect_crop(roi):
        x,y,x1,y1=roi
        return decode(model.predict(source=bgr[y:y1,x:x1],**dict(args,conf=.25))[0])
    roi=refine_count(baseline,candidates,image.size,detect_crop,max_regions) if refine else dict(detections=baseline,events=[],roi_calls=0)
    detections=roi['detections']
    dust=filter_dust(detections) if suppress_dust else None
    if dust:detections=dust['detections']
    return dict(image_path=str(path),image_size=list(image.size),baseline_count=len(baseline),baseline_detections=baseline,
                count=len(detections),detections=detections,roi=roi,dust=dust,
                base_wall_ms=base_ms,total_wall_ms=(time.perf_counter()-start)*1000,
                validation_status='experimental development; requires independent camera evaluation'),image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/captured/multipill')
    p.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    p.add_argument('--output',type=Path,default=ROOT/'model/runs/counting/yolo11n_roi_20261125')
    p.add_argument('--device',default='cpu')
    p.add_argument('--refine-roi',action='store_true')
    p.add_argument('--max-regions',type=int,default=3)
    p.add_argument('--suppress-dust',action='store_true')
    p.add_argument('--folder-labels',action='store_true')
    args=p.parse_args()
    if args.max_regions<0:p.error('--max-regions must be nonnegative')
    sources=sorted(x for x in (args.input.rglob('*') if args.input.is_dir() else [args.input])
                   if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'})
    if not sources:p.error('No images')
    if args.folder_labels:
        for path in sources:
            if not re.fullmatch(r'(\d+)[-_ ]+(?:vien|viên)',path.parent.name,re.I):p.error('Expected N-vien folders')
    args.output.mkdir(parents=True,exist_ok=False)
    from ultralytics import YOLO
    from PIL import ImageDraw
    model=YOLO(args.weights)
    records=[]
    for index,path in enumerate(sources):
        record,image=count_image(model,path,args.device,args.refine_roi,args.max_regions,args.suppress_dust)
        if args.folder_labels:record['gt_count']=int(re.match(r'\d+',path.parent.name).group())
        draw=ImageDraw.Draw(image)
        for number,o in enumerate(record['detections'],1):
            x,y,w,h=o['bbox'];color='orange' if o.get('source')=='roi_refinement' else 'lime'
            draw.rectangle((x,y,x+w,y+h),outline=color,width=8)
            draw.text((x,y),str(number),fill='red',stroke_width=2)
        image.thumbnail((1000,1000));image.save(args.output/f'{index:03d}.jpg')
        records.append(record)
        (args.output/'records.json').write_text(json.dumps(records,indent=2))
        print(f'{index+1}/{len(sources)} baseline={record["baseline_count"]} refined={record["count"]} ROI={record["roi"]["roi_calls"]}',flush=True)
    summary=dict(images=len(records),roi_calls=sum(r['roi']['roi_calls'] for r in records),
                 accepted=sum(e['accepted'] for r in records for e in r['roi']['events']),
                 weights_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                 config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                 timing_note='Host wall time including first-call warmup; NOT Raspberry Pi latency')
    if args.folder_labels:
        for key in ['baseline_count','count']:
            errors=[r[key]-r['gt_count'] for r in records]
            summary[key]=dict(exact_images=sum(e==0 for e in errors),total_images=len(errors),
                              predicted_objects=sum(r[key] for r in records),gt_objects=sum(r['gt_count'] for r in records),
                              mae=sum(abs(e) for e in errors)/len(errors))
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
