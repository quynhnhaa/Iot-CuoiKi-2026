"""Frozen YOLO11n ROI regression on VAIPE validation; never tune on test."""
import sys,json,time
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model/scripts'));sys.path.insert(0,str(ROOT/'model'))
from count_pills_nano import count_image,DEFAULT_WEIGHTS
from src.common.pill_counting import score_image,summarize
from src.common.counting_roi import POLICY
import hashlib
from ultralytics import YOLO
out=ROOT/'model/runs/counting/yolo11n_roi_final_20261125'
gt=json.loads((ROOT/'data/processed/vaipe/dino_coco/annotations/instances_val2017.json').read_text())
annotations=defaultdict(list)
for a in gt['annotations']:annotations[a['image_id']].append(a)
model=YOLO(DEFAULT_WEIGHTS);rows=[];base=[];refined=[];start=time.perf_counter()
for i,im in enumerate(gt['images']):
    path=ROOT/'data/processed/vaipe/dino_coco/val2017'/im['file_name']
    r,_=count_image(model,path,'0',True)
    assert r['image_size']==[im['width'],im['height']],(path,r['image_size'],im)
    base.append(score_image(im['id'],annotations[im['id']],r['baseline_detections']))
    refined.append(score_image(im['id'],annotations[im['id']],r['detections']))
    if r['roi']['roi_calls']:rows.append(r)
    if (i+1)%100==0:print(i+1,flush=True)
report=dict(policy=POLICY,code_sha256=hashlib.sha256((ROOT/'model/src/common/counting_roi.py').read_bytes()).hexdigest(),weights_sha256=hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest(),split='validation',purpose='Frozen ROI policy regression check; not threshold selection',
            baseline=summarize(base),refined=summarize(refined),
            roi_images=len(rows),roi_calls=sum(r['roi']['roi_calls'] for r in rows),
            accepted=sum(e['accepted'] for r in rows for e in r['roi']['events']),
            seconds=time.perf_counter()-start,roi_records=rows,baseline_records=base,refined_records=refined)
(out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if not k.endswith('records')},indent=2))
