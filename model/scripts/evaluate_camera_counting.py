"""Evaluate manually reviewed camera counts. No pseudo-labels accepted as GT."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'))
from src.common.pill_counting import score_image,summarize,count_objects
SCENE_TAGS=('touching','separate_fragments','small_objects','empty','foreign_objects')


def canonical(path):
    p=Path(path)
    return str((ROOT/p).resolve() if not p.is_absolute() else p.resolve())


def evaluate_records(annotations,predictions,split='test'):
    session_splits={};seen=set()
    for r in annotations:
        if not r.get('reviewed'):continue
        key=canonical(r['image_path'])
        if key in seen:raise ValueError('Duplicate annotated image')
        seen.add(key)
        if r.get('split') not in ('train','validation','test'):continue
        session=r.get('capture_session_id')
        if not session:raise ValueError('Missing capture session')
        if session in session_splits and session_splits[session]!=r['split']:
            raise ValueError('Same capture session appears across splits')
        session_splits[session]=r['split']
    selected=[r for r in annotations if r.get('split')==split]
    if not selected:raise ValueError(f'No labelled records assigned to {split}')
    indexed={}
    for p in predictions:
        key=canonical(p['image_path'])
        if key in indexed:raise ValueError('Duplicate prediction image')
        indexed[key]=p
    records=[]
    for r in selected:
        if not r.get('reviewed') or r.get('objects') is None:raise ValueError('Unreviewed annotation in selected split')
        if split=='test' and r.get('prior_use')!='new_counting_capture':
            raise ValueError('Independent test requires prior_use=new_counting_capture')
        n=count_objects(r['objects'])
        if type(r.get('gt_count')) is not int or r['gt_count']!=n:
            raise ValueError('gt_count must equal the manually reviewed number of object boxes')
        key=canonical(r['image_path'])
        if key not in indexed:raise ValueError(f'Missing prediction: {key}')
        p=indexed[key]
        if 'error' in p or 'detections' not in p:raise ValueError(f'Failed prediction: {key}')
        tags=r.get('scene_tags')
        if tags is not None and (not isinstance(tags,list) or any(t not in SCENE_TAGS for t in tags)):
            raise ValueError('scene_tags must be reviewed labels from the supported vocabulary')
        row=score_image(key,r['objects'],p['detections'])
        row['scene_tags']=tags or []
        row['scene_tags_known']=tags is not None
        row['capture_session_id']=r['capture_session_id'];records.append(row)
    return dict(split=split,rule='One pill or one separated fragment = 1.',summary=summarize(records),records=records,
        by_scene_tag={tag:summarize([r for r in records if tag in r['scene_tags']]) for tag in SCENE_TAGS},
        images_without_scene_tags=sum(not r['scene_tags_known'] for r in records))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',required=True,type=Path)
    p.add_argument('--predictions',required=True,type=Path,help='records.json from count_pills_image.py')
    p.add_argument('--split',choices=['train','validation','test'],default='test')
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    report=evaluate_records(json.loads(a.annotations.read_text())['records'],json.loads(a.predictions.read_text()),a.split)
    report['annotations_sha256']=hashlib.sha256(a.annotations.read_bytes()).hexdigest()
    report['predictions_sha256']=hashlib.sha256(a.predictions.read_bytes()).hexdigest()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report['summary'],indent=2))
