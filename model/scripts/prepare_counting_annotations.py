"""Inventory captured source photos and create UNLABELLED counting annotation draft.

Do not turn detector predictions into ground truth. Each whole pill OR separated
fragment needs its own box; a broken pill in two separated pieces has count 2.
"""
import argparse
import csv
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
CAP=ROOT/'data/captured'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=CAP)
    p.add_argument('--output',type=Path,default=CAP/'counting/annotation_draft.json')
    a=p.parse_args()
    known_train=set()
    if (CAP/'captured_rois.csv').exists():
        known_train={r['image_path'] for r in csv.DictReader((CAP/'captured_rois.csv').open())}
    paths=sorted(x for x in a.input.rglob('*') if x.is_file() and x.suffix.lower() in {'.jpg','.jpeg','.png'}
        and not any(part in {'processed_rois','counting'} for part in x.relative_to(a.input).parts))
    records=[]
    for path in paths:
        rel=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path.resolve())
        records.append(dict(image_path=rel,capture_session_id='',split='unassigned',reviewed=False,
                            prior_use='recognition_or_defect_training' if rel in known_train else
                            'previous_video_demo_evaluation' if 'test' in path.relative_to(a.input).parts else 'unknown',
                            condition_hint='defective' if 'defective' in path.parts else
                            'normal' if 'normal' in path.parts else 'unknown',
                            objects=None,gt_count=None,scene_tags=None))
    payload=dict(rule='Each whole pill or separated fragment = 1. Two separated pieces = 2.',
                 bbox_format='EXIF-corrected image, COCO [x,y,width,height], one bbox per object.',
                 instruction='Fill reviewed=true, objects=[{"bbox":[x,y,w,h]}], gt_count=len(objects). Empty image: objects=[] and gt_count=0. Split by capture session. Do not use previous training images as independent test.',
                 records=records)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(payload,f,ensure_ascii=False,indent=2)
    print(f'{len(records)} unlabelled image records -> {a.output}')


if __name__=='__main__':main()
