"""Count benchmark from existing COCO predictions; fixed threshold, no test tuning."""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'))
from src.common.pill_counting import score_image,summarize,iou

GT=ROOT/'data/processed/vaipe/dino_coco/annotations/instances_test2017.json'
PRED=ROOT/'model/runs/detector/yolov7_pill_common_eval/best_predictions.json'
OUT=ROOT/'model/reports/counting-yolov7-baseline-20261124'


def benchmark(gt_path,pred_path,output,confidence=.25,match_iou=.5):
    gt=json.loads(Path(gt_path).read_text());raw=json.loads(Path(pred_path).read_text())
    images={x['id']:x for x in gt['images']}
    by_name={Path(x['file_name']).stem:k for k,x in images.items()}
    if len(by_name)!=len(images):raise ValueError('Ambiguous image names')
    annotations=defaultdict(list);predictions=defaultdict(list)
    for a in gt['annotations']:
        if a.get('iscrowd',0):raise ValueError('Crowd annotations cannot provide an exact object count')
        if a['image_id'] not in images:raise ValueError('Unknown GT image ID')
        annotations[a['image_id']].append({'bbox':a['bbox']})
    for p in raw:
        key=p['image_id']
        if key not in images:key=by_name.get(str(key))
        if key not in images:raise ValueError(f'Unknown prediction image ID: {p["image_id"]}')
        if float(p['score'])>=confidence:predictions[key].append({'bbox':p['bbox'],'score':p['score']})
    records=[]
    for key,image in images.items():
        row=score_image(key,annotations[key],predictions[key],match_iou)
        boxes=[a['bbox'] for a in annotations[key]]
        # Bounding-box overlap is only a proxy, NOT proof of physical touching.
        row.update(file_name=image['file_name'],group='bbox_overlap_proxy' if any(
            iou(a,b)>0 for i,a in enumerate(boxes) for b in boxes[i+1:]) else 'no_bbox_overlap_proxy')
        records.append(row)
    report=dict(protocol='One whole pill OR one separate fragment counts as one object.',
                dataset_scope='VAIPE annotated pill instances; not a real-camera or broken-fragment validation.',
                confidence=confidence,matching_iou=match_iou,
                predictions=str(pred_path),annotations=str(gt_path),
                nms='Already applied by original export; not changed in this benchmark.',
                summary=summarize(records),by_overlap_proxy={g:summarize([r for r in records if r['group']==g])
                    for g in ['bbox_overlap_proxy','no_bbox_overlap_proxy']},
                by_count={g:summarize([r for r in records if (r['gt_count']==0 if g=='0' else
                    r['gt_count']==1 if g=='1' else 2<=r['gt_count']<=5 if g=='2-5' else r['gt_count']>=6)])
                    for g in ['0','1','2-5','6+']},records=records)
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    keys=['image_id','file_name','gt_count','pred_count','error','count_correct','objects_correct','missed','extra','group']
    with (output/'per-image.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(records)
    print(json.dumps(report['summary'],indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations',type=Path,default=GT)
    p.add_argument('--predictions',type=Path,default=PRED)
    p.add_argument('--output',type=Path,default=OUT)
    p.add_argument('--confidence',type=float,default=.25)
    a=p.parse_args()
    if not 0<=a.confidence<=1:raise ValueError('Confidence must be within [0,1]')
    benchmark(a.annotations,a.predictions,a.output,a.confidence)
