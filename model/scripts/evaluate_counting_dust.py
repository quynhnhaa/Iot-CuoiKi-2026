"""DEVELOPMENT evaluation of context-relative dust suppression.

The multipill images were already inspected to design this rule. Any success on
these images is development fit, NOT an independent accuracy estimate. No new
threshold search is performed here; policy is written before scoring.
"""
import json
import sys
from pathlib import Path
from PIL import Image,ImageOps
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'));sys.path.insert(0,str(ROOT/'model/scripts'))
from src.common.counting_dust import filter_dust,POLICY
from src.common.pill_counting import score_image,summarize
from calibrate_pill_counting import OUT as CALIBRATION,read_cache,gt_path,suppress_candidates,write_json
from evaluate_multipill_counts import count_metrics
from count_pills_image import annotate

OUT=ROOT/'model/runs/counting/multipill_dust_development_20261124'


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    write_json(OUT/'policy.json',dict(**POLICY,status='DEVELOPMENT_NOT_INDEPENDENT_TEST',
        basis='User excludes tiny debris. Camera development dust ratio ~.061 vs smallest clear fragment ~.197; chosen ratio .10, low-score ceiling .50.',
        warning='Heuristic may reject unseen genuine tiny fragments; exclusions retained and needs_review=true.'))
    path=ROOT/'model/runs/counting/multipill_evaluation_20261124/baseline_records.json'
    original=json.loads(path.read_text());records=[]
    for index,row in enumerate(original):
        dust=filter_dust(row['detections']);count=len(dust['detections'])
        updated=dict(row,raw_count=row['pred_count'],raw_detections=row['detections'],
            detections=dust['detections'],dust_candidates=dust['excluded'],dust_policy=dust,
            needs_dust_review=dust['needs_review'],pred_count=count,count=count,
            error=count-row['gt_count'],count_correct=count==row['gt_count'])
        if dust['excluded'] or dust['needs_review']:
            with Image.open(row['image_path']) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
            png=OUT/f'{index:03d}_dust_review.png';annotate(image,updated).save(png)
            updated['annotated_image']=str(png)
        records.append(updated)
    write_json(OUT/'camera_records.json',records)
    camera=dict(status='development_after_rule_design_not_independent',
        baseline=count_metrics(original),dust_filtered=count_metrics(records),
        excluded_candidates=sum(len(r['dust_candidates']) for r in records),
        images_requiring_review=sum(r['needs_dust_review'] for r in records))
    write_json(OUT/'camera_development_summary.json',camera)
    print('CAMERA DEVELOPMENT',json.dumps(camera,indent=2),flush=True)
    # Check for collateral damage on VAIPE validation, not a new test search.
    gt=json.loads(gt_path('validation').read_text());raw=read_cache(CALIBRATION/'validation_raw.npz')
    grouped={r['id']:[] for r in gt['images']}
    for a in gt['annotations']:grouped[a['image_id']].append({'bbox':a['bbox']})
    baseline=[];filtered=[];changed=[]
    for meta in gt['images']:
        objects=suppress_candidates(raw[str(meta['id'])],.25,.45,meta['width'],meta['height'])
        dust=filter_dust(objects)
        a=score_image(meta['id'],grouped[meta['id']],objects)
        b=score_image(meta['id'],grouped[meta['id']],dust['detections'])
        baseline.append(a);filtered.append(b)
        if dust['excluded']:
            changed.append(dict(file_name=meta['file_name'],baseline=a,filtered=b,excluded=dust['excluded']))
    validation=dict(split='validation',baseline=summarize(baseline),dust_filtered=summarize(filtered),changed_images=changed)
    write_json(OUT/'vaipe_validation_check.json',validation)
    print('VAIPE VALIDATION',json.dumps({k:v for k,v in validation.items() if k!='changed_images'},indent=2),flush=True)


if __name__=='__main__':main()
