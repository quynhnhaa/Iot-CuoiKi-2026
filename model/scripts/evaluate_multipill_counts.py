"""Evaluate user-confirmed count labels in N-vien folders; no bbox GT assumed.

Compare two PRE-FROZEN configurations. No threshold search on these camera images.
Each whole pill or separated fragment counts as one, per the user's rule.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont,ImageOps

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model/scripts'))
from calibrate_pill_counting import decode_candidates,suppress_candidates,write_json,digest
from count_pills_image import load_detector,letterbox,annotate,CHECKPOINT
DEFAULT_INPUT=ROOT/'data/captured/multipill'
DEFAULT_OUTPUT=ROOT/'model/runs/counting/multipill_evaluation_20261124'
DEFAULT_SELECTION=ROOT/'model/runs/counting/calibration_20261124_v2/selection.json'


def folder_count(name):
    match=re.fullmatch(r'(\d+)[-_ ]+(?:vien|viên)',name.strip(),flags=re.IGNORECASE)
    if not match:raise ValueError(f'Unrecognised count label folder: {name}')
    return int(match.group(1))


def count_metrics(records):
    n=len(records)
    errors=[r['pred_count']-r['gt_count'] for r in records]
    return dict(images=n,gt_objects=sum(r['gt_count'] for r in records),
                predicted_objects=sum(r['pred_count'] for r in records),
                exact_count_rate=sum(e==0 for e in errors)/n if n else None,
                mae=sum(abs(e) for e in errors)/n if n else None,
                undercount_images=sum(e<0 for e in errors),overcount_images=sum(e>0 for e in errors),
                missing_count_total=sum(max(0,-e) for e in errors),extra_count_total=sum(max(0,e) for e in errors))


def evaluate(input_dir=DEFAULT_INPUT,output=DEFAULT_OUTPUT,selection=DEFAULT_SELECTION):
    input_dir=Path(input_dir);output=Path(output);selection=Path(selection)
    locked=json.loads(selection.read_text())
    if locked['selection_split']!='validation' or locked['cache_meta']['score_rule']!='yolov7_nc1_objectness_only_v2':
        raise ValueError('Expected valid, validation-frozen v2 configuration')
    if digest(CHECKPOINT)!=locked['cache_meta']['checkpoint_sha256']:raise ValueError('Checkpoint changed')
    paths=sorted(p for p in input_dir.rglob('*') if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'})
    if not paths:raise ValueError('No labelled camera images found')
    labels=[]
    for path in paths:
        label=folder_count(path.relative_to(input_dir).parts[0])
        labels.append(dict(image_path=str(path),gt_count=label,folder=path.relative_to(input_dir).parts[0],
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           count_label_source='User confirmed N-vien folder name',bbox_labels=None,capture_session_id=None))
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'count_labels.json',labels)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');torch.set_num_threads(8)
    model=load_detector().to(device).eval()
    recipes={'baseline':dict(confidence=.25,nms_iou=.45),
             'validation_selected':{k:locked['selected'][k] for k in ['confidence','nms_iou']}}
    records={name:[] for name in recipes};summary_rows=[];tiles=[]
    for index,label in enumerate(labels):
        path=Path(label['image_path'])
        with Image.open(path) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
        iw,ih=image.size;rgb=np.asarray(image)
        resized=letterbox(rgb,640,stride=int(model.stride.max()))[0]
        tensor=torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).float().unsqueeze(0).to(device)/255
        with torch.inference_mode():candidates=decode_candidates(model(tensor)[0][0],ih,iw,tensor.shape[2:],.01)
        row=dict(image_path=str(path),folder=label['folder'],gt_count=label['gt_count'])
        for name,params in recipes.items():
            detections=suppress_candidates(candidates,params['confidence'],params['nms_iou'],iw,ih)
            pred_count=len(detections)
            record=dict(**label,pred_count=pred_count,count=pred_count,detections=detections,
                        error=pred_count-label['gt_count'],count_correct=pred_count==label['gt_count'])
            png=output/f'{index:03d}_{name}.png';annotate(image,record).save(png)
            record['annotated_image']=str(png);records[name].append(record)
            row[name]=pred_count;row[name+'_error']=pred_count-label['gt_count']
        summary_rows.append(row);print(row,flush=True)
        tile=Image.new('RGB',(480,520),'white')
        thumb=ImageOps.contain(image,(480,480));tile.paste(thumb,((480-thumb.width)//2,0))
        draw=ImageDraw.Draw(tile)
        font=ImageFont.truetype('DejaVuSans.ttf',18)
        draw.text((5,482),f"{label['folder']} | baseline={row['baseline']} selected={row['validation_selected']}",font=font,fill='black')
        tiles.append(tile)
    for name,r in records.items():write_json(output/f'{name}_records.json',r)
    comparison=dict(configs=recipes,selection_sha256=digest(selection),checkpoint_sha256=digest(CHECKPOINT),
        input_dir=str(input_dir),label_rule='N-vien means N objects per image, explicitly confirmed by user.',
        count_rule='Whole pill OR separated fragment = 1; two separate pieces = 2.',
        unique_file_hashes=len({r['sha256'] for r in labels}),
        scene_annotation_status='No object bbox, touching/small-fragment tags or independent capture-session labels yet.',
        scope='Small count-only image sets are not proof of 99% deployment accuracy; no tuning or training in this evaluation.',
        summary={name:count_metrics(r) for name,r in records.items()},
        by_folder={name:{folder:count_metrics([r for r in rows if r['folder']==folder])
                         for folder in sorted({r['folder'] for r in rows})} for name,rows in records.items()},records=summary_rows)
    write_json(output/'comparison.json',comparison)
    contact=Image.new('RGB',(480*4,520*((len(tiles)+3)//4)),'#dddddd')
    for i,tile in enumerate(tiles):contact.paste(tile,((i%4)*480,(i//4)*520))
    contact.save(output/'contact-sheet.jpg')
    print('SUMMARY',json.dumps(comparison['summary'],indent=2));print('Saved',output)
    return comparison


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=DEFAULT_INPUT)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--selection',type=Path,default=DEFAULT_SELECTION)
    a=p.parse_args();evaluate(a.input,a.output,a.selection)
