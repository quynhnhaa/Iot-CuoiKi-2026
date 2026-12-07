"""Count each pill / separated fragment in an image. No union crop or defect filter.

Uses existing single-class YOLOv7. A count is a detector estimate, not a certified
camera result. Touching/overlapping objects and tiny fragments may be missed.
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw,ImageOps,ImageFont
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'model'))
from src.common.pill_counting import count_objects
from src.common.counting_dust import filter_dust,POLICY as DUST_POLICY
from infer_yolov7_cpu_safe import load_detector,letterbox,non_max_suppression,scale_coords,CHECKPOINT


def detect_image(model,path,device,image_size=640,confidence=.25,nms_iou=.45):
    started=time.perf_counter()
    with Image.open(path) as raw:
        image=ImageOps.exif_transpose(raw).convert('RGB')
    rgb=np.asarray(image)
    resized=letterbox(rgb,image_size,stride=int(model.stride.max()))[0]
    tensor=torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).to(device).float().unsqueeze(0)/255
    if device.type=='cuda':torch.cuda.synchronize()
    infer_start=time.perf_counter()
    with torch.inference_mode():
        prediction=model(tensor)[0]
        boxes=non_max_suppression(prediction,confidence,nms_iou)[0]
        if len(boxes):boxes[:,:4]=scale_coords(tensor.shape[2:],boxes[:,:4],rgb.shape).round()
    if device.type=='cuda':torch.cuda.synchronize()
    detections=[]
    for x0,y0,x1,y1,score,cls in boxes.cpu().tolist():
        if x1<=x0 or y1<=y0:continue
        detections.append(dict(bbox=[x0,y0,x1-x0,y1-y0],score=score,category_id=int(cls)))
    result=dict(image_path=str(path),image_id=Path(path).stem,
                count=count_objects(detections),detections=detections,
                count_rule='One pill OR one separated fragment counts as one.',
                validation_status='detector_estimate_not_validated_on_this_camera',
                timing_ms=dict(inference_nms=(time.perf_counter()-infer_start)*1000,
                               total=(time.perf_counter()-started)*1000))
    return result,image


def annotate(image,result):
    image=image.copy();draw=ImageDraw.Draw(image)
    font_size=max(18,image.width//60)
    try:font=ImageFont.truetype('DejaVuSans.ttf',font_size)
    except OSError:font=ImageFont.load_default(size=font_size)
    for index,obj in enumerate(result['detections'],1):
        x,y,w,h=obj['bbox']
        draw.rectangle([x,y,x+w,y+h],outline='#00b06b',width=max(2,image.width//500))
        label=f"{index} ({obj['score']:.2f})"
        draw.text((x,max(0,y-font_size-6)),label,font=font,fill='#000000',stroke_width=1,stroke_fill='#ffffff')
    for obj in result.get('dust_candidates',[]):
        x,y,w,h=obj['bbox']
        draw.rectangle([x,y,x+w,y+h],outline='#ff9900',width=max(2,image.width//500))
        draw.text((x,max(0,y-font_size-6)),f"DUST? ({obj['score']:.2f})",font=font,fill='#ff9900',stroke_width=1,stroke_fill='black')
    draw.rectangle([0,0,image.width,font_size+20],fill='black')
    review=f" | REVIEW DUST: {len(result.get('dust_candidates',[]))}" if result.get('needs_dust_review') else ''
    draw.text((8,6),f"PILLS / SEPARATE FRAGMENTS: {result['count']}{review}",font=font,fill='white')
    return image


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',required=True,type=Path)
    p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--image-size',type=int,default=640)
    p.add_argument('--confidence',type=float,default=.25)
    p.add_argument('--nms-iou',type=float,default=.45)
    p.add_argument('--max-images',type=int)
    p.add_argument('--suppress-dust',action='store_true',help='Development heuristic; exclusions are shown and flagged for review')
    args=p.parse_args()
    if args.image_size<32 or args.image_size%32:raise ValueError('image-size must be positive multiple of 32')
    if not 0<args.confidence<=1 or not 0<args.nms_iou<=1:raise ValueError('Thresholds must be in (0,1]')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device)
    suffixes={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}
    paths=[args.input] if args.input.is_file() else sorted(x for x in args.input.rglob('*') if x.suffix.lower() in suffixes)
    if args.max_images is not None:
        if args.max_images<1:raise ValueError('max-images must be positive')
        paths=paths[:args.max_images]
    if not paths:raise ValueError('No input images found')
    output=args.output or ROOT/'model/runs/counting'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(8)
    model=load_detector().to(device).eval()
    records=[];flat=[]
    for index,path in enumerate(paths):
        try:
            result,image=detect_image(model,path,device,args.image_size,args.confidence,args.nms_iou)
            if args.suppress_dust:
                raw_detections=result['detections']
                dust=filter_dust(raw_detections)
                result.update(raw_count=len(raw_detections),raw_detections=raw_detections,
                    detections=dust['detections'],count=len(dust['detections']),dust_candidates=dust['excluded'],
                    needs_dust_review=dust['needs_review'],dust_policy=dust,
                    count_rule='One pill or clear separated fragment = 1; tiny debris candidates excluded and flagged for review')
            result['image_id']=index
            vis_name=f'{index:04d}_{path.stem}.png'
            annotate(image,result).save(output/vis_name)
            result['annotated_image']=str(output/vis_name)
            for obj in result['detections']:flat.append(dict(image_id=index,**obj))
            print(f'{path.name}: {result["count"]}',flush=True)
        except (OSError,ValueError) as error:
            result=dict(image_path=str(path),count=None,error=str(error))
            print(f'ERROR {path.name}: {error}',flush=True)
        records.append(result)
        (output/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
    (output/'config.json').write_text(json.dumps(dict(checkpoint=str(CHECKPOINT),device=str(device),
        image_size=args.image_size,confidence=args.confidence,nms_iou=args.nms_iou,
        suppress_dust=args.suppress_dust,dust_policy=DUST_POLICY if args.suppress_dust else None,
        rule='Each pill or separated fragment = 1; no fragment exclusion; no temporal accumulation.'),indent=2))
    (output/'predictions_coco.json').write_text(json.dumps(flat,indent=2))
    print('Saved:',output)
    if any('error' in r for r in records):raise SystemExit(1)


if __name__=='__main__':main()
