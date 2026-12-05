"""Recognize every pill / separate fragment and count objects by predicted drug class on CPU."""
import argparse
import gc
import json
import math
from statistics import median
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)



DETECTORS=('yolo11n','yolov7')
# Recognition models: same classes and geometry statistics, different encoder/preprocessing.
RECOGNIZERS={
    'dinov2_base':dict(file='recognition.onnx',size=336,interpolation=Image.Resampling.BICUBIC,normalize=True),
    'dinov2_small':dict(file='recognition_dinov2_small.onnx',size=336,interpolation=Image.Resampling.BICUBIC,normalize=True),
    'mobileclip2_s0':dict(file='recognition_mobileclip2_s0.onnx',size=256,interpolation=Image.Resampling.BILINEAR,normalize=False),
}
# Defect (broken/chipped pill) classifiers; same threshold semantics, different backbone and input size.
DEFECTS={
    'effnet_b2':dict(file='defect_effnet_b2.onnx',size=256),
    'effnet_v2s':dict(file='defect.onnx',size=224),
}
DEFECT_CROP_MODES=('margin','mask_others','tight')  # region fed to the defect model
DEFAULT_CONFIG=dict(threads=4,confidence=.25,nms_iou=.45,count_only=False,defect=True,suppress_dust=False,
                    detector='yolo11n',refine_roi=True,roi_max_regions=2,recognizer='dinov2_small',defect_model='effnet_b2',defect_crop_mode='margin')


def validate_runtime_config(config):
    if not isinstance(config,dict) or set(config)-set(DEFAULT_CONFIG):
        raise ValueError('Invalid config keys; allowed: '+', '.join(DEFAULT_CONFIG))
    result=dict(DEFAULT_CONFIG,**config)
    if type(result['threads']) is not int or result['threads']<1:
        raise ValueError('threads must be a positive integer')
    if type(result['roi_max_regions']) is not int or result['roi_max_regions']<1:
        raise ValueError('roi_max_regions must be a positive integer')
    for key in ['confidence','nms_iou']:
        value=result[key]
        if type(value) not in (int,float) or not 0<value<=1:
            raise ValueError(key+' must be numeric in (0, 1]')
    if result['detector'] not in DETECTORS:
        raise ValueError('detector must be one of: '+', '.join(DETECTORS))
    if result['recognizer'] not in RECOGNIZERS:
        raise ValueError('recognizer must be one of: '+', '.join(RECOGNIZERS))
    if result['defect_model'] not in DEFECTS:
        raise ValueError('defect_model must be one of: '+', '.join(DEFECTS))
    if result['defect_crop_mode'] not in DEFECT_CROP_MODES:
        raise ValueError('defect_crop_mode must be one of: '+', '.join(DEFECT_CROP_MODES))
    for key in ['count_only','defect','suppress_dust','refine_roi']:
        if type(result[key]) is not bool:raise ValueError(key+' must be boolean')
    return result


def load_runtime_config(path):
    path=Path(path)
    return validate_runtime_config(json.loads(path.read_text()) if path.is_file() else {})


# Mirrors model/src/common/counting_dust.py; parity-tested for Pi deployment.
DUST_POLICY=dict(version='context_dust_v1_development',area_ratio=.10,max_dust_confidence=.50,
            anchor_confidence=.70,min_anchors=3)


def filter_dust(objects,area_ratio=.10,max_dust_confidence=.50,anchor_confidence=.70,min_anchors=3):
    if not 0<area_ratio<1 or not 0<max_dust_confidence<anchor_confidence<=1 or min_anchors<1:
        raise ValueError('Invalid dust policy parameters')
    # Standalone copy of shared bbox validation; no repo-only import on Pi.
    for obj in objects:
        box=obj['bbox']
        if len(box)!=4 or not all(math.isfinite(float(v)) for v in box) or box[2]<=0 or box[3]<=0:
            raise ValueError(f'Invalid xywh bbox: {box}')
    if any('score' not in o or not math.isfinite(float(o['score'])) or not 0<=o['score']<=1 for o in objects):
        raise ValueError('Dust policy requires finite detector scores in [0,1]')
    anchors=[o['bbox'][2]*o['bbox'][3] for o in objects if o['score']>=anchor_confidence]
    reference=median(anchors) if len(anchors)>=min_anchors else None
    kept=[];excluded=[]
    for obj in objects:
        ratio=obj['bbox'][2]*obj['bbox'][3]/reference if reference else None
        if ratio is not None and ratio<=area_ratio and obj['score']<max_dust_confidence:
            excluded.append(dict(**obj,relative_area=ratio,reason='small_low_confidence_dust_candidate'))
        else:kept.append(obj)
    return dict(detections=kept,excluded=excluded,reference_median_area=reference,
                reference_count=len(anchors),applied=reference is not None,
                needs_review=bool(excluded) or (bool(objects) and reference is None and
                                             any(o['score']<max_dust_confidence for o in objects)),
                policy=dict(DUST_POLICY,area_ratio=area_ratio,max_dust_confidence=max_dust_confidence,
                            anchor_confidence=anchor_confidence,min_anchors=min_anchors))


# Mirrors model/src/common/counting_roi.py (+ pill_counting.iou); parity-tested for Pi deployment.
ROI_POLICY=dict(version='roi_subbox_v2_ncnn_trial_ranked',weak_confidence=.05,
                confidence=.25,refined_confidence=.5,padding=.35,max_regions=3,
                proposal_area_ratio=[.15,.75],proposal_containment=.8,center_offset=.12,
                replacement_area_ratio=[.1,.85],replacement_containment=.75,
                minimum_union_coverage=.5,maximum_pair_iou=.3,duplicate_containment=.8)


def _validate_box(box):
    if len(box)!=4 or not all(math.isfinite(float(v)) for v in box) or box[2]<=0 or box[3]<=0:
        raise ValueError(f'Invalid xywh bbox: {box}')


def box_iou(a,b):
    _validate_box(a);_validate_box(b)
    w=max(0.,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    h=max(0.,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    inter=w*h
    return inter/(a[2]*a[3]+b[2]*b[3]-inter)


def intersection(a,b):
    return max(0,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))*max(0,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))


def union_coverage(anchor,boxes):
    """Exact rectangle union, clipped to the original cluster."""
    rectangles=[]
    for b in boxes:
        x0=max(anchor[0],b[0]);x1=min(anchor[0]+anchor[2],b[0]+b[2])
        y0=max(anchor[1],b[1]);y1=min(anchor[1]+anchor[3],b[1]+b[3])
        if x1>x0 and y1>y0:rectangles.append((x0,y0,x1,y1))
    xs=sorted({r[i] for r in rectangles for i in (0,2)});area=0
    for left,right in zip(xs,xs[1:]):
        intervals=sorted((y0,y1) for x0,y0,x1,y1 in rectangles if x0<right and x1>left)
        end=-math.inf;length=0
        for low,high in intervals:
            length+=max(0,high-max(low,end));end=max(end,high)
        area+=(right-left)*length
    return area/(anchor[2]*anchor[3])


def propose_regions(strong,weak,image_size):
    width,height=image_size
    if width<=0 or height<=0:raise ValueError('Invalid image size')
    for o in [*strong,*weak]:
        _validate_box(o['bbox'])
        if not math.isfinite(o['score']):raise ValueError('Invalid score')
    regions=[]
    for index,anchor in enumerate(strong):
        a=anchor['bbox'];area=a[2]*a[3]
        for candidate in sorted(weak,key=lambda o:-o['score']):
            b=candidate['bbox'];ratio=b[2]*b[3]/area
            offset=math.hypot((b[0]+b[2]/2-a[0]-a[2]/2)/a[2],(b[1]+b[3]/2-a[1]-a[3]/2)/a[3])
            if (.05<=candidate['score']<.25 and .15<=ratio<=.75
                    and intersection(a,b)/(b[2]*b[3])>=.8 and offset>=.12
                    and not any(box_iou(b,o['bbox'])>=.5 for j,o in enumerate(strong) if j!=index)):
                pad=.35*max(a[2:])
                roi=[max(0,math.floor(a[0]-pad)),max(0,math.floor(a[1]-pad)),
                     min(width,math.ceil(a[0]+a[2]+pad)),min(height,math.ceil(a[1]+a[3]+pad))]
                regions.append(dict(owner=index,roi=roi,weak_candidate=candidate))
                break
    # Spend the limited ROI budget on the most credible weak evidence first (ties keep detection order).
    regions.sort(key=lambda r:-r['weak_candidate']['score'])
    return regions


def refine_count(strong,weak,image_size,detect_crop,max_regions=3):
    """detect_crop(xyxy ROI) returns crop-local xywh detections.

    Replace ONE original cluster only when >=2 distinct confident boxes lie mostly
    inside it and jointly cover >=50% of its rectangle. Weak candidates never count.
    """
    if not isinstance(max_regions,int) or max_regions<0:raise ValueError('Invalid ROI budget')
    proposals=propose_regions(strong,weak,image_size)
    detections=list(strong);events=[];used=[]
    for proposal in proposals:
        if len(events)>=max_regions:break
        index=proposal['owner'];anchor=strong[index];a=anchor['bbox']
        if any(box_iou(a,b)>.3 for b in used):continue
        event=dict(**proposal,accepted=False,reason='insufficient distinct confident boxes')
        x,y,x1,y1=proposal['roi'];mapped=[]
        try:
            for o in detect_crop(proposal['roi']):
                _validate_box(o['bbox'])
                if not math.isfinite(o['score']):raise ValueError('Invalid crop score')
                b=o['bbox'];b=[b[0]+x,b[1]+y,b[2],b[3]]
                if (o['score']<.5 or b[0]<x or b[1]<y or b[0]+b[2]>x1+.01 or b[1]+b[3]>y1+.01):continue
                ratio=b[2]*b[3]/(a[2]*a[3])
                if not .1<=ratio<=.85 or intersection(a,b)/(b[2]*b[3])<.75:continue
                if any(box_iou(b,p['bbox'])>=.45 or intersection(b,p['bbox'])/min(b[2]*b[3],p['bbox'][2]*p['bbox'][3])>=.8
                       for p in detections if p is not anchor):continue
                mapped.append(dict(o,bbox=b,source='roi_refinement'))
            event['candidates']=mapped
            distinct=all(box_iou(p['bbox'],q['bbox'])<=.3 and
                         intersection(p['bbox'],q['bbox'])/min(p['bbox'][2]*p['bbox'][3],q['bbox'][2]*q['bbox'][3])<.8
                         for i,p in enumerate(mapped) for q in mapped[i+1:])
            coverage=union_coverage(a,[p['bbox'] for p in mapped])
            event['union_coverage']=coverage
            if 2<=len(mapped)<=4 and distinct and coverage>=.5:
                detections.remove(anchor);detections.extend(mapped);used.append(a)
                event.update(accepted=True,reason='replaced cluster with distinct confident boxes')
        except Exception as exc:
            event['reason']=f'crop failed; original preserved: {type(exc).__name__}: {exc}'
        events.append(event)
    return dict(detections=detections,events=events,roi_calls=len(events),
                proposed_regions=len(proposals),budget_exhausted=len(proposals)>max_regions,
                policy=dict(ROI_POLICY,max_regions=max_regions))


def geometry(bounds, image_size):
    left, top, right, bottom = bounds
    iw, ih = image_size
    cw, ch = max(1., right-left), max(1., bottom-top)
    wr, hr = cw/iw, ch/ih
    return np.array([wr, hr, math.hypot(wr,hr), math.sqrt(wr*hr),
                     max(cw,ch)/min(cw,ch), math.log1p(math.hypot(cw,ch))/10], dtype=np.float32)


def normalized_tensor(image,normalize=True):
    array = np.asarray(image, dtype=np.float32)/255.
    if normalize:
        array = (array-MEAN)/STD
    return np.ascontiguousarray(array.transpose(2,0,1)[None])


def recognition_tensor(image,size=336,interpolation=Image.Resampling.BICUBIC,normalize=True):
    w, h = image.size
    arr = np.asarray(image)
    color = tuple(int(x) for x in np.array([arr[0,0],arr[0,-1],arr[-1,0],arr[-1,-1]]).mean(0))
    side = max(w,h)
    left, top = (side-w)//2, (side-h)//2
    image = ImageOps.expand(image, (left,top,side-w-left,side-h-top), fill=color)
    return normalized_tensor(image.resize((size,size), interpolation),normalize)


def defect_tensor(image,size=224):
    return normalized_tensor(image.resize((size,size), Image.Resampling.BILINEAR))


def defect_crops(image,detections,mode='margin'):
    """Regions fed to the defect model, one per detection.

    margin: box + 8% margin (as recognition). tight: box only. mask_others: margin crop with the other
    detections' boxes painted with the median colour of pixels outside all boxes, so a neighbour's
    fragment inside the margin is not judged as this pill's defect. Mirrors the B2 notebook.
    """
    if mode not in DEFECT_CROP_MODES:
        raise ValueError('defect_crop_mode must be one of: '+', '.join(DEFECT_CROP_MODES))
    rgb=np.asarray(image.convert('RGB'))
    height,width=rgb.shape[:2]
    boxes=[tuple(int(v) for v in d[:4]) for d in detections]
    background=np.zeros(3,np.uint8)
    if mode=='mask_others' and len(boxes)>1:
        outside=np.ones((height,width),bool)
        for a0,b0,a1,b1 in boxes:outside[max(0,b0):max(0,b1),max(0,a0):max(0,a1)]=False
        if outside.any():background=np.median(rgb[outside],axis=0).astype(np.uint8)
    crops=[]
    for index,det in enumerate(detections):
        left,top,right,bottom=crop_bounds(det[:4],image.size)
        x0,y0,x1,y1=boxes[index]
        x0,y0,x1,y1=max(0,x0),max(0,y0),min(width,x1),min(height,y1)
        if mode=='tight' and x1>x0 and y1>y0:
            crops.append(Image.fromarray(rgb[y0:y1,x0:x1]));continue
        patch=rgb[top:bottom,left:right].copy()
        if mode=='mask_others':
            hide=np.zeros(patch.shape[:2],bool)
            for j,(a0,b0,a1,b1) in enumerate(boxes):
                if j!=index:hide[max(0,b0-top):max(0,b1-top),max(0,a0-left):max(0,a1-left)]=True
            hide[max(0,y0-top):max(0,y1-top),max(0,x0-left):max(0,x1-left)]=False
            patch[hide]=background
        crops.append(Image.fromarray(patch))
    return crops


def detector_tensor(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2])==0:
        raise ValueError('Image must be nonempty RGB uint8 HxWx3.')
    h,w = rgb.shape[:2]
    ratio = min(640/h,640/w)
    new_w,new_h = round(w*ratio),round(h*ratio)
    # Fixed 640 square matches ONNX input; no auto/stride-dependent shape.
    dw,dh = (640-new_w)/2,(640-new_h)/2
    resized = cv2.resize(rgb,(new_w,new_h),interpolation=cv2.INTER_LINEAR) if (new_w,new_h)!=(w,h) else rgb
    padded = cv2.copyMakeBorder(resized,round(dh-.1),round(dh+.1),round(dw-.1),round(dw+.1),cv2.BORDER_CONSTANT,value=(114,114,114))
    return np.ascontiguousarray(padded.transpose(2,0,1)[None],dtype=np.float32)/255., ratio, (dw,dh)


def restore_boxes(boxes,ratio,pad,image_size):
    result = boxes.copy()
    result[:,[0,2]] = np.clip((result[:,[0,2]]-pad[0])/ratio,0,image_size[0])
    result[:,[1,3]] = np.clip((result[:,[1,3]]-pad[1])/ratio,0,image_size[1])
    return np.round(result)


def nms(boxes,scores,iou_threshold,max_detections=300):
    """Greedy NMS on xyxy boxes; returns kept indices, highest score first."""
    order = np.argsort(-scores)[:30000]
    keep = []
    while len(order) and len(keep)<max_detections:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        overlap = np.maximum(0,np.minimum(boxes[i,2:],boxes[rest,2:])-np.maximum(boxes[i,:2],boxes[rest,:2]))
        intersection = overlap.prod(1)
        area_i = np.maximum(0,boxes[i,2:]-boxes[i,:2]).prod()
        area_rest = np.maximum(0,boxes[rest,2:]-boxes[rest,:2]).prod(1)
        iou = intersection / np.maximum(area_i+area_rest-intersection,1e-9)
        order = rest[iou<=iou_threshold]
    return np.array(keep,dtype=np.int64)


def decode_detections(prediction,confidence=.25,iou_threshold=.45):
    raw = prediction[0]
    if raw.shape[-1] != 6:
        raise ValueError('Expected single-class YOLO output [1,N,6].')
    # This repo's YOLOv7 NMS uses objectness alone for nc == 1.
    scores = raw[:,4]
    selected = raw[(raw[:,4]>confidence)&(scores>confidence)]
    scores = scores[(raw[:,4]>confidence)&(scores>confidence)]
    if not len(scores):
        return np.empty((0,5),np.float32)
    boxes = np.concatenate([selected[:,:2]-selected[:,2:4]/2, selected[:,:2]+selected[:,2:4]/2],axis=1)
    keep = nms(boxes,scores,iou_threshold)
    return np.column_stack([boxes[keep],scores[keep]]).astype(np.float32)


def decode_yolo11(prediction,confidence=.25,iou_threshold=.45):
    """YOLO11 single-class output [1,5,N] (cx,cy,w,h,score; no objectness) -> [K,5] xyxy+score."""
    if prediction.ndim!=3 or prediction.shape[1]!=5:
        raise ValueError('Expected single-class YOLO11 output [1,5,N].')
    raw = prediction[0].T
    raw = raw[raw[:,4]>=confidence]
    if not len(raw):
        return np.empty((0,5),np.float32)
    boxes = np.concatenate([raw[:,:2]-raw[:,2:4]/2, raw[:,:2]+raw[:,2:4]/2],axis=1)
    keep = nms(boxes,raw[:,4],iou_threshold)
    return np.column_stack([boxes[keep],raw[keep,4]]).astype(np.float32)


def crop_bounds(box,image_size):
    x0,y0,x1,y1 = box
    if x1<=x0 or y1<=y0:
        raise ValueError('Invalid crop box.')
    margin = .08*max(x1-x0,y1-y0)
    iw,ih = image_size
    bounds = max(0,int(x0-margin)),max(0,int(y0-margin)),min(iw,int(x1+margin)),min(ih,int(y1+margin))
    if bounds[2]<=bounds[0] or bounds[3]<=bounds[1]:
        raise ValueError('Crop outside image.')
    return bounds


def scene_status(count):
    return 'NO_DETECTION' if count==0 else 'SINGLE_BOX' if count==1 else 'MULTIPLE_BOXES'


def softmax(logits):
    z=logits[0]-logits[0].max()
    p=np.exp(z)
    return p/p.sum()


class OnnxSession:
    """One CPU ONNX Runtime session."""
    def __init__(self,path,threads):
        import onnxruntime as ort
        path=Path(path)
        if not path.is_file():
            raise FileNotFoundError(f'Missing model file: {path.name} (expected at {path})')
        options=ort.SessionOptions()
        options.intra_op_num_threads=threads
        options.inter_op_num_threads=1
        options.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        self.session=ort.InferenceSession(str(path),options,providers=['CPUExecutionProvider'])
    def run(self,feed):
        return self.session.run(None,feed)[0]


def open_session(path,threads):
    return OnnxSession(path,threads)


class SessionCache:
    """Keeps loaded sessions between images so repeated detection does not reload models."""
    def __init__(self,threads):
        self.threads=threads
        self.sessions={}
    def get(self,path):
        """Return (session, load_ms); load_ms is 0 on a cache hit."""
        key=Path(path)
        if key in self.sessions:
            return self.sessions[key],0.
        started=time.perf_counter()
        session=open_session(key,self.threads)
        self.sessions[key]=session
        return session,(time.perf_counter()-started)*1000
    def close(self):
        self.sessions.clear()
        gc.collect()


def run_session_many(path,feeds,threads,cache=None):
    if cache is not None:
        session,load_ms=cache.get(path)
    else:
        started=time.perf_counter()
        session=open_session(path,threads)
        load_ms=(time.perf_counter()-started)*1000
    outputs=[]
    inference_ms=0.
    try:
        for feed in feeds:
            began=time.perf_counter()
            outputs.append(session.run(feed))
            inference_ms+=(time.perf_counter()-began)*1000
    finally:
        if cache is None:
            del session
            gc.collect()
    return outputs,dict(load_ms=load_ms,inference_ms=inference_ms)


def run_session(path,feeds,threads,cache=None):
    outputs,timing=run_session_many(path,[feeds],threads,cache)
    return outputs[0],timing


def detect_yolo11n(rgb,bundle,threads,confidence,nms_iou,refine_roi,cache=None,roi_max_regions=2):
    """YOLO11n pass at the weak floor, then optional ROI refinement.

    Returns (detections [K,5] xyxy+score, per-box source, baseline_count, roi dict|None, timing).
    """
    height,width=rgb.shape[:2]
    path=Path(bundle)/'detector_yolo11n.onnx'
    if cache is not None:
        session,load_ms=cache.get(path)
    else:
        started=time.perf_counter()
        session=open_session(path,threads)
        load_ms=(time.perf_counter()-started)*1000
    inference=[0.]
    def run(array,floor):
        tensor,ratio,pad=detector_tensor(array)
        began=time.perf_counter()
        output=session.run({'images':tensor})
        inference[0]+=(time.perf_counter()-began)*1000
        found=decode_yolo11(output,floor,nms_iou)
        if len(found):
            found[:,:4]=restore_boxes(found[:,:4],ratio,pad,(array.shape[1],array.shape[0]))
            found=found[(found[:,2]>found[:,0])&(found[:,3]>found[:,1])]
        return [dict(bbox=[float(x0),float(y0),float(x1-x0),float(y1-y0)],score=float(score),category_id=1)
                for x0,y0,x1,y1,score in found]
    try:
        candidates=run(rgb,min(ROI_POLICY['weak_confidence'],confidence))
        strong=[o for o in candidates if o['score']>=confidence]
        roi=None;final=strong
        if refine_roi:
            def detect_crop(region):
                x0,y0,x1,y1=region
                return run(np.ascontiguousarray(rgb[y0:y1,x0:x1]),ROI_POLICY['confidence'])
            roi=refine_count(strong,candidates,(width,height),detect_crop,roi_max_regions)
            final=roi['detections']
    finally:
        if cache is None:
            del session
            gc.collect()
    detections=np.array([[o['bbox'][0],o['bbox'][1],o['bbox'][0]+o['bbox'][2],o['bbox'][1]+o['bbox'][3],o['score']]
                         for o in final],np.float32).reshape(-1,5)
    sources=[o.get('source','detector') for o in final]
    return detections,sources,len(strong),roi,dict(load_ms=load_ms,inference_ms=inference[0])


def predict(image,bundle,threads=4,confidence=.25,defect=True,nms_iou=.45,count_only=False,suppress_dust=False,detector='yolo11n',refine_roi=True,recognizer='dinov2_small',defect_model='effnet_b2',defect_crop_mode='margin',cache=None,roi_max_regions=2):
    if type(roi_max_regions) is not int or roi_max_regions<1:
        raise ValueError('roi_max_regions must be a positive integer')
    if defect_crop_mode not in DEFECT_CROP_MODES:
        raise ValueError('defect_crop_mode must be one of: '+', '.join(DEFECT_CROP_MODES))
    if defect_model not in DEFECTS:
        raise ValueError('defect_model must be one of: '+', '.join(DEFECTS))
    if recognizer not in RECOGNIZERS:
        raise ValueError('recognizer must be one of: '+', '.join(RECOGNIZERS))
    if detector not in DETECTORS:
        raise ValueError('detector must be one of: '+', '.join(DETECTORS))
    if threads<1 or not 0<confidence<=1 or not 0<nms_iou<=1:
        raise ValueError('threads >= 1 and thresholds in (0, 1] required')
    image=image.convert('RGB')
    bundle=Path(bundle)
    metadata=json.loads((bundle/'metadata.json').read_text())
    if metadata.get('format_version') != 1:
        raise ValueError('Unsupported bundle format.')
    rgb=np.asarray(image.convert('RGB'))
    started=time.perf_counter()
    reuse=dict(cache=cache) if cache is not None else {}
    if detector=='yolov7':
        tensor,ratio,pad=detector_tensor(rgb)
        output,timing=run_session(bundle/'detector.onnx',{'image':tensor},threads,**reuse)
        detections=decode_detections(output,confidence,nms_iou)
        if len(detections):
            detections[:,:4]=restore_boxes(detections[:,:4],ratio,pad,image.size)
            detections=detections[(detections[:,2]>detections[:,0])&(detections[:,3]>detections[:,1])]
        sources=['detector']*len(detections)
        baseline_count=len(detections);roi=None
    else:
        detections,sources,baseline_count,roi,timing=detect_yolo11n(
            rgb,bundle,threads,confidence,nms_iou,refine_roi,roi_max_regions=roi_max_regions,**reuse)
    raw_detections=detections.copy()
    raw_sources=list(sources)
    raw_objects=[dict(detection_id=i,bbox=[float(x0),float(y0),float(x1-x0),float(y1-y0)],
                      score=float(score),category_id=0)
                 for i,(x0,y0,x1,y1,score) in enumerate(raw_detections,1)]
    dust=filter_dust(raw_objects) if suppress_dust else None
    if dust is not None:
        kept=[obj['detection_id']-1 for obj in dust['detections']]
        detections=raw_detections[kept]
        sources=[raw_sources[i] for i in kept]
    result=dict(scene_status=scene_status(len(detections)),box_count=len(detections),
                detections=detections.tolist(),timing_ms={'detector':timing},device='CPU',
                model=metadata['recognition_name'])
    result.update(raw_count=len(raw_detections),raw_detections=raw_detections.tolist(),
                  suppress_dust=suppress_dust,dust_candidates=dust['excluded'] if dust else [],
                  needs_dust_review=dust['needs_review'] if dust else False,
                  dust_policy=dust if dust else None)
    result.update(count=len(detections),
                  count_rule='Each pill or separated fragment = 1; no defect exclusion; no temporal accumulation.',
                  validation_status='detector_estimate_not_validated_on_this_camera',
                  detector_config=dict(confidence=confidence,nms_iou=nms_iou,image_size=640,letterbox_auto=False,
                                       refine_roi=bool(refine_roi and detector=='yolo11n'),roi_max_regions=roi_max_regions),
                  mode='count_only' if count_only else 'recognize_and_count_by_class',
                  objects=[dict(object_id=i,bbox=[float(x0),float(y0),float(x1-x0),float(y1-y0)],
                                score=float(score),category_id=0,source=source)
                           for i,((x0,y0,x1,y1,score),source) in enumerate(zip(detections,sources),1)],
                  detector=detector,recognizer=recognizer,defect_model=defect_model,defect_crop_mode=defect_crop_mode,baseline_count=baseline_count,roi=roi)
    if suppress_dust:
        result['count_rule']='Each pill or clear separated fragment = 1; tiny debris candidates excluded and flagged for review; no defect exclusion.'
    result.update(class_counts=None if count_only else {str(c):0 for c in metadata['classes']},
                  classified_count=0,unclassified_count=len(detections))
    if len(detections) and not count_only:
        spec=RECOGNIZERS[recognizer]
        bounds=[crop_bounds(box[:4],image.size) for box in detections]
        mean=np.array(metadata['geo_mean'],np.float32)
        std=np.maximum(np.array(metadata['geo_std'],np.float32),1e-5)
        def recognition_feeds():
            for box in bounds:
                geo=(geometry(box,image.size)-mean)/std
                yield {'image':recognition_tensor(image.crop(box),spec['size'],spec['interpolation'],spec['normalize']),'geometry':geo[None]}
        def execute_objects(path,feeds):
            # Static batch-1 ONNX: reuse one session for all crops of this stage.
            if len(bounds)==1:
                output,timing=run_session(path,next(iter(feeds)),threads,**reuse)
                return [output],timing
            return run_session_many(path,feeds,threads,**reuse)
        logits,timing=execute_objects(bundle/spec['file'],recognition_feeds())
        for obj,output in zip(result['objects'],logits):
            probs=softmax(output)
            index=int(probs.argmax())
            label=str(metadata['classes'][index])
            obj['recognition']=dict(label=label,confidence=float(probs[index]),
                                   probabilities={str(c):float(p) for c,p in zip(metadata['classes'],probs)})
            result['class_counts'][label]+=1
        result['classified_count']=sum(result['class_counts'].values())
        result['unclassified_count']=result['count']-result['classified_count']
        result['timing_ms']['recognition']=timing
        if defect:
            spec_defect=DEFECTS[defect_model]
            crops=defect_crops(image,detections,defect_crop_mode)
            feeds=({'image':defect_tensor(crop,spec_defect['size'])} for crop in crops)
            logits,timing=execute_objects(bundle/spec_defect['file'],feeds)
            for obj,output in zip(result['objects'],logits):
                p=float(softmax(output)[1])
                obj['defect']=dict(p_defect=p,status='DEFECTIVE' if p>=metadata['defect_threshold'] else 'NORMAL')
            result['timing_ms']['defect']=timing
        if len(result['objects'])==1:
            # Preserve existing consumers of single-object JSON.
            result['recognition']=result['objects'][0]['recognition']
            if defect:
                result['defect']=result['objects'][0]['defect']
    result['timing_ms']['total_ms']=(time.perf_counter()-started)*1000
    return result


def annotate(image,result):
    bgr=cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2BGR)
    width=960
    ratio=width/bgr.shape[1]
    bgr=cv2.resize(bgr,(width,max(1,round(bgr.shape[0]*ratio))))
    for obj,(x0,y0,x1,y1,score) in zip(result['objects'],result['detections']):
        left,top,right,bottom=[round(x*ratio) for x in (x0,y0,x1,y1)]
        defective=obj.get('defect',{}).get('status')=='DEFECTIVE'
        color=(40,40,235) if defective else (255,160,0) if obj.get('source')=='roi_refinement' else (0,190,255)
        cv2.rectangle(bgr,(left,top),(right,bottom),color,2)
        label=f"#{obj['object_id']}"
        if 'recognition' in obj:
            label+=f" {obj['recognition']['label']} {obj['recognition']['confidence']:.1%}"
        else:
            label+=f' ({score:.2f})'
        if 'defect' in obj:
            label+=' '+obj['defect']['status']
        cv2.putText(bgr,label,(max(0,min(left,width-500)),max(18,top-6)),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    for obj in result.get('dust_candidates',[]):
        x,y,w,h=obj['bbox']
        left,top,right,bottom=[round(v*ratio) for v in (x,y,x+w,y+h)]
        color=(0,140,255)
        cv2.rectangle(bgr,(left,top),(right,bottom),color,2)
        cv2.putText(bgr,f"DUST? {obj['score']:.2f}",(max(0,min(left,width-180)),max(18,top-6)),
                    cv2.FONT_HERSHEY_SIMPLEX,.5,color,1,cv2.LINE_AA)
    lines=[f"COUNT: {result['count']} | "+result['scene_status']]
    total_ms=result.get('timing_ms',{}).get('total_ms')
    if total_ms:
        # Processing speed of this image (detector + recognition + defect), excluding file read/write.
        lines[0]+=f' | FPS: {1000/total_ms:.2f} ({total_ms:.0f} ms)'
    if result.get('suppress_dust'):
        lines.append(f"RAW: {result['raw_count']} | DUST?: {len(result['dust_candidates'])} | REVIEW: {result['needs_dust_review']}")
    if result.get('class_counts') is not None:
        lines.extend(f'{label}: {count}' for label,count in result['class_counts'].items())
    height=45+25*(len(lines)-1)
    canvas=cv2.copyMakeBorder(bgr,height,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
    for i,line in enumerate(lines):
        cv2.putText(canvas,line,(10,30+25*i),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1,cv2.LINE_AA)
    return canvas


IMAGE_EXTENSIONS={'.jpg','.jpeg','.png','.bmp','.webp','.tif','.tiff'}


class Predictor:
    """Loads each ONNX model once and reuses it for every image (camera loop / folder / watch).

    keep_loaded=None keeps models resident except with the large dinov2_base recognizer, which is
    loaded and released per stage to bound RAM. Options match runtime-config.json.
    """
    def __init__(self,bundle,keep_loaded=None,**config):
        self.bundle=Path(bundle)
        self.config=validate_runtime_config(config)
        self.keep_loaded=self.config['recognizer']!='dinov2_base' if keep_loaded is None else bool(keep_loaded)
        self.cache=SessionCache(self.config['threads']) if self.keep_loaded else None
    def predict(self,image,**overrides):
        if 'threads' in overrides:
            raise ValueError('threads is fixed when the Predictor is created')
        options=validate_runtime_config(dict(self.config,**overrides))
        return predict(image,self.bundle,cache=self.cache,**options)
    def close(self):
        if self.cache is not None:
            self.cache.close()


def process_directory(predictor,input_dir,output_dir,annotate_images=False,seen=None,settle_seconds=1.0):
    """Process new images in input_dir with one loaded Predictor; write <stem>.json (and <stem>.jpg).

    Returns [(path, result)]. Files already in `seen` (path, mtime) or modified within settle_seconds
    (possibly still being written) are skipped. A bad image yields an ERROR result and the loop continues.
    """
    input_dir=Path(input_dir);output_dir=Path(output_dir)
    seen=set() if seen is None else seen
    now=time.time()
    processed=[]
    for path in sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS):
        stat=path.stat();key=(path.name,stat.st_mtime_ns)
        if key in seen or now-stat.st_mtime<settle_seconds:
            continue
        seen.add(key)
        failed=False;image=None
        try:
            with Image.open(path) as raw:
                image=ImageOps.exif_transpose(raw).convert('RGB')
            result=predictor.predict(image)
        except Exception as error:
            failed=True
            result=dict(scene_status='ERROR',count=None,box_count=None,error=str(error))
        result['input_image']=str(path)
        output_dir.mkdir(parents=True,exist_ok=True)
        (output_dir/f'{path.stem}.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
        if annotate_images and not failed:
            if not cv2.imwrite(str(output_dir/f'{path.stem}.jpg'),annotate(image,result)):
                raise OSError(f'Cannot write annotated image for {path.name}')
        processed.append((path,result))
    return processed


def main():
    preliminary=argparse.ArgumentParser(add_help=False)
    preliminary.add_argument('--config',type=Path)
    requested_config=preliminary.parse_known_args()[0].config
    if requested_config is not None and not requested_config.is_file():
        preliminary.error(f'Config does not exist: {requested_config}')
    config_path=requested_config or Path(__file__).with_name('runtime-config.json')
    config=load_runtime_config(config_path)
    parser=argparse.ArgumentParser(description=__doc__,parents=[preliminary])
    parser.add_argument('--bundle',type=Path,default=Path(__file__).with_name('bundle'))
    parser.add_argument('--image',type=Path)
    parser.add_argument('--input-dir',type=Path,help='Process every image in this folder with models loaded once')
    parser.add_argument('--output-dir',type=Path,help='Folder for <name>.json and <name>.jpg when using --input-dir')
    parser.add_argument('--watch',action='store_true',help='With --input-dir: keep polling for new images until Ctrl+C')
    parser.add_argument('--poll-seconds',type=float,default=1.0)
    parser.add_argument('--no-annotated',action='store_true',help='With --input-dir: skip writing annotated images')
    parser.add_argument('--keep-loaded',dest='keep_loaded',action='store_true',default=None,help='Keep models in RAM between images (default except dinov2_base)')
    parser.add_argument('--no-keep-loaded',dest='keep_loaded',action='store_false')
    parser.add_argument('--output',type=Path,default=Path('result.json'))
    parser.add_argument('--annotated',type=Path)
    parser.add_argument('--threads',type=int,default=config['threads'])
    parser.add_argument('--confidence',type=float,default=config['confidence'])
    parser.add_argument('--nms-iou',type=float,default=config['nms_iou'])
    parser.add_argument('--count-only',action='store_true',help='Run detector only; count every pill or separate fragment')
    parser.add_argument('--detector',choices=DETECTORS,default=config['detector'])
    parser.add_argument('--recognizer',choices=tuple(RECOGNIZERS),default=config['recognizer'],help='Recognition model')
    parser.add_argument('--refine-roi',dest='refine_roi',action='store_true',help='YOLO11n only: re-run suspicious clusters on an ROI crop')
    parser.add_argument('--no-refine-roi',dest='refine_roi',action='store_false')
    parser.add_argument('--roi-max-regions',type=int,default=config['roi_max_regions'],help='YOLO11n only: most suspicious clusters re-run per image')
    parser.add_argument('--defect-model',choices=tuple(DEFECTS),default=config['defect_model'],help='Defect classifier')
    parser.add_argument('--defect-crop-mode',choices=DEFECT_CROP_MODES,default=config['defect_crop_mode'],help='Region given to the defect model')
    parser.add_argument('--skip-defect',action='store_true')
    parser.add_argument('--suppress-dust',action='store_true',help='Optional development dust heuristic; exclusions retained and flagged for review')
    parser.add_argument('--recognize',dest='count_only',action='store_false',help='Override configured count-only mode')
    parser.add_argument('--enable-defect',dest='skip_defect',action='store_false')
    parser.add_argument('--no-suppress-dust',dest='suppress_dust',action='store_false')
    parser.set_defaults(count_only=config['count_only'],skip_defect=not config['defect'],suppress_dust=config['suppress_dust'],refine_roi=config['refine_roi'])
    args=parser.parse_args()
    if args.threads<1 or not 0<args.confidence<=1 or not 0<args.nms_iou<=1:
        parser.error('threads >= 1 and thresholds in (0, 1] required')
    if args.roi_max_regions<1:
        parser.error('--roi-max-regions must be >= 1')
    if args.input_dir is not None:
        if args.image is not None or args.output_dir is None:
            parser.error('--input-dir needs --output-dir and cannot be combined with --image')
        if not args.input_dir.is_dir():
            parser.error(f'Not a folder: {args.input_dir}')
        if args.poll_seconds<=0:
            parser.error('--poll-seconds must be positive')
        predictor=Predictor(args.bundle,keep_loaded=args.keep_loaded,threads=args.threads,confidence=args.confidence,
                            nms_iou=args.nms_iou,count_only=args.count_only,defect=not args.skip_defect,
                            suppress_dust=args.suppress_dust,detector=args.detector,refine_roi=args.refine_roi,
                            recognizer=args.recognizer,defect_model=args.defect_model,defect_crop_mode=args.defect_crop_mode,
                            roi_max_regions=args.roi_max_regions)
        seen=set();errors=0
        try:
            while True:
                for path,result in process_directory(predictor,args.input_dir,args.output_dir,not args.no_annotated,seen,
                                                     settle_seconds=1.0 if args.watch else 0.):
                    errors+=result['scene_status']=='ERROR'
                    print(json.dumps(dict(image=path.name,count=result['count'],scene_status=result['scene_status'],
                                          class_counts=result.get('class_counts'),error=result.get('error')),ensure_ascii=False),flush=True)
                if not args.watch:
                    break
                time.sleep(args.poll_seconds)
        except KeyboardInterrupt:
            pass
        finally:
            predictor.close()
        return 1 if errors else 0
    if args.image is None:
        parser.error('--image or --input-dir is required')
    failed=False
    try:
        with Image.open(args.image) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB')
        result=predict(image,args.bundle,args.threads,args.confidence,not args.skip_defect,
                       nms_iou=args.nms_iou,count_only=args.count_only,suppress_dust=args.suppress_dust,
                       detector=args.detector,refine_roi=args.refine_roi,recognizer=args.recognizer,defect_model=args.defect_model,defect_crop_mode=args.defect_crop_mode,
                       roi_max_regions=args.roi_max_regions)
    except Exception as error:
        # CLI boundary: an unreadable image or failed model must never look like zero objects.
        failed=True
        result=dict(scene_status='ERROR',count=None,box_count=None,error=str(error))
    result['input_image']=str(args.image)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    if args.annotated and not failed:
        args.annotated.parent.mkdir(parents=True,exist_ok=True)
        if not cv2.imwrite(str(args.annotated),annotate(image,result)):
            raise OSError(f'Cannot write {args.annotated}')
    print(json.dumps(result,indent=2,ensure_ascii=False))
    return 1 if failed else 0


if __name__=='__main__':
    raise SystemExit(main())
