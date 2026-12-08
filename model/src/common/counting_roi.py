"""Experimental, bounded ROI refinement. Coordinates are EXIF-oriented xywh.

Weak boxes only propose crops; they are NEVER counted directly. Decisions and
backend failures remain visible. No image names, ground-truth counts or fixed ROIs.
"""
import math
from .pill_counting import iou, _validate

POLICY = dict(version='roi_subbox_v2_development', weak_confidence=.05,
              confidence=.25, refined_confidence=.5, padding=.35, max_regions=3,
              proposal_area_ratio=[.15,.75], proposal_containment=.8, center_offset=.12,
              replacement_area_ratio=[.1,.85], replacement_containment=.75,
              minimum_union_coverage=.5, maximum_pair_iou=.3, duplicate_containment=.8)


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
        _validate(o['bbox'])
        if not math.isfinite(o['score']):raise ValueError('Invalid score')
    regions=[]
    for index,anchor in enumerate(strong):
        a=anchor['bbox'];area=a[2]*a[3]
        for candidate in weak:
            b=candidate['bbox'];ratio=b[2]*b[3]/area
            offset=math.hypot((b[0]+b[2]/2-a[0]-a[2]/2)/a[2],(b[1]+b[3]/2-a[1]-a[3]/2)/a[3])
            if (.05<=candidate['score']<.25 and .15<=ratio<=.75
                    and intersection(a,b)/(b[2]*b[3])>=.8 and offset>=.12
                    and not any(iou(b,o['bbox'])>=.5 for j,o in enumerate(strong) if j!=index)):
                pad=.35*max(a[2:])
                roi=[max(0,math.floor(a[0]-pad)),max(0,math.floor(a[1]-pad)),
                     min(width,math.ceil(a[0]+a[2]+pad)),min(height,math.ceil(a[1]+a[3]+pad))]
                regions.append(dict(owner=index,roi=roi,weak_candidate=candidate))
                break
    return regions


def refine_count(strong,weak,image_size,detect_crop,max_regions=3):
    """detect_crop(xyxy ROI) returns crop-local xywh detections.

    Only replace ONE original cluster when >=2 distinct confident boxes lie
    mostly inside it and jointly cover >=50% of its bounding rectangle. Existing
    neighboring objects stay untouched; refined duplicates of them are ignored.
    """
    if not isinstance(max_regions,int) or max_regions<0:raise ValueError('Invalid ROI budget')
    proposals=propose_regions(strong,weak,image_size)
    detections=list(strong);events=[];used=[]
    for proposal in proposals:
        if len(events)>=max_regions:break
        index=proposal['owner'];anchor=strong[index];a=anchor['bbox']
        if any(iou(a,b)>.3 for b in used):continue
        event=dict(**proposal,accepted=False,reason='insufficient distinct confident boxes')
        x,y,x1,y1=proposal['roi'];mapped=[]
        try:
            for o in detect_crop(proposal['roi']):
                _validate(o['bbox'])
                if not math.isfinite(o['score']):raise ValueError('Invalid crop score')
                b=o['bbox'];b=[b[0]+x,b[1]+y,b[2],b[3]]
                if (o['score']<.5 or b[0]<x or b[1]<y or b[0]+b[2]>x1+.01 or b[1]+b[3]>y1+.01):continue
                ratio=b[2]*b[3]/(a[2]*a[3])
                if not .1<=ratio<=.85 or intersection(a,b)/(b[2]*b[3])<.75:continue
                if any(iou(b,p['bbox'])>=.45 or intersection(b,p['bbox'])/min(b[2]*b[3],p['bbox'][2]*p['bbox'][3])>=.8
                       for p in detections if p is not anchor):continue
                mapped.append(dict(o,bbox=b,source='roi_refinement'))
            event['candidates']=mapped
            distinct=all(iou(p['bbox'],q['bbox'])<=.3 and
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
                policy=dict(POLICY,max_regions=max_regions))
