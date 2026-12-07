"""Per-frame object counting: EACH pill OR separate broken fragment counts as one.

Count correctness and localization correctness are separate: FP and FN may cancel.
Coordinates are COCO xywh in the EXIF-corrected image coordinate system.
"""
import math


def _validate(box):
    if len(box)!=4 or not all(math.isfinite(float(v)) for v in box) or box[2]<=0 or box[3]<=0:
        raise ValueError(f'Invalid xywh bbox: {box}')


def iou(a,b):
    _validate(a);_validate(b)
    w=max(0.,min(a[0]+a[2],b[0]+b[2])-max(a[0],b[0]))
    h=max(0.,min(a[1]+a[3],b[1]+b[3])-max(a[1],b[1]))
    intersection=w*h
    return intersection/(a[2]*a[3]+b[2]*b[3]-intersection)


def count_objects(objects):
    for o in objects:_validate(o['bbox'])
    return len(objects)  # Deliberately no shape, class, defect or minimum-area filter.


def match_boxes(gt,pred,threshold=.5):
    """Maximum-cardinality bipartite matching, one GT to at most one prediction.

    Edges prefer high IoU, but reassignment avoids greedy lost matches. This is
    cardinality matching, not a claim of maximum summed IoU assignment.
    """
    if not 0<threshold<=1:raise ValueError('IoU threshold must be in (0,1]')
    for box in [*gt,*pred]:_validate(box)
    adjacent=[]
    for box in gt:
        candidates=[(j,iou(box,p)) for j,p in enumerate(pred)]
        adjacent.append([j for j,v in sorted(candidates,key=lambda x:-x[1]) if v>=threshold])
    owners={}
    def augment(index,seen):
        for j in adjacent[index]:
            if j in seen:continue
            seen.add(j)
            if j not in owners or augment(owners[j],seen):
                owners[j]=index;return True
        return False
    for index in range(len(gt)):augment(index,set())
    return sorted((index,j) for j,index in owners.items())


def score_image(image_id,gt,pred,threshold=.5):
    n=count_objects(gt);m=count_objects(pred)
    pairs=match_boxes([o['bbox'] for o in gt],[o['bbox'] for o in pred],threshold)
    gmatch={i for i,j in pairs};pmatch={j for i,j in pairs}
    return dict(image_id=image_id,gt_count=n,pred_count=m,error=m-n,
                count_correct=n==m,objects_correct=len(pairs)==n==m,
                matched=len(pairs),missed=n-len(pairs),extra=m-len(pairs),
                missed_indices=[i for i in range(n) if i not in gmatch],
                extra_indices=[j for j in range(m) if j not in pmatch])


def summarize(records):
    n=len(records)
    gt=sum(r['gt_count'] for r in records);pred=sum(r['pred_count'] for r in records)
    tp=sum(r['matched'] for r in records)
    return dict(images=n,gt_objects=gt,predicted_objects=pred,
                exact_count_rate=sum(r['count_correct'] for r in records)/n if n else None,
                exact_objects_rate=sum(r['objects_correct'] for r in records)/n if n else None,
                mae=sum(abs(r['error']) for r in records)/n if n else None,
                undercount_images=sum(r['error']<0 for r in records),
                overcount_images=sum(r['error']>0 for r in records),
                missed_objects=sum(r['missed'] for r in records),
                extra_objects=sum(r['extra'] for r in records),
                precision=tp/pred if pred else None,recall=tp/gt if gt else None,
                count_correct_but_localization_wrong=sum(r['count_correct'] and not r['objects_correct'] for r in records))
