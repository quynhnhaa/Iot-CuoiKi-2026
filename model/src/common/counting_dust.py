"""Optional context-relative dust heuristic; NOT a trained dust classifier.

A low-score object is excluded only if its bbox area is <=10% of the median area
of >=3 high-confidence objects. Clear fragments/high-score small objects remain.
All exclusions remain visible and require review; never claim certified accuracy.
"""
import math
from statistics import median
from .pill_counting import count_objects

POLICY=dict(version='context_dust_v1_development',area_ratio=.10,max_dust_confidence=.50,
            anchor_confidence=.70,min_anchors=3)


def filter_dust(objects,area_ratio=.10,max_dust_confidence=.50,anchor_confidence=.70,min_anchors=3):
    if not 0<area_ratio<1 or not 0<max_dust_confidence<anchor_confidence<=1 or min_anchors<1:
        raise ValueError('Invalid dust policy parameters')
    count_objects(objects)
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
                policy=dict(POLICY,area_ratio=area_ratio,max_dust_confidence=max_dust_confidence,
                            anchor_confidence=anchor_confidence,min_anchors=min_anchors))
