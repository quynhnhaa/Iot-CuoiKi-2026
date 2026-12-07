import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from calibrate_pill_counting import suppress_candidates,select_configuration


def test_nms_duplicate_filter_does_not_remove_separate_small_fragment():
    raw=np.array([[0,0,10,10,.9],[1,1,11,11,.8],[20,20,22,22,.85]],dtype=np.float32)
    assert len(suppress_candidates(raw,.25,.45,30,30))==2
    assert len(suppress_candidates(raw,.25,.75,30,30))==3
    assert len(suppress_candidates(raw,.88,.45,30,30))==1


def test_nms_clips_only_after_suppression_and_rejects_zero_area():
    raw=np.array([[-10,-10,-2,-2,.9],[0,0,4,4,.8]],dtype=np.float32)
    objects=suppress_candidates(raw,.25,.45,10,10)
    assert len(objects)==1 and objects[0]['bbox']==[0.,0.,4.,4.]


def test_selection_prefers_true_objects_over_cancelling_count_errors():
    rows=[dict(split='validation',confidence=.25,nms_iou=.45,exact_objects_rate=.98,exact_count_rate=.999,missed_objects=4,extra_objects=4),
          dict(split='validation',confidence=.4,nms_iou=.55,exact_objects_rate=.99,exact_count_rate=.99,missed_objects=2,extra_objects=2)]
    assert select_configuration(rows)['confidence']==.4
    rows[0]['split']='test'
    with pytest.raises(ValueError,match='validation'):select_configuration(rows)


def test_selection_empty_and_ties():
    with pytest.raises(ValueError):select_configuration([])
    common=dict(split='validation',exact_objects_rate=.99,exact_count_rate=.99,missed_objects=1,extra_objects=1)
    a=dict(common,confidence=.25,nms_iou=.45)
    b=dict(common,confidence=.5,nms_iou=.75)
    assert select_configuration([b,a])==a


def test_raw_score_matches_original_single_class_yolov7_nms():
    import torch
    from calibrate_pill_counting import decode_candidates
    from infer_yolov7_cpu_safe import non_max_suppression
    raw=torch.tensor([[5.,5.,4.,4.,.9,.01],[20.,20.,4.,4.,.8,.99]])
    candidates=decode_candidates(raw,32,32,(32,32),.01)
    actual=suppress_candidates(candidates,.25,.45,32,32)
    expected=non_max_suppression(raw.unsqueeze(0).clone(),.25,.45)[0]
    assert len(actual)==len(expected)==2
    assert [round(x['score'],5) for x in actual]==[round(float(x),5) for x in expected[:,4]]
    assert actual[0]['bbox']==[3.,3.,4.,4.]
