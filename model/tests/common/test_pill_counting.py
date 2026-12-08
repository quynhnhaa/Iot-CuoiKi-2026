import pytest
from src.common.pill_counting import match_boxes, score_image, summarize, count_objects


def obj(box, kind='pill'):
    return {'bbox':box,'kind':kind}


def test_count_can_cancel_errors_but_exact_objects_must_fail():
    gt=[obj([0,0,10,10]),obj([30,0,10,10])]
    pred=[obj([0,0,10,10]),obj([90,0,10,10])]
    r=score_image('a',gt,pred)
    assert r['count_correct'] is True
    assert r['objects_correct'] is False
    assert r['missed']==1 and r['extra']==1


def test_duplicate_box_does_not_match_same_object_twice():
    r=score_image('a',[obj([0,0,10,10])],[obj([0,0,10,10]),obj([0,0,10,10])])
    assert r['extra']==1 and not r['count_correct']


def test_two_fragments_count_as_two_not_zero_or_one():
    objects=[obj([0,0,4,4],'fragment'),obj([20,0,4,4],'fragment')]
    assert count_objects(objects)==2
    r=score_image('a',objects,[obj([0,0,4,4]),obj([20,0,4,4])])
    assert r['gt_count']==2 and r['pred_count']==2 and r['objects_correct']


def test_no_shape_or_defect_filter():
    objects=[obj([0,0,10,10],'pill'),obj([30,0,2,2],'fragment')]
    assert count_objects(objects)==2
    with pytest.raises(ValueError):count_objects([obj([0,0,-1,10])])


def test_empty_images_and_summary():
    r=score_image('empty',[],[])
    s=summarize([r])
    assert s['exact_count_rate']==1 and s['mae']==0
    assert s['exact_objects_rate']==1
    assert summarize([])['exact_count_rate'] is None


def test_maximum_matching_can_reassign_ambiguous_pair():
    a=[[0,0,10,10],[5,0,10,10]]
    b=[[2,0,10,10],[0,0,10,10]]
    pairs=match_boxes(a,b,.5)
    assert len(pairs)==2
    assert len({i for i,j in pairs})==2
