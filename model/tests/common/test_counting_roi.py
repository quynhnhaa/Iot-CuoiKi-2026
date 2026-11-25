import pytest
from src.common.counting_roi import propose_regions, refine_count


def obj(x,y,w,h,score=.9):
    return dict(bbox=[x,y,w,h],score=score,category_id=1)


def scene():
    return [obj(100,100,200,100),obj(400,100,80,100)], [obj(200,100,90,90,.1)]


def test_proposal_uses_weak_subbox_but_not_duplicate_or_dust():
    strong,weak=scene()
    regions=propose_regions(strong,weak,(600,400))
    assert len(regions)==1 and regions[0]['owner']==0
    assert propose_regions(strong,[obj(100,100,200,100,.1),obj(110,110,5,5,.1)],(600,400))==[]


def test_replace_cluster_and_map_coordinates_without_losing_neighbor():
    strong,weak=scene()
    def detect(roi):
        x,y,_,_=roi
        return [obj(105-x,105-y,80,90),obj(205-x,105-y,85,90)]
    result=refine_count(strong,weak,(600,400),detect)
    assert len(result['detections'])==3
    assert strong[1] in result['detections']
    assert result['detections'][1]['bbox']==[105,105,80,90]
    assert result['events'][0]['accepted']


def test_single_or_overlapping_refined_object_keeps_original():
    strong,weak=scene()
    for boxes in ([obj(75,75,200,100)], [obj(75,75,100,100),obj(76,76,100,100)]):
        result=refine_count(strong,weak,(600,400),lambda roi: boxes)
        assert result['detections']==strong
        assert not result['events'][0]['accepted']


def test_neighbor_in_crop_is_not_added_twice():
    strong,weak=scene()
    def detect(roi):
        x,y,_,_=roi
        return [obj(105-x,105-y,80,90),obj(205-x,105-y,85,90),obj(400-x,100-y,80,100)]
    assert len(refine_count(strong,weak,(600,400),detect)['detections'])==3


def test_budget_and_errors_preserve_original():
    strong,weak=scene()
    result=refine_count(strong,weak,(600,400),lambda roi: [],max_regions=0)
    assert result['detections']==strong and not result['events']
    def fail(roi):raise RuntimeError('backend unavailable')
    result=refine_count(strong,weak,(600,400),fail)
    assert result['detections']==strong and 'backend unavailable' in result['events'][0]['reason']


def test_region_is_clipped_to_image_and_budget_is_validated():
    regions=propose_regions([obj(0,0,200,100)],[obj(100,0,90,90,.1)],(300,200))
    assert regions[0]['roi'][0:2]==[0,0]
    with pytest.raises(ValueError):
        refine_count([],[],(600,400),lambda roi: [],max_regions=-1)


def test_contained_neighbor_is_not_counted_again_when_crop_box_changes_size():
    strong=[obj(100,100,200,100),obj(200,100,30,100)]
    weak=[obj(100,100,80,100,.1)]
    def detect(roi):
        x,y,_,_=roi
        return [obj(100-x,100-y,80,100),obj(180-x,100-y,80,100)]
    assert refine_count(strong,weak,(600,400),detect)['detections']==strong


def test_coverage_uses_union_not_sum_of_overlapping_rectangles():
    strong,weak=scene()
    def detect(roi):
        x,y,_,_=roi
        return [obj(100-x,100-y,100,50),obj(160-x,100-y,100,50)]
    result=refine_count(strong,weak,(600,400),detect)
    assert result['detections']==strong


def test_crop_does_not_split_one_large_box_and_its_contained_duplicate():
    strong,weak=scene()
    def detect(roi):
        x,y,_,_=roi
        return [obj(100-x,100-y,160,100),obj(140-x,110-y,40,60)]
    assert refine_count(strong,weak,(600,400),detect)['detections']==strong


def test_positive_budget_bounds_inference_calls():
    strong=[obj(100+400*i,100,200,100) for i in range(4)]
    weak=[obj(200+400*i,100,90,90,.1) for i in range(4)]
    calls=[]
    def detect(roi):calls.append(roi);return []
    result=refine_count(strong,weak,(2000,400),detect,max_regions=2)
    assert len(calls)==result['roi_calls']==2 and result['budget_exhausted']
