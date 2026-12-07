import sys,inspect
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import infer

def scene(scores):
    """One wide cluster per entry, each with one weak candidate of the given score."""
    strong=[dict(bbox=[i*400.,100.,100.,100.],score=.9) for i in range(len(scores))]
    weak=[dict(bbox=[i*400.,100.,45.,90.],score=s) for i,s in enumerate(scores)]
    return strong,weak,(400*len(scores),400)

def test_default_budget_is_two():
    assert infer.DEFAULT_CONFIG['roi_max_regions']==2
    assert inspect.signature(infer.predict).parameters['roi_max_regions'].default==2

def test_highest_weak_scores_are_refined_first():
    strong,weak,size=scene([.06,.20,.12])
    out=infer.refine_count(strong,weak,size,lambda roi:[],max_regions=2)
    assert [e['owner'] for e in out['events']]==[1,2]
    assert out['budget_exhausted'] and out['proposed_regions']==3

def test_best_weak_candidate_represents_cluster():
    strong,weak,size=scene([.06,.10])
    weak.append(dict(bbox=[55.,100.,45.,90.],score=.22))
    out=infer.refine_count(strong,weak,size,lambda roi:[],max_regions=1)
    assert out['events'][0]['owner']==0 and out['events'][0]['weak_candidate']['score']==.22

@pytest.mark.parametrize('bad',[0,-1,1.5,True,'2'])
def test_invalid_budget_rejected(bad):
    with pytest.raises(ValueError):infer.validate_runtime_config(dict(roi_max_regions=bad))
