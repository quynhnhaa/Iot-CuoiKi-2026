import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_camera_counting import evaluate_records


def labelled(path='a.jpg',split='test',session='new_session'):
    return dict(image_path=path,split=split,capture_session_id=session,reviewed=True,
                prior_use='new_counting_capture',gt_count=2,
                objects=[{'bbox':[0,0,4,4]},{'bbox':[10,0,4,4]}])


def test_camera_evaluation_includes_two_fragments():
    row=labelled();prediction=dict(image_path='a.jpg',detections=row['objects'])
    report=evaluate_records([row],[prediction])
    assert report['summary']['exact_count_rate']==1
    assert report['summary']['gt_objects']==2


def test_camera_test_rejects_old_training_and_shared_session():
    row=labelled();row['prior_use']='recognition_or_defect_training'
    with pytest.raises(ValueError,match='new_counting_capture'):evaluate_records([row],[])
    with pytest.raises(ValueError,match='session'):
        evaluate_records([labelled(),labelled('b.jpg','train')],[])


def test_camera_evaluation_requires_complete_review_and_predictions():
    row=labelled();row['reviewed']=False
    with pytest.raises(ValueError,match='review'):evaluate_records([row],[])
    with pytest.raises(ValueError,match='prediction'):evaluate_records([labelled()],[])
    with pytest.raises(ValueError,match='No labelled'):evaluate_records([],[])


def test_scene_strata_use_reviewed_tags_not_box_overlap():
    row=labelled();row['scene_tags']=['touching','separate_fragments']
    row['objects'][0]['kind']='fragment'
    report=evaluate_records([row],[dict(image_path='a.jpg',detections=row['objects'])])
    assert report['by_scene_tag']['touching']['images']==1
    assert report['by_scene_tag']['separate_fragments']['gt_objects']==2
    assert report['by_scene_tag']['small_objects']['images']==0
    row['scene_tags']=['auto_inferred_fragment']
    with pytest.raises(ValueError,match='scene_tags'):
        evaluate_records([row],[dict(image_path='a.jpg',detections=row['objects'])])
