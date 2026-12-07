import csv
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from run_nano_pill_suite import audit_manifests, training_config, inference_config


def write_manifest(path,group,image):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=['group_id','image_id','box_count','validation_errors'])
        w.writeheader();w.writerow(dict(group_id=group,image_id=image,box_count=2,validation_errors=''))


def test_group_leakage_rejected(tmp_path):
    write_manifest(tmp_path/'train.csv','a','a0')
    write_manifest(tmp_path/'validation.csv','a','a1')
    with pytest.raises(ValueError,match='group'):audit_manifests(tmp_path,('train','validation'))
    write_manifest(tmp_path/'validation.csv','b','b0')
    result=audit_manifests(tmp_path,('train','validation'))
    assert result['train']['images']==1 and result['validation']['boxes']==2


def test_same_training_budget_and_no_test_selection():
    a=training_config('yolo11n',30,8,4)
    b=training_config('yolo26n',30,8,4)
    for key in ['epochs','batch','workers','seed','imgsz','optimizer','lr0']:
        assert a[key]==b[key]
    assert a['nms'] is True and b['nms'] is False
    assert 'half' not in a and 'end2end' not in b


def test_inference_uses_current_nms_api_and_fp32():
    assert inference_config('yolo26n')['nms'] is False
    assert inference_config('yolo11n')['nms'] is True
    assert inference_config('yolo26n')['quantize'] is None


def test_resume_handles_completed_or_stripped_last_checkpoint():
    from run_nano_pill_suite import resume_strategy
    assert resume_strategy(29,True,30,30,True)=='validate_completed'
    assert resume_strategy(-1,False,30,30,True)=='validate_completed'
    assert resume_strategy(10,True,11,30,True)=='resume_training'
    # CSV alone cannot imply that the corresponding latest weights were saved.
    assert resume_strategy(28,True,30,30,True)=='resume_training'
    with pytest.raises(ValueError):resume_strategy(-1,False,5,30,True)
    with pytest.raises(ValueError):resume_strategy(29,True,30,30,False)
