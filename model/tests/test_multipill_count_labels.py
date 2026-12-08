import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from evaluate_multipill_counts import folder_count, count_metrics


def test_folder_count_uses_user_labels_and_accepts_empty_scene():
    assert folder_count('10-vien')==10
    assert folder_count('0-vien')==0
    with pytest.raises(ValueError):folder_count('unknown')


def test_count_only_metrics_do_not_claim_object_localization():
    r=count_metrics([{'gt_count':10,'pred_count':10},{'gt_count':9,'pred_count':8},{'gt_count':11,'pred_count':12}])
    assert r['images']==3 and r['exact_count_rate']==pytest.approx(1/3)
    assert r['undercount_images']==1 and r['overcount_images']==1
    assert 'exact_objects_rate' not in r
    assert r['mae']==pytest.approx(2/3)
