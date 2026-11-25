from src.common.counting_dust import filter_dust


def box(area,score):return {'bbox':[0.,0.,area,1.],'score':score}


def test_dust_filter_preserves_clear_fragment_and_flags_exclusion():
    objects=[box(100,.9),box(100,.9),box(100,.9),box(20,.4),box(6,.33)]
    result=filter_dust(objects)
    assert len(result['detections'])==4
    assert result['excluded'][0]['bbox'][2]==6
    assert result['needs_review'] is True
    assert result['reference_median_area']==100


def test_small_high_confidence_fragment_not_removed():
    objects=[box(100,.9),box(100,.9),box(100,.9),box(6,.85)]
    result=filter_dust(objects)
    assert len(result['detections'])==4 and not result['excluded']


def test_insufficient_context_never_silently_deletes_object():
    result=filter_dust([box(100,.9),box(1,.3)])
    assert len(result['detections'])==2 and result['needs_review']
    assert not result['applied']
    assert filter_dust([])['detections']==[]


def test_normal_low_confidence_object_is_kept_without_size_condition():
    objects=[box(100,.9),box(100,.9),box(100,.9),box(80,.3)]
    assert len(filter_dust(objects)['detections'])==4
