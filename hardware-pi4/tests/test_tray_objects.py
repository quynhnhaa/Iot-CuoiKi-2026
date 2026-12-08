"""Kiem thu tray_objects / web_jpeg cua stepper1_servo2_cam.py (danh sach tung vien + anh goc gui web).

Chi lay dung 2 ham ra bang ast: import ca file se khoi dong camera / dong co.
"""
import ast
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'stepper1_servo2_cam.py'


@pytest.fixture(scope='module')
def ns():
    tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in ('tray_objects', 'web_jpeg', '_safe_tray_objects'))
             or (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'WEB_IMAGE_WIDTH')]
    namespace = {'math': math, 'cv2': cv2}
    exec(compile(ast.Module(nodes, []), str(SOURCE), 'exec'), namespace)
    return namespace


def pill(object_id=1, bbox=(108, 216, 324, 270), label='0.pracetam800', confidence=0.99, status='NORMAL', p=0.01):
    return {'object_id': object_id, 'bbox': list(bbox),
            'recognition': {'label': label, 'confidence': confidence},
            'defect': {'status': status, 'p_defect': p}}


def test_box_is_normalised_to_the_original_image(ns):
    out = ns['tray_objects']({'image_size': [1080, 1080], 'objects': [pill()]})
    assert out == [{'id': 1, 'label': '0.pracetam800', 'confidence': 0.99, 'defect': 'NORMAL',
                    'p_defect': 0.01, 'bbox': [0.1, 0.2, 0.3, 0.25]}]


def test_bad_values_never_reach_the_web(ns):
    nan = float('nan')
    objects = [pill(1, label='x' * 200, confidence=nan, p=1.5),
               pill(2, bbox=(1080, 500, 20, 20)),      # sat mep phai: khung rong 0
               pill(3, bbox=(nan, 1, 2, 3))]
    out = ns['tray_objects']({'image_size': [1080, 1080], 'objects': objects})
    assert len(out[0]['label']) == 128 and out[0]['confidence'] is None and out[0]['p_defect'] == 1.0
    assert out[1]['bbox'] is None and out[2]['bbox'] is None


def test_missing_image_size_sends_labels_without_boxes(ns):
    out = ns['tray_objects']({'objects': [pill()]})
    assert out[0]['bbox'] is None and out[0]['label'] == '0.pracetam800'


def test_broken_result_does_not_raise(ns):
    assert ns['_safe_tray_objects']({'objects': [None]}) is None


def test_web_jpeg_is_a_clean_downscaled_copy(ns):
    frame = np.full((1080, 1080, 3), 120, np.uint8)
    decoded = cv2.imdecode(np.frombuffer(ns['web_jpeg'](frame), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (960, 960, 3)
    assert ns['web_jpeg'](None) is None
