import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[3]
WEIGHTS=ROOT/'model/runs/detector/nano_pill_comparison_20261125/yolo11n/weights/best.pt'
SAMPLES=sorted(p for p in (ROOT/'data/captured/multipill').rglob('*') if p.suffix.lower()=='.jpg')[:1]
spec=importlib.util.spec_from_file_location('export_yolo11n',Path(__file__).with_name('export_yolo11n.py'))


@pytest.mark.skipif(not WEIGHTS.is_file() or not SAMPLES,reason='needs trained weights and a sample image')
def test_export_yolo11n_creates_verified_onnx_and_updates_metadata(tmp_path):
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    (tmp_path/'metadata.json').write_text(json.dumps({'format_version':1,'sha256':{'detector.onnx':'x'}}))
    (tmp_path/'parity-report.json').write_text('{}')
    report=module.export_yolo11n(WEIGHTS,tmp_path,SAMPLES[0])
    assert (tmp_path/'detector_yolo11n.onnx').is_file()
    assert report['shape']==[1,5,8400]
    metadata=json.loads((tmp_path/'metadata.json').read_text())
    assert len(metadata['sha256']['detector_yolo11n.onnx'])==64 and metadata['sha256']['detector.onnx']=='x'
    assert 'yolo11n' in json.loads((tmp_path/'parity-report.json').read_text())
    with pytest.raises(FileExistsError):module.export_yolo11n(WEIGHTS,tmp_path,SAMPLES[0])
