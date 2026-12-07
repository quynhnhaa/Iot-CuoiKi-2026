import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[3]
CHECKPOINT=ROOT/'model/runs/defect/effb2_aug_nb25_s2_20261125/final.pt'
SAMPLES=sorted((ROOT/'data/captured/processed_rois/normal').rglob('*.jpg'))[:3]
spec=importlib.util.spec_from_file_location('export_defect_b2',Path(__file__).with_name('export_defect_b2.py'))


@pytest.mark.skipif(not CHECKPOINT.is_file() or not SAMPLES,reason='needs trained checkpoint and sample crops')
def test_export_b2_defect_with_parity_and_metadata(tmp_path):
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    (tmp_path/'metadata.json').write_text(json.dumps({'format_version':1,'sha256':{'defect.onnx':'x'},'defect_threshold':.4}))
    report=module.export_defect_b2(CHECKPOINT,tmp_path,SAMPLES)
    assert (tmp_path/'defect_effnet_b2.onnx').is_file()
    assert report['same_label'] and report['shape']==[1,2]
    metadata=json.loads((tmp_path/'metadata.json').read_text())
    assert metadata['sha256']['defect.onnx']=='x'
    assert len(metadata['sha256']['defect_effnet_b2.onnx'])==64
    assert metadata['defect_models']['effnet_b2']['image_size']==256
    assert 'effnet_b2' in json.loads((tmp_path/'parity-report.json').read_text())['defect_models']
    with pytest.raises(FileExistsError):module.export_defect_b2(CHECKPOINT,tmp_path,SAMPLES)
