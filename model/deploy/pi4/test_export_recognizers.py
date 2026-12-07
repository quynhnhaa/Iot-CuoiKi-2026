import importlib.util
import json
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[3]
CHECKPOINTS=ROOT/'model/runs/recognition/captured5_small_encoders_20261125'
SAMPLES=sorted((ROOT/'data/captured/processed_rois/normal').rglob('*.jpg'))[:3]
spec=importlib.util.spec_from_file_location('export_recognizers',Path(__file__).with_name('export_recognizers.py'))


@pytest.mark.skipif(not (CHECKPOINTS/'dinov2_small/final.pt').is_file() or not SAMPLES,reason='needs trained checkpoints and sample crops')
def test_export_both_small_recognizers_with_parity_and_metadata(tmp_path):
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    (tmp_path/'metadata.json').write_text(json.dumps({'format_version':1,'sha256':{'recognition.onnx':'x'},'classes':['a']*5}))
    (tmp_path/'parity-report.json').write_text('{}')
    reports=module.export_recognizers(CHECKPOINTS,tmp_path,SAMPLES,['dinov2_small','mobileclip2_s0'])
    for name,filename in [('dinov2_small','recognition_dinov2_small.onnx'),('mobileclip2_s0','recognition_mobileclip2_s0.onnx')]:
        assert (tmp_path/filename).is_file()
        assert reports[name]['same_top1'] and reports[name]['shape']==[1,5]
    metadata=json.loads((tmp_path/'metadata.json').read_text())
    assert metadata['sha256']['recognition.onnx']=='x'
    assert len(metadata['sha256']['recognition_mobileclip2_s0.onnx'])==64
    assert metadata['recognizers']['mobileclip2_s0']['image_size']==256
    assert 'recognizers' in json.loads((tmp_path/'parity-report.json').read_text())
    with pytest.raises(FileExistsError):module.export_recognizers(CHECKPOINTS,tmp_path,SAMPLES,['dinov2_small'])
