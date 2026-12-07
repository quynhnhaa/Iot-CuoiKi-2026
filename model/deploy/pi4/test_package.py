import importlib.util
from pathlib import Path
import json
import tarfile

spec=importlib.util.spec_from_file_location('pi4_package',Path(__file__).with_name('package.py'))
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    runtime=tmp_path/'runtime';bundle=tmp_path/'bundle'
    runtime.mkdir();bundle.mkdir()
    for name in ['infer.py','requirements.txt','README.md']:(runtime/name).write_text(name)
    (runtime/'runtime-config.json').write_text('{}')
    for name in ['detector.onnx','detector_yolo11n.onnx','recognition.onnx','recognition_dinov2_small.onnx','recognition_mobileclip2_s0.onnx','defect.onnx','defect_effnet_b2.onnx']:(bundle/name).write_bytes(b'example model')
    (bundle/'metadata.json').write_text('{}')
    return runtime,bundle,tmp_path/'package.tar.gz'


def test_archive_matches_sources_then_detects_code_config_and_weight_changes(tmp_path):
    runtime,bundle,archive=fixture(tmp_path)
    (runtime/'secret.env').write_text('not included')
    manifest=module.build_package(runtime,bundle,archive)
    assert module.check_sync(runtime,bundle,archive)['up_to_date']
    with tarfile.open(archive) as tar:
        assert tar.getnames()[0]=='pill-ai-pi4/package-manifest.json'
        assert not any('secret' in name for name in tar.getnames())
        assert tar.extractfile('pill-ai-pi4/infer.py').read()==b'infer.py'
    for path in [runtime/'infer.py',runtime/'runtime-config.json',bundle/'recognition.onnx']:
        old=path.read_bytes();path.write_bytes(old+b'changed')
        status=module.check_sync(runtime,bundle,archive)
        assert not status['up_to_date']
        assert any(path.name in change for change in status['changed'])
        path.write_bytes(old)
    assert module.check_sync(runtime,bundle,archive)['up_to_date']


def test_missing_and_legacy_archive_are_stale(tmp_path):
    runtime,bundle,archive=fixture(tmp_path)
    assert not module.check_sync(runtime,bundle,archive)['up_to_date']
    with tarfile.open(archive,'w:gz'):pass
    assert not module.check_sync(runtime,bundle,archive)['up_to_date']


def test_missing_yolo11n_model_is_not_packaged(tmp_path):
    import pytest
    runtime,bundle,archive=fixture(tmp_path)
    (bundle/'detector_yolo11n.onnx').unlink()
    assert not module.check_sync(runtime,bundle,archive)['up_to_date']
    with pytest.raises(OSError):module.build_package(runtime,bundle,archive)


def test_stage_folder_matches_archive_layout_and_manifest(tmp_path):
    runtime,bundle,archive=fixture(tmp_path)
    (runtime/'secret.env').write_text('not included')
    stage=tmp_path/'stage'/'pill-ai-pi4'
    manifest=module.stage_folder(runtime,bundle,stage)
    names=sorted(p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file())
    assert names==sorted(['package-manifest.json','infer.py','runtime-config.json','requirements.txt','README.md',
                          'bundle/detector.onnx','bundle/detector_yolo11n.onnx','bundle/recognition.onnx',
                          'bundle/recognition_dinov2_small.onnx','bundle/recognition_mobileclip2_s0.onnx',
                          'bundle/defect.onnx','bundle/defect_effnet_b2.onnx','bundle/metadata.json'])
    assert json.loads((stage/'package-manifest.json').read_text())['files']==manifest['files']
    assert (stage/'infer.py').read_bytes()==b'infer.py'
    module.stage_folder(runtime,bundle,stage)  # restaging replaces the previous stage


def test_stage_folder_refuses_to_clear_unrelated_directory(tmp_path):
    import pytest
    runtime,bundle,archive=fixture(tmp_path)
    other=tmp_path/'precious';other.mkdir();(other/'notes.txt').write_text('keep')
    with pytest.raises(ValueError):module.stage_folder(runtime,bundle,other)
    assert (other/'notes.txt').read_text()=='keep'


def test_check_sync_folder_detects_source_and_stage_changes(tmp_path):
    runtime,bundle,archive=fixture(tmp_path)
    stage=tmp_path/'stage'
    assert not module.check_sync_folder(stage,runtime,bundle)['up_to_date']
    module.stage_folder(runtime,bundle,stage)
    assert module.check_sync_folder(stage,runtime,bundle)['up_to_date']
    (runtime/'infer.py').write_text('edited')
    status=module.check_sync_folder(stage,runtime,bundle)
    assert not status['up_to_date'] and any('infer.py' in c for c in status['changed'])
    (runtime/'infer.py').write_text('infer.py')
    (stage/'bundle'/'recognition.onnx').write_bytes(b'tampered')
    status=module.check_sync_folder(stage,runtime,bundle)
    assert not status['up_to_date'] and any('recognition.onnx' in c for c in status['changed'])


def test_missing_small_recognizers_are_not_packaged(tmp_path):
    import pytest
    runtime,bundle,archive=fixture(tmp_path)
    (bundle/'recognition_dinov2_small.onnx').unlink()
    assert not module.check_sync(runtime,bundle,archive)['up_to_date']
    with pytest.raises(OSError):module.stage_folder(runtime,bundle,tmp_path/'stage')
