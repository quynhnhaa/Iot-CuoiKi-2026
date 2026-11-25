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
    for name in ['detector.onnx','detector_yolo11n.onnx','recognition.onnx','defect.onnx']:(bundle/name).write_bytes(b'example model')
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
