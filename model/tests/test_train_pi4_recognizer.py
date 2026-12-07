"""Kiem thu train_pi4_recognizer.py (train lai nhan dien cho goi Pi 4 NCNN) va smoke test NCNN cua device/self_test.py."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'model/scripts'))
import train_pi4_recognizer as trainer  # noqa: E402


def _load_self_test():
    spec = importlib.util.spec_from_file_location('self_test_ncnn', ROOT / 'device/self_test.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_dataset(tmp_path, labels):
    dataset = tmp_path / 'dataset'
    images = []
    for index, (code, label) in enumerate(labels):
        (dataset / code).mkdir(parents=True, exist_ok=True)
        name = f'{code}/{index:03d}.png'
        (dataset / name).write_bytes(b'png')
        images.append(dict(target_code=code, recognition_label=label, file=name))
    (dataset / 'dataset_manifest.json').write_text(json.dumps(dict(images=images)))
    return dataset


def test_recognizers_match_pi_package_preprocessing():
    for name, spec in trainer.RECOGNIZER_SPECS.items():
        runtime = trainer.infer.RECOGNIZERS[name]
        assert runtime['size'] == spec['image_size'], name
        # Train dung bicubic + chuan hoa ImageNet; runtime phai giong.
        assert runtime['normalize'] is True and runtime['interpolation'].name == 'BICUBIC', name
        assert runtime['file'] == f'recognition_{name}.onnx'


def test_read_dataset_uses_recognition_label_then_code_and_rejects_escape(tmp_path):
    dataset = _write_dataset(tmp_path, [('MC-1', '64'), ('MC-1', '64'), ('MC-2', ''), ('MC-2', None)])
    classes, images = trainer.read_dataset(dataset)
    assert classes == ['64', 'MC-2']
    assert [item['label'] for item in images] == ['64', '64', 'MC-2', 'MC-2']

    manifest = json.loads((dataset / 'dataset_manifest.json').read_text())
    manifest['images'].append(dict(target_code='X', recognition_label='x', file='../../etc/passwd'))
    (dataset / 'dataset_manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(RuntimeError):
        trainer.read_dataset(dataset)

    single = _write_dataset(tmp_path / 'one', [('MC-1', '64'), ('MC-1', '64')])
    with pytest.raises(RuntimeError, match='2 lop'):
        trainer.read_dataset(single)


def test_split_by_image_keeps_every_class_in_both_sets():
    images = ([dict(label='a', detections=1)] * 10 + [dict(label='b', detections=2)] * 3
              + [dict(label='c', detections=1)] * 4 + [dict(label='c', detections=0)] * 5)
    holdout = trainer.split_by_image(images, ['a', 'b', 'c'], .2, seed=1)
    for label in 'abc':
        usable = [i for i, item in enumerate(images) if item['label'] == label and item['detections']]
        held = [i for i in usable if i in holdout]
        assert 1 <= len(held) <= len(usable) - 2, label
    # Anh khong phat hien duoc vien nao khong bao gio vao tap danh gia
    assert not any(images[i]['detections'] == 0 for i in holdout)
    assert trainer.split_by_image(images, ['a', 'b', 'c'], .2, seed=1) == holdout

    too_few = [dict(label='a', detections=1)] * 5 + [dict(label='b', detections=1)] * 2
    with pytest.raises(RuntimeError, match='"b"'):
        trainer.split_by_image(too_few, ['a', 'b'], .2, seed=1)


@pytest.mark.parametrize('name', sorted(trainer.RECOGNIZER_SPECS))
def test_build_model_replaces_head_and_freezes_like_original_recipe(name):
    torch.set_num_threads(2)
    spec = trainer.RECOGNIZER_SPECS[name]
    if spec['family'] == 'small_encoder_geo':
        from train_small_encoders_geo import SmallEncoderGeo
        source = SmallEncoderGeo(name, 11, False).state_dict()
    else:
        from train_lightweight_encoders_geo import LightweightEncoderGeo
        source = LightweightEncoderGeo(name, 11, False, image_size=spec['image_size']).state_dict()
    model = trainer.build_model(name, dict(model=source), 7)
    assert model.classifier.weight.shape == (7, 576)
    state = model.state_dict()
    for key, value in source.items():
        if not key.startswith('classifier.'):
            assert torch.equal(state[key], value), key
    trainable = {n for n, p in model.backbone.named_parameters() if p.requires_grad}
    if name == 'dinov2_small':
        depth = len(model.backbone.blocks)
        assert trainable and all(n.startswith((f'blocks.{depth - 2}.', f'blocks.{depth - 1}.', 'norm.')) for n in trainable)
    else:
        assert trainable == {n for n, _ in model.backbone.named_parameters()}


class _TinyTwoInput(nn.Module):
    """Model 2 input nho (image [1,3,8,8] + geometry [1,6]) giong giao dien recognizer."""

    def __init__(self):
        super().__init__()
        # Conv + pool nhu backbone that de pnnx nhan dung truc batch (dau ra NCNN 1 chieu nhu recognizer).
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.image = nn.Linear(8, 4)
        self.geo = nn.Linear(6, 4)

    def forward(self, image, geometry):
        return self.image(self.pool(self.conv(image)).flatten(1)) + self.geo(geometry)


@pytest.fixture(scope='module')
def tiny_ncnn_bundle(tmp_path_factory):
    pytest.importorskip('pnnx')
    pytest.importorskip('ncnn')
    torch.manual_seed(0)
    model = _TinyTwoInput().eval()
    root = tmp_path_factory.mktemp('tiny_ncnn')
    work = root / 'work'
    work.mkdir()
    # export_ncnn co dinh input [1,3,size,size] + [1,6]; dung truc tiep cho model nho.
    param, weights = trainer.export_ncnn(model, 8, work)
    bundle = root / 'bundle'
    (bundle / 'smoke').mkdir(parents=True)
    (bundle / 'recognition_tiny.ncnn.param').write_bytes(param.read_bytes())
    (bundle / 'recognition_tiny.ncnn.bin').write_bytes(weights.read_bytes())
    image = torch.rand(1, 3, 8, 8)
    geometry = torch.rand(1, 6)
    with torch.no_grad():
        expected = model(image, geometry).numpy()
    np.save(bundle / 'smoke/image.npy', image.numpy())
    np.save(bundle / 'smoke/geometry.npy', geometry.numpy())
    np.save(bundle / 'smoke/expected.npy', expected)
    case = dict(runtime='ncnn', model='recognition_tiny.ncnn.bin', input='smoke/image.npy',
                extra_inputs=['smoke/geometry.npy'], expected_output='smoke/expected.npy', atol=1e-3,
                expected_shape=[1, 4], expected_class_index=int(expected.argmax()))
    return bundle, case, expected


def _write_manifest(bundle, smoke_tests):
    files = {}
    for path in sorted(bundle.rglob('*')):
        if path.is_file() and path.name != 'manifest.json':
            files[path.relative_to(bundle).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (bundle / 'manifest.json').write_text(json.dumps(dict(version='1.0.0', files=files, smoke_tests=smoke_tests)))


def test_self_test_runs_ncnn_smoke_test_like_pi_runtime(tiny_ncnn_bundle):
    self_test = _load_self_test()
    bundle, case, expected = tiny_ncnn_bundle
    _write_manifest(bundle, [case])
    assert self_test.verify_model_dir(bundle) == '1.0.0'

    wrong_class = (int(expected.argmax()) + 1) % expected.shape[1]
    for bad in (dict(case, expected_class_index=wrong_class), dict(case, expected_shape=[1, 5])):
        _write_manifest(bundle, [bad])
        with pytest.raises(self_test.BundleValidationError):
            self_test.verify_model_dir(bundle)

    # Dau ra tham chieu lech (vd trong so bi thay) -> chan
    np.save(bundle / 'smoke/expected.npy', expected + 1)
    _write_manifest(bundle, [case])
    with pytest.raises(self_test.BundleValidationError, match='tham chieu'):
        self_test.verify_model_dir(bundle)
    np.save(bundle / 'smoke/expected.npy', expected)


def test_self_test_rejects_corrupt_ncnn_weights(tiny_ncnn_bundle, tmp_path):
    self_test = _load_self_test()
    bundle, case, _ = tiny_ncnn_bundle
    broken = tmp_path / 'broken'
    broken.mkdir()
    for path in bundle.rglob('*'):
        if path.is_file():
            target = broken / path.relative_to(bundle)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    (broken / 'recognition_tiny.ncnn.param').write_text('not a ncnn param\n')
    _write_manifest(broken, [case])
    with pytest.raises(self_test.BundleValidationError):
        self_test.verify_model_dir(broken)
