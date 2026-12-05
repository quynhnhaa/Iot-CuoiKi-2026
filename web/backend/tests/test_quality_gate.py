"""Kiem thu Publish Quality Gate (Layer 1 Evaluation/Packaging + Layer 2 Backend Gate)."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

from conftest import auth_headers


def _make_release_tar(
    version: str,
    *,
    bundle_kind: str = 'production',
    supported_targets: list[str] | None = None,
    evaluation: dict | None = None,
    extra_files: dict[str, bytes] | None = None,
    include_fixed: bool = True,
    include_smoke_tests: bool = True,
    smoke_tests_override: object = '__DEFAULT__',
) -> tuple[bytes, dict[str, str]]:
    files: dict[str, bytes] = {}
    if bundle_kind == 'demo':
        files['config.json'] = json.dumps({'bundle_kind': 'demo'}).encode('utf-8')
        files['detector.stub'] = b'demo-det'
        files['recognition.stub'] = b'demo-rec'
        files['defect.stub'] = b'demo-def'
    else:
        files['config.json'] = json.dumps(
            {'bundle_kind': 'production', 'identity_gate_validated': False}
        ).encode('utf-8')
        files['recognition.onnx'] = f'rec-weights-{version}'.encode('utf-8')
        if include_fixed:
            files['detector.onnx'] = b'fixed-detector-weights'
            files['defect.onnx'] = b'fixed-defect-weights'
        if include_smoke_tests:
            files['smoke/sample.npy'] = b'fake-npy-input'
    if extra_files:
        files.update(extra_files)

    hashes = {name: hashlib.sha256(content).hexdigest() for name, content in files.items()}
    targets = supported_targets if supported_targets is not None else ['64', '91']

    if evaluation is not None and isinstance(evaluation.get('recognition'), dict):
        if evaluation['recognition'].get('model_sha256') == '__AUTO__':
            evaluation['recognition']['model_sha256'] = hashes.get('recognition.onnx')
    if evaluation is not None and isinstance(evaluation.get('fixed_components'), dict):
        for comp_name, fname in (('detector', 'detector.onnx'), ('defect', 'defect.onnx')):
            comp = evaluation['fixed_components'].get(comp_name)
            if isinstance(comp, dict) and comp.get('sha256') == '__AUTO__':
                comp['sha256'] = hashes.get(fname)
    if evaluation is not None and isinstance(evaluation.get('verifier'), dict):
        if evaluation['verifier'].get('source_recognition_sha256') == '__AUTO__':
            evaluation['verifier']['source_recognition_sha256'] = hashes.get('recognition.onnx')

    manifest: dict = {
        'schema_version': 1,
        'version': version,
        'bundle_kind': bundle_kind,
        'deployment_scope': 'academic_experiment_only',
        'supported_targets': targets,
        'files': hashes,
        'evaluation': evaluation,
    }
    if smoke_tests_override != '__DEFAULT__':
        manifest['smoke_tests'] = smoke_tests_override
    elif bundle_kind == 'production' and include_smoke_tests:
        manifest['smoke_tests'] = [
            {
                'model': 'recognition.onnx',
                'input': 'smoke/sample.npy',
                'expected_shape': [1, len(targets)],
                'expected_class_index': 0,
            }
        ]
    manifest_bytes = json.dumps(manifest).encode('utf-8')

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        mi = tarfile.TarInfo('manifest.json')
        mi.size = len(manifest_bytes)
        archive.addfile(mi, io.BytesIO(manifest_bytes))
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buf.getvalue(), hashes


def _valid_eval(
    *,
    accuracy: float = 0.97,
    macro_f1: float = 0.97,
    per_class_f1: dict[str, float] | None = None,
    dataset_fingerprint: str = 'fp-golden-1',
    includes_previous_classes: bool = True,
    verifier: dict | None = None,
    fixed_components: dict | None = None,
) -> dict:
    per_class = per_class_f1 if per_class_f1 is not None else {'64': 0.98, '91': 0.96}
    return {
        'protocol_version': 'recognition_v1',
        'dataset_id': 'vaipe_golden_val',
        'dataset_fingerprint': dataset_fingerprint,
        'sample_count': 300,
        'evaluated_classes': sorted(per_class.keys()),
        'includes_previous_classes': includes_previous_classes,
        'recognition': {
            'model_file': 'recognition.onnx',
            'model_sha256': '__AUTO__',
            'accuracy': accuracy,
            'macro_f1': macro_f1,
            'per_class_f1': per_class,
        },
        'verifier': verifier
        if verifier is not None
        else {'status': 'not_included', 'identity_gate_validated': False},
        'fixed_components': fixed_components
        if fixed_components is not None
        else {
            'detector': {'file': 'detector.onnx', 'sha256': '__AUTO__', 'compatible': True},
            'defect': {'file': 'defect.onnx', 'sha256': '__AUTO__', 'compatible': True},
        },
    }


def _upload(client, headers, version: str, tar_bytes: bytes):
    return client.post(
        '/api/model-releases',
        headers=headers,
        files={'file': (f'pill-model-v{version}.tar.gz', tar_bytes, 'application/gzip')},
    )


def test_quality_gate_blocks_missing_eval_and_demo_by_default(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-1', 'admin')

    # 1. Production thieu evaluation -> upload 201 (DRAFT), publish 409
    no_eval_tar, _ = _make_release_tar('1.0.0', bundle_kind='production', evaluation=None)
    up = _upload(client, admin_hdrs, '1.0.0', no_eval_tar)
    assert up.status_code == 201
    rel = up.json()
    assert rel['quality_gate']['status'] == 'failed'
    assert rel['quality_gate']['publishable'] is False
    assert client.post(f'/api/model-releases/{rel["id"]}/publish', headers=admin_hdrs).status_code == 409

    # 2. Goi Demo bi chan mac dinh
    demo_tar, _ = _make_release_tar('1.0.1', bundle_kind='demo', evaluation=None)
    up_demo = _upload(client, admin_hdrs, '1.0.1', demo_tar)
    assert up_demo.status_code == 201
    demo_rel = up_demo.json()
    assert demo_rel['quality_gate']['status'] == 'demo'
    assert demo_rel['quality_gate']['publishable'] is False
    assert client.post(f'/api/model-releases/{demo_rel["id"]}/publish', headers=admin_hdrs).status_code == 409

    # 3. Bat co test LAN co lap -> cho phep publish goi Demo
    monkeypatch.setattr(settings, 'quality_gate_allow_demo_publish', True)
    pub_demo = client.post(f'/api/model-releases/{demo_rel["id"]}/publish', headers=admin_hdrs)
    assert pub_demo.status_code == 200
    assert pub_demo.json()['quality_gate']['status'] == 'demo'


def test_quality_gate_thresholds_per_class_and_env_override(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-2', 'admin')

    # Truot Accuracy (< 0.95)
    t_acc, _ = _make_release_tar('1.1.0', evaluation=_valid_eval(accuracy=0.94, macro_f1=0.96))
    r_acc = _upload(client, admin_hdrs, '1.1.0', t_acc).json()
    assert r_acc['quality_gate']['publishable'] is False
    assert client.post(f'/api/model-releases/{r_acc["id"]}/publish', headers=admin_hdrs).status_code == 409

    # Truot Macro F1 (< 0.95)
    t_f1, _ = _make_release_tar('1.1.1', evaluation=_valid_eval(accuracy=0.96, macro_f1=0.949))
    r_f1 = _upload(client, admin_hdrs, '1.1.1', t_f1).json()
    assert r_f1['quality_gate']['publishable'] is False
    assert client.post(f'/api/model-releases/{r_f1["id"]}/publish', headers=admin_hdrs).status_code == 409

    # Truot Per-class F1 (< 0.90) tren 1 lop
    t_cls, _ = _make_release_tar(
        '1.1.2',
        evaluation=_valid_eval(accuracy=0.96, macro_f1=0.955, per_class_f1={'64': 0.99, '91': 0.89}),
    )
    r_cls = _upload(client, admin_hdrs, '1.1.2', t_cls).json()
    assert r_cls['quality_gate']['publishable'] is False
    assert any('91' in reason for reason in r_cls['quality_gate']['reasons'])
    assert client.post(f'/api/model-releases/{r_cls["id"]}/publish', headers=admin_hdrs).status_code == 409

    # Chua bao gom lop thuoc cu -> chan
    t_forget, _ = _make_release_tar(
        '1.1.3',
        evaluation=_valid_eval(includes_previous_classes=False),
    )
    r_forget = _upload(client, admin_hdrs, '1.1.3', t_forget).json()
    assert r_forget['quality_gate']['publishable'] is False

    # Cau hinh nguong qua Settings (.env): ha nguong per_class xuong 0.85 -> 1.1.2 duoc phep publish
    monkeypatch.setattr(settings, 'quality_gate_min_per_class_f1', 0.85)
    assert client.post(f'/api/model-releases/{r_cls["id"]}/publish', headers=admin_hdrs).status_code == 200


def test_quality_gate_fixed_components_and_verifier_coupling(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-3', 'admin')

    # Detector co dinh khong tuong thich -> chan
    t_bad_det, _ = _make_release_tar(
        '2.0.0',
        evaluation=_valid_eval(
            fixed_components={
                'detector': {'file': 'detector.onnx', 'sha256': '__AUTO__', 'compatible': False, 'note': 'corrupt'},
                'defect': {'file': 'defect.onnx', 'sha256': '__AUTO__', 'compatible': True},
            }
        ),
    )
    r_det = _upload(client, admin_hdrs, '2.0.0', t_bad_det).json()
    assert r_det['quality_gate']['publishable'] is False
    assert client.post(f'/api/model-releases/{r_det["id"]}/publish', headers=admin_hdrs).status_code == 409

    # Co file verifier nhung SHA-256 khong khop Recognition moi -> chan
    t_bad_ver, _ = _make_release_tar(
        '2.0.1',
        extra_files={'verifier.onnx': b'old-verifier'},
        evaluation=_valid_eval(
            verifier={
                'status': 'validated',
                'source_recognition_sha256': '0' * 64,
                'num_classes': 2,
                'known_correct_accept_rate': 0.92,
                'known_wrong_accept_rate': 0.0,
                'unknown_false_accept_rate': 0.005,
            }
        ),
    )
    r_ver = _upload(client, admin_hdrs, '2.0.1', t_bad_ver).json()
    assert r_ver['quality_gate']['publishable'] is False

    # Khong co verifier nhung bat identity_gate_validated=True -> chan
    t_fake_gate, _ = _make_release_tar(
        '2.0.2',
        evaluation=_valid_eval(verifier={'status': 'not_included', 'identity_gate_validated': True}),
    )
    r_fake = _upload(client, admin_hdrs, '2.0.2', t_fake_gate).json()
    assert r_fake['quality_gate']['publishable'] is False

    # Verifier khop SHA-256, du so lop va dat chi so -> cho phep publish
    t_ok_ver, _ = _make_release_tar(
        '2.0.3',
        extra_files={'verifier.onnx': b'new-verifier'},
        evaluation=_valid_eval(
            verifier={
                'status': 'validated',
                'source_recognition_sha256': '__AUTO__',
                'num_classes': 2,
                'known_correct_accept_rate': 0.94,
                'known_wrong_accept_rate': 0.0,
                'unknown_false_accept_rate': 0.005,
            }
        ),
    )
    r_ok_ver = _upload(client, admin_hdrs, '2.0.3', t_ok_ver).json()
    assert r_ok_ver['quality_gate']['publishable'] is True
    assert client.post(f'/api/model-releases/{r_ok_ver["id"]}/publish', headers=admin_hdrs).status_code == 200


def test_quality_gate_delta_tolerance_different_dataset_and_safe_rollback(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-4', 'admin')

    # Publish v1.0.0 (Macro F1 = 0.975)
    t1, _ = _make_release_tar(
        '3.0.0',
        evaluation=_valid_eval(accuracy=0.975, macro_f1=0.975, dataset_fingerprint='fp-same'),
    )
    r1 = _upload(client, admin_hdrs, '3.0.0', t1).json()
    assert client.post(f'/api/model-releases/{r1["id"]}/publish', headers=admin_hdrs).status_code == 200

    # Cung tap test, tut 0.6 diem % (0.969 vs 0.975) -> vuot 0.5 diem % -> CHAN 409
    t_drop, _ = _make_release_tar(
        '3.1.0',
        evaluation=_valid_eval(accuracy=0.970, macro_f1=0.969, dataset_fingerprint='fp-same'),
    )
    r_drop = _upload(client, admin_hdrs, '3.1.0', t_drop).json()
    assert r_drop['quality_gate']['comparison_comparable'] is True
    assert r_drop['quality_gate']['delta']['macro_f1'] == -0.006
    assert r_drop['quality_gate']['publishable'] is False
    assert client.post(f'/api/model-releases/{r_drop["id"]}/publish', headers=admin_hdrs).status_code == 409

    # Cung tap test, tut 0.4 diem % (0.971 vs 0.975) -> trong bien do <= 0.5 diem % -> CHO PHEP
    t_ok_drop, _ = _make_release_tar(
        '3.2.0',
        evaluation=_valid_eval(accuracy=0.972, macro_f1=0.971, dataset_fingerprint='fp-same'),
    )
    r_ok_drop = _upload(client, admin_hdrs, '3.2.0', t_ok_drop).json()
    assert r_ok_drop['quality_gate']['publishable'] is True
    assert client.post(f'/api/model-releases/{r_ok_drop["id"]}/publish', headers=admin_hdrs).status_code == 200

    # Publish v3.3.0 cao hon (0.985) tren cung tap test -> v3.2.0 thanh ARCHIVED
    t_high, _ = _make_release_tar(
        '3.3.0',
        evaluation=_valid_eval(accuracy=0.985, macro_f1=0.985, dataset_fingerprint='fp-same'),
    )
    r_high = _upload(client, admin_hdrs, '3.3.0', t_high).json()
    assert client.post(f'/api/model-releases/{r_high["id"]}/publish', headers=admin_hdrs).status_code == 200

    # Rollback an toan ve ban ARCHIVED v3.2.0 (0.971 < 0.985) van DUOC PHEP (200)
    rollback = client.post(f'/api/model-releases/{r_ok_drop["id"]}/publish', headers=admin_hdrs)
    assert rollback.status_code == 200
    assert rollback.json()['status'] == 'published'

    # Khac tap test (them thuoc moi NEW_1): khong tinh delta, co canh bao, van cho publish neu dat nguong
    t_diff_ds, _ = _make_release_tar(
        '3.4.0',
        supported_targets=['64', '91', 'NEW_1'],
        evaluation=_valid_eval(
            accuracy=0.960,
            macro_f1=0.958,
            per_class_f1={'64': 0.97, '91': 0.96, 'NEW_1': 0.944},
            dataset_fingerprint='fp-new-with-NEW_1',
        ),
    )
    r_diff = _upload(client, admin_hdrs, '3.4.0', t_diff_ds).json()
    assert r_diff['quality_gate']['comparison_comparable'] is False
    assert r_diff['quality_gate']['delta'] is None
    assert any('Khác tập kiểm thử' in w for w in r_diff['quality_gate']['warnings'])
    assert r_diff['quality_gate']['publishable'] is True
    assert client.post(f'/api/model-releases/{r_diff["id"]}/publish', headers=admin_hdrs).status_code == 200


def test_layer1_evaluate_and_package_recognition_bundle(tmp_path):
    repo_root = Path(__file__).resolve().parents[3]
    eval_path = repo_root / 'model' / 'scripts' / 'evaluate_recognition_bundle.py'
    pkg_path = repo_root / 'model' / 'scripts' / 'package_model_bundle.py'

    eval_spec = importlib.util.spec_from_file_location('eval_rec_mod', eval_path)
    pkg_spec = importlib.util.spec_from_file_location('pkg_bundle_mod', pkg_path)
    assert eval_spec and eval_spec.loader and pkg_spec and pkg_spec.loader
    eval_mod = importlib.util.module_from_spec(eval_spec)
    pkg_mod = importlib.util.module_from_spec(pkg_spec)
    eval_spec.loader.exec_module(eval_mod)
    pkg_spec.loader.exec_module(pkg_mod)

    export_dir = tmp_path / 'export'
    export_dir.mkdir()
    (export_dir / 'recognition.pt').write_bytes(b'rec-model')
    (export_dir / 'detector.pt').write_bytes(b'det-model')
    (export_dir / 'defect.pt').write_bytes(b'def-model')
    (export_dir / 'config.json').write_text(
        json.dumps(
            {
                'version': '4.0.0',
                'targets': ['64', '91'],
                'identity_gate_validated': False,
                'detector': {'file': 'detector.pt'},
                'recognition': {'file': 'recognition.pt'},
                'defect': {'file': 'defect.pt'},
            }
        ),
        encoding='utf-8',
    )

    preds_file = tmp_path / 'preds.json'
    preds_file.write_text(
        json.dumps(
            [
                {'true_label': '64', 'pred_label': '64', 'sample_id': 's1'},
                {'true_label': '64', 'pred_label': '64', 'sample_id': 's2'},
                {'true_label': '91', 'pred_label': '91', 'sample_id': 's3'},
                {'true_label': '91', 'pred_label': '91', 'sample_id': 's4'},
            ]
        ),
        encoding='utf-8',
    )

    report = eval_mod.build_evaluation_report(
        export_dir=export_dir,
        dataset_id='golden_test',
        predictions_path=preds_file,
        supported_targets=['64', '91'],
    )
    assert report['recognition']['accuracy'] == 1.0
    assert report['recognition']['macro_f1'] == 1.0
    assert report['fixed_components']['detector']['compatible'] is True
    assert report['fixed_components']['defect']['compatible'] is True
    assert report['verifier']['status'] == 'not_included'

    out_tar = tmp_path / 'bundle.tar.gz'
    files = pkg_mod.collect_input_files(export_dir)
    info = pkg_mod.package_bundle(
        version='4.0.0',
        files=files,
        output_path=out_tar,
        targets=['64', '91'],
        bundle_kind='production',
        evaluation=report,
    )
    assert info['manifest']['bundle_kind'] == 'production'
    assert info['manifest']['evaluation']['recognition']['macro_f1'] == 1.0
    assert info['manifest']['deployment_scope'] == 'academic_experiment_only'


def test_rollback_always_allowed_for_legacy_demo_or_stricter_thresholds_but_verifies_sha256(
    client, tmp_path, monkeypatch
):
    from app.config import get_settings
    from app.models import ModelRelease, ReleaseStatus

    settings = get_settings()
    releases_dir = tmp_path / 'releases'
    monkeypatch.setattr(settings, 'model_releases_dir', releases_dir)
    admin_hdrs = auth_headers(client, 'qg-admin-rb', 'admin')

    # 1. Gia lap ban legacy v5.0.0 (khong co evaluation) da tung PUBLISHED tu truoc khi co gate
    legacy_tar, _ = _make_release_tar('5.0.0', bundle_kind='production', evaluation=None)
    r_legacy = _upload(client, admin_hdrs, '5.0.0', legacy_tar).json()
    assert r_legacy['quality_gate']['publishable'] is False
    with client.session_factory() as session:
        row = session.get(ModelRelease, r_legacy['id'])
        assert row is not None
        row.status = ReleaseStatus.PUBLISHED
        session.commit()

    # 2. Xuat ban v5.1.0 dat gate -> v5.0.0 chuyen thanh ARCHIVED
    v2_tar, _ = _make_release_tar('5.1.0', evaluation=_valid_eval(accuracy=0.98, macro_f1=0.98))
    r_v2 = _upload(client, admin_hdrs, '5.1.0', v2_tar).json()
    assert client.post(f'/api/model-releases/{r_v2["id"]}/publish', headers=admin_hdrs).status_code == 200

    # Kiem tra danh sach: ban ARCHIVED v5.0.0 khong co evaluation van co publishable=True de rollback
    listed = {r['version']: r for r in client.get('/api/model-releases', headers=admin_hdrs).json()}
    assert listed['5.0.0']['status'] == 'archived'
    assert listed['5.0.0']['quality_gate']['is_rollback'] is True
    assert listed['5.0.0']['quality_gate']['publishable'] is True

    # Rollback ve v5.0.0 thanh cong 200
    rb_legacy = client.post(f'/api/model-releases/{r_legacy["id"]}/publish', headers=admin_hdrs)
    assert rb_legacy.status_code == 200
    assert rb_legacy.json()['status'] == 'published'

    # 3. Nang nguong .env cao hon v5.1.0 (0.99 > 0.98) -> van cho rollback ve ARCHIVED v5.1.0
    monkeypatch.setattr(settings, 'quality_gate_min_recognition_accuracy', 0.99)
    monkeypatch.setattr(settings, 'quality_gate_min_recognition_macro_f1', 0.99)
    rb_v2 = client.post(f'/api/model-releases/{r_v2["id"]}/publish', headers=admin_hdrs)
    assert rb_v2.status_code == 200

    # 4. Rollback ban Demo da tung xuat ban van thanh cong ke ca khi ALLOW_DEMO=False
    monkeypatch.setattr(settings, 'quality_gate_allow_demo_publish', True)
    demo_tar, _ = _make_release_tar('5.2.0', bundle_kind='demo', evaluation=None)
    r_demo = _upload(client, admin_hdrs, '5.2.0', demo_tar).json()
    assert client.post(f'/api/model-releases/{r_demo["id"]}/publish', headers=admin_hdrs).status_code == 200
    monkeypatch.setattr(settings, 'quality_gate_allow_demo_publish', False)
    # Quay lai v5.1.0 de v5.2.0 thanh ARCHIVED, sau do rollback ve v5.2.0
    assert client.post(f'/api/model-releases/{r_v2["id"]}/publish', headers=admin_hdrs).status_code == 200
    rb_demo = client.post(f'/api/model-releases/{r_demo["id"]}/publish', headers=admin_hdrs)
    assert rb_demo.status_code == 200

    # 5. Neu tep .tar.gz tren dia bi hong (sai SHA-256) -> chan rollback 409
    with client.session_factory() as session:
        v2_row = session.get(ModelRelease, r_v2['id'])
        assert v2_row is not None
        (releases_dir / v2_row.stored_name).write_bytes(b'corrupted-on-disk')
    corrupt_rb = client.post(f'/api/model-releases/{r_v2["id"]}/publish', headers=admin_hdrs)
    assert corrupt_rb.status_code == 409


def test_smoke_tests_validation_self_test_strict_onnx_and_metrics_fingerprint(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-smoke', 'admin')

    # 1. Goi production thieu smoke_tests -> upload 201, publish 409 (khong con ma chet)
    no_smoke_tar, _ = _make_release_tar('6.0.0', evaluation=_valid_eval(), include_smoke_tests=False)
    r_no_smoke = _upload(client, admin_hdrs, '6.0.0', no_smoke_tar)
    assert r_no_smoke.status_code == 201
    assert r_no_smoke.json()['quality_gate']['publishable'] is False
    assert any('smoke_tests' in reason for reason in r_no_smoke.json()['quality_gate']['reasons'])
    assert client.post(f'/api/model-releases/{r_no_smoke.json()["id"]}/publish', headers=admin_hdrs).status_code == 409

    # 2. smoke_tests sai dinh dang (tro vao .pt hoac thieu file) -> chan ngay 422 luc upload
    bad_pt_smoke, _ = _make_release_tar(
        '6.0.1',
        evaluation=_valid_eval(),
        extra_files={'recognition.pt': b'pt-bytes'},
        smoke_tests_override=[{'model': 'recognition.pt', 'input': 'smoke/sample.npy'}],
    )
    assert _upload(client, admin_hdrs, '6.0.1', bad_pt_smoke).status_code == 422

    bad_missing_input, _ = _make_release_tar(
        '6.0.2',
        evaluation=_valid_eval(),
        smoke_tests_override=[{'model': 'recognition.onnx', 'input': 'smoke/does-not-exist.npy'}],
    )
    assert _upload(client, admin_hdrs, '6.0.2', bad_missing_input).status_code == 422

    # 3. device/self_test.py khong duoc bo qua lang le model .pt trong smoke_tests
    repo_root = Path(__file__).resolve().parents[3]
    self_test_spec = importlib.util.spec_from_file_location('self_test_mod', repo_root / 'device' / 'self_test.py')
    assert self_test_spec and self_test_spec.loader
    self_test_mod = importlib.util.module_from_spec(self_test_spec)
    self_test_spec.loader.exec_module(self_test_mod)

    pt_dir = tmp_path / 'pt_model'
    pt_dir.mkdir()
    (pt_dir / 'rec.pt').write_bytes(b'pt')
    (pt_dir / 'in.npy').write_bytes(b'npy')
    try:
        self_test_mod._run_onnx_smoke_test(pt_dir, {'model': 'rec.pt', 'input': 'in.npy'})
        raise AssertionError('Expected RuntimeError for non-ONNX smoke test')
    except RuntimeError as error:
        assert '.onnx' in str(error)

    # 4. evaluate_recognition_bundle.py khong bam chinh tep --metrics-json; yeu cau --eval-dataset-manifest
    eval_spec = importlib.util.spec_from_file_location(
        'eval_rec_fp_mod', repo_root / 'model' / 'scripts' / 'evaluate_recognition_bundle.py'
    )
    assert eval_spec and eval_spec.loader
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)

    exp_dir = tmp_path / 'exp_fp'
    exp_dir.mkdir()
    (exp_dir / 'recognition.onnx').write_bytes(b'rec')
    metrics_a = tmp_path / 'metrics_a.json'
    metrics_b = tmp_path / 'metrics_b.json'
    metrics_a.write_text(
        json.dumps({'accuracy': 0.96, 'macro_f1': 0.96, 'per_class_f1': {'64': 0.96}, 'sample_count': 50}),
        encoding='utf-8',
    )
    metrics_b.write_text(
        json.dumps({'accuracy': 0.97, 'macro_f1': 0.97, 'per_class_f1': {'64': 0.97}, 'sample_count': 50}),
        encoding='utf-8',
    )
    # Thieu --eval-dataset-manifest va thieu dataset_fingerprint -> ValueError
    try:
        eval_mod.build_evaluation_report(export_dir=exp_dir, dataset_id='val', metrics_json_path=metrics_a)
        raise AssertionError('Expected ValueError when metrics-json lacks fixed dataset fingerprint')
    except ValueError:
        pass

    # Cung --eval-dataset-manifest -> 2 file metrics khac nhau van cho CUNG 1 dataset_fingerprint
    fixed_manifest = tmp_path / 'golden_val.csv'
    fixed_manifest.write_text('image_id,class_id\nimg1,64\nimg2,64\n', encoding='utf-8')
    rep_a = eval_mod.build_evaluation_report(
        export_dir=exp_dir,
        dataset_id='val',
        metrics_json_path=metrics_a,
        eval_dataset_manifest_path=fixed_manifest,
    )
    rep_b = eval_mod.build_evaluation_report(
        export_dir=exp_dir,
        dataset_id='val',
        metrics_json_path=metrics_b,
        eval_dataset_manifest_path=fixed_manifest,
    )
    assert rep_a['dataset_fingerprint'] == rep_b['dataset_fingerprint']

    # 5. Tep --predictions thieu cot dinh danh mau (khong co --eval-dataset-manifest) -> phai bi tu choi
    no_id_preds = tmp_path / 'no_id_preds.csv'
    no_id_preds.write_text('true_label,pred_label\n64,64\n91,91\n', encoding='utf-8')
    try:
        eval_mod.build_evaluation_report(
            export_dir=exp_dir,
            dataset_id='val',
            predictions_path=no_id_preds,
        )
        raise AssertionError('Expected ValueError when predictions lacks sample key and no fixed manifest')
    except ValueError as error:
        assert 'dinh danh mau' in str(error)

    # Nhung khi truyen --eval-dataset-manifest -> tinh fingerprint tu manifest co dinh thanh cong
    rep_with_manifest = eval_mod.build_evaluation_report(
        export_dir=exp_dir,
        dataset_id='val',
        predictions_path=no_id_preds,
        eval_dataset_manifest_path=fixed_manifest,
    )
    assert rep_with_manifest['dataset_fingerprint'] == rep_a['dataset_fingerprint']


def test_smoke_test_generator_and_train_worker_fail_fast_without_smoke_tests(tmp_path):
    import sys
    import zipfile

    repo_root = Path(__file__).resolve().parents[3]
    gen_spec = importlib.util.spec_from_file_location(
        'gen_smoke_mod', repo_root / 'model' / 'scripts' / 'generate_onnx_smoke_tests.py'
    )
    worker_spec = importlib.util.spec_from_file_location(
        'train_worker_mod', repo_root / 'model' / 'scripts' / 'train_worker.py'
    )
    assert gen_spec and gen_spec.loader and worker_spec and worker_spec.loader
    gen_mod = importlib.util.module_from_spec(gen_spec)
    worker_mod = importlib.util.module_from_spec(worker_spec)
    gen_spec.loader.exec_module(gen_mod)
    worker_spec.loader.exec_module(worker_mod)

    # 1. Kiem tra generate_onnx_smoke_tests.py (khong can onnxruntime bang custom runner)
    try:
        import numpy as np  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError:
        np = None
        Image = None

    if np is not None and Image is not None:
        exp_dir = tmp_path / 'export_smoke'
        exp_dir.mkdir()
        (exp_dir / 'recognition.onnx').write_bytes(b'fake-onnx')
        (exp_dir / 'config.json').write_text(
            json.dumps(
                {
                    'recognition': {
                        'file': 'recognition.onnx',
                        'class_names': ['64', '91'],
                        'input_size': [320, 320],
                    }
                }
            ),
            encoding='utf-8',
        )
        img_path = tmp_path / 'pill.png'
        Image.new('RGB', (64, 64), color=(120, 180, 200)).save(img_path)

        cases = gen_mod.generate_smoke_tests(
            export_dir=exp_dir,
            sample_images=[img_path],
            sample_labels=['91'],
            num_samples=1,
            runner=lambda _m, _x: np.array([[0.1, 0.9]], dtype=np.float32),
        )
        assert len(cases) == 1
        assert cases[0]['model'] == 'recognition.onnx'
        assert cases[0]['input'] == 'smoke/recognition_sample_0.npy'
        assert cases[0]['expected_shape'] == [1, 2]
        assert cases[0]['expected_class_index'] == 1
        assert (exp_dir / 'smoke' / 'recognition_sample_0.npy').is_file()
        assert (exp_dir / 'smoke_tests.json').is_file()

        # Neu model du doan sai nhan that -> phai fail ngay luc sinh
        try:
            gen_mod.generate_smoke_tests(
                export_dir=exp_dir,
                sample_images=[img_path],
                sample_labels=['64'],
                num_samples=1,
                runner=lambda _m, _x: np.array([[0.1, 0.9]], dtype=np.float32),
            )
            raise AssertionError('Expected RuntimeError when model prediction mismatches ground truth')
        except RuntimeError as error:
            assert 'du doan sai' in str(error)

    # 2. train_worker.py phai fail ro rang (khong im lang nop ban nhap) khi thieu smoke_tests.json
    class _StubClient:
        def __init__(self) -> None:
            self.failed_log: str | None = None
            self.completed = False

        def claim_next(self):
            return {
                'id': 7,
                'target_version': '7.0.0',
                'note': 'test',
                'dataset_url': '/api/training-jobs/7/dataset.zip',
                'complete_url': '/api/training-jobs/7/complete',
                'fail_url': '/api/training-jobs/7/fail',
                'targets': [{'code': '64'}],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, *_args, **_kwargs):
            self.completed = True
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    stub = _StubClient()
    # Lenh train gia tao evaluation.json nhung KHONG tao smoke_tests.json
    fake_train_script = tmp_path / 'fake_train.py'
    fake_train_script.write_text(
        'import json, os, pathlib\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"w")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {}}), encoding="utf-8")\n',
        encoding='utf-8',
    )
    worker_mod.process_one_job(
        client=stub,
        work_root=tmp_path / 'worker_jobs',
        demo=False,
        train_cmd=f'"{sys.executable}" "{fake_train_script}"',
    )
    assert stub.completed is False
    assert stub.failed_log is not None
    assert 'smoke_tests.json' in stub.failed_log


def test_strict_config_contract_no_silent_skips_or_fallbacks(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-strict', 'admin')

    repo_root = Path(__file__).resolve().parents[3]
    eval_spec = importlib.util.spec_from_file_location(
        'eval_strict_mod', repo_root / 'model' / 'scripts' / 'evaluate_recognition_bundle.py'
    )
    gen_spec = importlib.util.spec_from_file_location(
        'gen_strict_mod', repo_root / 'model' / 'scripts' / 'generate_onnx_smoke_tests.py'
    )
    bridge_spec = importlib.util.spec_from_file_location(
        'bridge_strict_mod', repo_root / 'model' / 'scripts' / 'run_train_and_export.py'
    )
    assert eval_spec and eval_spec.loader and gen_spec and gen_spec.loader and bridge_spec and bridge_spec.loader
    eval_mod = importlib.util.module_from_spec(eval_spec)
    gen_mod = importlib.util.module_from_spec(gen_spec)
    bridge_mod = importlib.util.module_from_spec(bridge_spec)
    eval_spec.loader.exec_module(eval_mod)
    gen_spec.loader.exec_module(gen_mod)
    bridge_spec.loader.exec_module(bridge_mod)

    # 1. Dat ten trong so khac quy uoc (best.onnx, yolo_last.onnx) va khong khai bao config.json:
    #    - evaluate_recognition_bundle.py PHAI raise (khong am tham de model_file=None)
    #    - inspect_fixed_components() PHAI ghi compatible=False (khong tra {})
    unnamed_dir = tmp_path / 'unnamed_export'
    unnamed_dir.mkdir()
    (unnamed_dir / 'best.onnx').write_bytes(b'rec')
    (unnamed_dir / 'yolo_last.onnx').write_bytes(b'det')
    preds_csv = tmp_path / 'preds.csv'
    preds_csv.write_text('true_label,pred_label,sample_id\n64,64,s1\n91,91,s2\n', encoding='utf-8')
    try:
        eval_mod.build_evaluation_report(
            export_dir=unnamed_dir,
            dataset_id='val',
            predictions_path=preds_csv,
            supported_targets=['64', '91'],
        )
        raise AssertionError('Expected FileNotFoundError when recognition file is undeclared')
    except FileNotFoundError as error:
        assert 'recognition.file' in str(error)

    fixed_missing = eval_mod.inspect_fixed_components(unnamed_dir, {})
    assert fixed_missing['detector']['compatible'] is False
    assert fixed_missing['defect']['compatible'] is False

    # 2. Backend Quality Gate chan khi fixed_components rong ({}) hoac recognition.model_file la None
    empty_fixed_tar, _ = _make_release_tar(
        '8.0.0',
        evaluation=_valid_eval(fixed_components={}),
    )
    r_empty_fixed = _upload(client, admin_hdrs, '8.0.0', empty_fixed_tar).json()
    assert r_empty_fixed['quality_gate']['publishable'] is False
    assert r_empty_fixed['quality_gate']['metrics']['fixed_components_compatible'] is False
    assert any('detector' in reason for reason in r_empty_fixed['quality_gate']['reasons'])
    assert any('defect' in reason for reason in r_empty_fixed['quality_gate']['reasons'])
    assert client.post(f'/api/model-releases/{r_empty_fixed["id"]}/publish', headers=admin_hdrs).status_code == 409

    eval_no_rec_file = _valid_eval()
    eval_no_rec_file['recognition']['model_file'] = None
    no_rec_tar, _ = _make_release_tar('8.0.1', evaluation=eval_no_rec_file)
    r_no_rec = _upload(client, admin_hdrs, '8.0.1', no_rec_tar).json()
    assert r_no_rec['quality_gate']['publishable'] is False
    assert any('model_file' in reason for reason in r_no_rec['quality_gate']['reasons'])
    assert client.post(f'/api/model-releases/{r_no_rec["id"]}/publish', headers=admin_hdrs).status_code == 409

    # 3. run_train_and_export.export_artifacts ghi giao uoc config.json day du -> eval doc dung ca ten tuy chinh
    weights_src = tmp_path / 'weights_custom'
    weights_src.mkdir()
    (weights_src / 'best.pt').write_bytes(b'rec-custom')
    (weights_src / 'yolo_last.pt').write_bytes(b'det-custom')
    (weights_src / 'def_v2.pt').write_bytes(b'def-custom')
    exported_dir = tmp_path / 'exported_custom'
    cfg = bridge_mod.export_artifacts(
        export_dir=exported_dir,
        version='8.1.0',
        targets=['64', '91'],
        image_count=10,
        weights_dir=weights_src,
        recognition_file='best.pt',
        detector_file='yolo_last.pt',
        defect_file='def_v2.pt',
        class_order=['91', '64'],
        input_size=(320, 320),
    )
    assert cfg['recognition']['file'] == 'best.pt'
    assert cfg['recognition']['class_names'] == ['91', '64']
    assert cfg['recognition']['input_size'] == [320, 320]
    assert cfg['recognition']['preprocess']['resize_size'] == [360, 360]
    assert cfg['detector']['file'] == 'yolo_last.pt'
    assert cfg['defect']['file'] == 'def_v2.pt'

    rep_custom = eval_mod.build_evaluation_report(
        export_dir=exported_dir,
        dataset_id='val',
        predictions_path=preds_csv,
    )
    assert rep_custom['recognition']['model_file'] == 'best.pt'
    assert rep_custom['fixed_components']['detector']['compatible'] is True
    assert rep_custom['fixed_components']['defect']['compatible'] is True

    # 4. generate_onnx_smoke_tests.py:
    #    (a) Bo nhanh du phong '*.onnx' theo bang chu cai (khong chon nham defect.onnx)
    ambig_dir = tmp_path / 'ambig_onnx'
    ambig_dir.mkdir()
    (ambig_dir / 'defect.onnx').write_bytes(b'def')
    (ambig_dir / 'detector.onnx').write_bytes(b'det')
    (ambig_dir / 'model.onnx').write_bytes(b'rec')
    try:
        gen_mod._find_recognition_onnx(ambig_dir, None, {})
        raise AssertionError('Expected FileNotFoundError instead of alphabetical *.onnx fallback')
    except FileNotFoundError as error:
        assert 'recognition.file' in str(error)

    assert (
        gen_mod._find_recognition_onnx(ambig_dir, None, {'recognition': {'file': 'model.onnx'}}) == 'model.onnx'
    )

    #    (b) Shape ONNX dong -> KHONG mac dinh 320x320; phai bao loi neu chua khai input_size
    try:
        gen_mod._resolve_input_hw(onnx_input_shape=[1, 3, 'height', 'width'], config={}, explicit_input_size=None)
        raise AssertionError('Expected ValueError for dynamic ONNX input shape without input_size')
    except ValueError as error:
        assert 'input_size' in str(error)

    assert (
        gen_mod._resolve_input_hw(
            onnx_input_shape=[1, 3, None, None],
            config={'recognition': {'input_size': [320, 320]}},
            explicit_input_size=None,
        )
        == (320, 320)
    )
    try:
        gen_mod._resolve_input_hw(
            onnx_input_shape=[1, 3, 320, 320],
            config={},
            explicit_input_size='224',
        )
        raise AssertionError('Expected ValueError when explicit input_size mismatches static ONNX shape')
    except ValueError:
        pass

    #    (c) Doi chieu nhan that (ground truth) theo class_names; that bai ngay neu model du doan lech
    assert (
        gen_mod._verify_smoke_prediction(
            model_rel='model.onnx',
            image_path=Path('pill_91.jpg'),
            true_label='91',
            class_names=['64', '91'],
            output_shape=[1, 2],
            predicted_class_index=1,
        )
        == 1
    )
    try:
        gen_mod._verify_smoke_prediction(
            model_rel='model.onnx',
            image_path=Path('pill_91.jpg'),
            true_label='91',
            class_names=['64', '91'],
            output_shape=[1, 2],
            predicted_class_index=0,
        )
        raise AssertionError('Expected RuntimeError when model predicts wrong class on smoke sample')
    except RuntimeError as error:
        assert 'du doan sai' in str(error)

    try:
        gen_mod._resolve_class_names(config={'targets': ['64', '91']}, explicit_class_names=None)
        raise AssertionError('Expected ValueError when recognition.class_names is missing')
    except ValueError as error:
        assert 'recognition.class_names' in str(error)

    #    (d) Thong bao loi manifest giai 0 anh tach bach voi truong hop chua truyen tham so
    bad_manifest = tmp_path / 'broken_manifest.csv'
    bad_manifest.write_text(
        'image_path,class_id\nmissing/img1.jpg,64\nmissing/img2.jpg,91\n',
        encoding='utf-8',
    )
    (ambig_dir / 'config.json').write_text(
        json.dumps(
            {
                'recognition': {
                    'file': 'model.onnx',
                    'class_names': ['64', '91'],
                    'input_size': [320, 320],
                }
            }
        ),
        encoding='utf-8',
    )
    try:
        gen_mod.generate_smoke_tests(export_dir=ambig_dir, dataset_manifest=bad_manifest, num_samples=2)
        raise AssertionError('Expected ValueError when manifest resolves 0 images')
    except ValueError as error:
        msg = str(error)
        assert 'da doc 2 dong' in msg
        assert 'khong thay tep anh: 2' in msg
        assert 'image_path' in msg
        assert 'Chua truyen nguon anh mau' not in msg

    try:
        gen_mod.generate_smoke_tests(export_dir=ambig_dir, num_samples=2)
        raise AssertionError('Expected ValueError when neither manifest nor sample_images is provided')
    except ValueError as error:
        assert '--dataset-manifest' in str(error) and '--sample-images' in str(error)

    #    (e) Manifest hop le giu lai ca (path, label) thay vi bo nhan that
    img_a = tmp_path / 'sample_64.jpg'
    img_b = tmp_path / 'sample_91.jpg'
    img_a.write_bytes(b'jpg-a')
    img_b.write_bytes(b'jpg-b')
    good_manifest = tmp_path / 'good_manifest.csv'
    good_manifest.write_text(
        f'crop_path,class_id\n{img_a.name},64\n{img_b.name},91\n',
        encoding='utf-8',
    )
    entries, stats = gen_mod._resolve_manifest_image_entries(good_manifest, limit=2)
    assert stats['total_rows'] == 2
    assert [(p.name, lbl) for p, lbl in entries] == [('sample_64.jpg', '64'), ('sample_91.jpg', '91')]

    #    (f) Self-review hardening:
    #        - export_artifacts khong chep evaluation.json/smoke_tests.json/manifest.json cu tu weights_dir
    #        - export_artifacts khong tu dong lay thu tu targets trong DB lam recognition.class_names
    #        - export_artifacts tu choi thu muc chi co config.json ma khong co trong so (.onnx/.pt/.pth)
    #        - _extract_preprocess_kwargs bao loi ngay khi resize_size < input_size
    stale_weights = tmp_path / 'stale_weights'
    stale_weights.mkdir()
    (stale_weights / 'recognition.pt').write_bytes(b'w')
    (stale_weights / 'evaluation.json').write_text('{"stale": true}', encoding='utf-8')
    (stale_weights / 'smoke_tests.json').write_text('[]', encoding='utf-8')
    (stale_weights / 'manifest.json').write_text('{}', encoding='utf-8')
    stale_out = tmp_path / 'stale_export_out'
    stale_cfg = bridge_mod.export_artifacts(
        export_dir=stale_out,
        version='8.2.0',
        targets=['64', '91'],
        image_count=4,
        weights_dir=stale_weights,
    )
    assert not (stale_out / 'evaluation.json').exists()
    assert not (stale_out / 'smoke_tests.json').exists()
    assert not (stale_out / 'manifest.json').exists()
    assert stale_cfg['recognition']['class_names'] == []

    no_weights_dir = tmp_path / 'config_only_weights'
    no_weights_dir.mkdir()
    (no_weights_dir / 'config.json').write_text('{}', encoding='utf-8')
    try:
        bridge_mod.export_artifacts(
            export_dir=tmp_path / 'no_weights_out',
            version='8.2.1',
            targets=['64'],
            image_count=2,
            weights_dir=no_weights_dir,
        )
        raise AssertionError('Expected RuntimeError when weights_dir contains no .onnx/.pt/.pth files')
    except RuntimeError as error:
        assert '.onnx/.pt/.pth' in str(error)

    try:
        gen_mod._extract_preprocess_kwargs(
            {'recognition': {'preprocess': {'resize_size': [200, 200]}}},
            height=320,
            width=320,
        )
        raise AssertionError('Expected ValueError when resize_size < input_size')
    except ValueError as error:
        assert 'resize_size' in str(error)

    #    (g) train_worker.py uu tien config.json['recognition']['class_names'] cho supported_targets
    #        (tranh dung target_code 'MC-064' gay lech voi evaluated_classes ['64', '91'])
    import sys
    import zipfile

    worker_spec = importlib.util.spec_from_file_location(
        'train_worker_r4', repo_root / 'model' / 'scripts' / 'train_worker.py'
    )
    assert worker_spec and worker_spec.loader
    worker_mod = importlib.util.module_from_spec(worker_spec)
    worker_spec.loader.exec_module(worker_mod)

    class _CaptureClient:
        def __init__(self) -> None:
            self.uploaded_bundle_bytes: bytes | None = None
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 88,
                'target_version': '8.3.0',
                'note': 'label alignment test',
                'dataset_url': '/api/training-jobs/88/dataset.zip',
                'complete_url': '/api/training-jobs/88/complete',
                'fail_url': '/api/training-jobs/88/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, bundle_path: Path, _log: str):
            self.uploaded_bundle_bytes = bundle_path.read_bytes()
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    cap_client = _CaptureClient()
    fake_export = tmp_path / 'fake_export_labels.py'
    fake_export.write_text(
        'import json, os, pathlib\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64", "91"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.98, "macro_f1": 0.98, "per_class_f1": {"64": 0.98, "91": 0.98}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 2], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    worker_mod.process_one_job(
        client=cap_client,
        work_root=tmp_path / 'worker_labels',
        demo=False,
        train_cmd=f'"{sys.executable}" "{fake_export}"',
    )
    assert cap_client.failed_log is None
    assert cap_client.uploaded_bundle_bytes is not None
    with tarfile.open(fileobj=io.BytesIO(cap_client.uploaded_bundle_bytes), mode='r:gz') as arc:
        manifest_member = arc.extractfile('manifest.json')
        assert manifest_member is not None
        packaged_manifest = json.loads(manifest_member.read().decode('utf-8'))
    assert packaged_manifest['supported_targets'] == ['64', '91']


def test_risk04_train_worker_utf8_and_multi_hour_timeout(tmp_path):
    import sys
    import zipfile

    repo_root = Path(__file__).resolve().parents[3]
    worker_spec = importlib.util.spec_from_file_location(
        'train_worker_risk04', repo_root / 'model' / 'scripts' / 'train_worker.py'
    )
    assert worker_spec and worker_spec.loader
    worker_mod = importlib.util.module_from_spec(worker_spec)
    worker_spec.loader.exec_module(worker_mod)

    # Timeout mac dinh cho GPU training phai >= nhieu gio (tuyet doi khong dung timeout ngan cua OTA)
    assert worker_mod.DEFAULT_TRAIN_TIMEOUT_SECONDS >= 4 * 3600

    class _StubClient:
        def __init__(self) -> None:
            self.failed_log: str | None = None
            self.completed_log: str | None = None

        def claim_next(self):
            return {
                'id': 91,
                'target_version': '9.1.0',
                'note': 'utf8 & timeout test',
                'dataset_url': '/api/training-jobs/91/dataset.zip',
                'complete_url': '/api/training-jobs/91/complete',
                'fail_url': '/api/training-jobs/91/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, log: str):
            self.completed_log = log
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    # 1. Script con in byte UTF-8 tieng Viet (phai doc duoc khong loi UnicodeDecodeError tren Windows)
    utf8_script = tmp_path / 'utf8_train.py'
    utf8_script.write_text(
        'import json, os, pathlib, sys\n'
        'sys.stdout.buffer.write("Đã hoàn tất huấn luyện mô hình đếm thuốc\\n".encode("utf-8"))\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 1], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    stub_utf8 = _StubClient()
    worker_mod.process_one_job(
        client=stub_utf8,
        work_root=tmp_path / 'worker_utf8',
        demo=False,
        train_cmd=f'"{sys.executable}" "{utf8_script}"',
    )
    assert stub_utf8.failed_log is None
    assert stub_utf8.completed_log is not None
    assert 'Đã hoàn tất huấn luyện mô hình đếm thuốc' in stub_utf8.completed_log

    # 2. Review #6 Comment 3: Khi dat --train-timeout nho va lenh train sinh cay tien trinh con/chau
    #    (train_worker -> shell=True -> bridge -> shell=True -> grandchild giu pipe stdout),
    #    khi het gio PHAI diet ca tien trinh chau (khong treo communicate() va khong de ro ri GPU)
    import os
    import subprocess
    import time

    def _is_pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name != 'nt':
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            # Tren Linux, tien trinh zombie (Z) van tra ve 0 voi os.kill(pid, 0)
            stat_file = Path(f'/proc/{pid}/stat')
            if stat_file.is_file():
                parts = stat_file.read_text(encoding='utf-8', errors='replace').rsplit(')', 1)
                if len(parts) == 2 and parts[1].strip().startswith('Z'):
                    return False
            return True
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)

    grandchild_pid_file = tmp_path / 'grandchild.pid'
    grandchild_script = tmp_path / 'grandchild_gpu.py'
    grandchild_script.write_text(
        'import os, pathlib, sys, time\n'
        f'pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")\n'
        'sys.stdout.write("holding-gpu-and-pipe\\n")\n'
        'sys.stdout.flush()\n'
        'time.sleep(8)\n',
        encoding='utf-8',
    )
    hang_script = tmp_path / 'hang_train_bridge.py'
    nested_shell_cmd = f'"{sys.executable}" "{grandchild_script}"'
    hang_script.write_text(
        'import subprocess\n'
        f'subprocess.run({nested_shell_cmd!r}, shell=True, check=False)\n',
        encoding='utf-8',
    )
    stub_hang = _StubClient()
    t0 = time.monotonic()
    alive_after_timeout = False
    spawned_pid = 0
    try:
        worker_mod.process_one_job(
            client=stub_hang,
            work_root=tmp_path / 'worker_hang',
            demo=False,
            train_cmd=f'"{sys.executable}" "{hang_script}"',
            train_timeout_seconds=0.8,
        )
        elapsed = time.monotonic() - t0
        assert grandchild_pid_file.is_file(), 'Grandchild process should have started before timeout'
        spawned_pid = int(grandchild_pid_file.read_text(encoding='utf-8').strip())
        # Cho ngan 0.15s de he dieu hanh thu hoi bang tien trinh sau taskkill/killpg
        time.sleep(0.15)
        alive_after_timeout = _is_pid_alive(spawned_pid)
    finally:
        if spawned_pid > 0 and _is_pid_alive(spawned_pid):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(spawned_pid)], capture_output=True, check=False)
            else:
                try:
                    os.kill(spawned_pid, 9)
                except OSError:
                    pass

    assert stub_hang.completed_log is None
    assert stub_hang.failed_log is not None
    assert 'qua thoi gian' in stub_hang.failed_log or 'timeout' in stub_hang.failed_log.lower()
    assert elapsed < 5.0, f'communicate() bi treo cho tien trinh chau dong pipe ({elapsed:.2f}s)'
    assert alive_after_timeout is False, f'Tien trinh chau (PID={spawned_pid}) van con song sau khi timeout!'


def test_risk05_smoke_test_recognition_match_and_eval_manifest_consistency(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'qg-admin-risk05', 'admin')

    # 1. Backend Quality Gate: goi co smoke_tests hop le nhung chi tro toi detector.onnx (bo sot recognition.onnx) -> PHAI CHAN
    wrong_smoke_tar, _ = _make_release_tar(
        '9.0.0',
        evaluation=_valid_eval(),
        smoke_tests_override=[
            {
                'model': 'detector.onnx',
                'input': 'smoke/sample.npy',
                'expected_shape': [1, 2],
                'expected_class_index': 0,
            }
        ],
    )
    r_wrong = _upload(client, admin_hdrs, '9.0.0', wrong_smoke_tar).json()
    assert r_wrong['quality_gate']['publishable'] is False
    assert any('recognition.onnx' in reason for reason in r_wrong['quality_gate']['reasons'])
    assert client.post(f'/api/model-releases/{r_wrong["id"]}/publish', headers=admin_hdrs).status_code == 409

    # 2. evaluate_recognition_bundle.py: doi chieu --predictions voi --eval-dataset-manifest
    repo_root = Path(__file__).resolve().parents[3]
    eval_spec = importlib.util.spec_from_file_location(
        'eval_rec_risk05', repo_root / 'model' / 'scripts' / 'evaluate_recognition_bundle.py'
    )
    assert eval_spec and eval_spec.loader
    eval_mod = importlib.util.module_from_spec(eval_spec)
    eval_spec.loader.exec_module(eval_mod)

    exp_dir = tmp_path / 'exp_risk05'
    exp_dir.mkdir()
    (exp_dir / 'recognition.onnx').write_bytes(b'rec')
    (exp_dir / 'detector.onnx').write_bytes(b'det')
    (exp_dir / 'defect.onnx').write_bytes(b'def')

    manifest_4 = tmp_path / 'val_4.csv'
    manifest_4.write_text(
        'sample_id,class_id\ns1,64\ns2,64\ns3,91\ns4,91\n',
        encoding='utf-8',
    )
    preds_2 = tmp_path / 'preds_2.csv'
    preds_2.write_text(
        'sample_id,true_label,pred_label\ns1,64,64\ns2,64,64\n',
        encoding='utf-8',
    )
    # Lẹch so luong mau (2 vs 4) -> PHAI ValueError
    try:
        eval_mod.build_evaluation_report(
            export_dir=exp_dir,
            dataset_id='val',
            predictions_path=preds_2,
            eval_dataset_manifest_path=manifest_4,
        )
        raise AssertionError('Expected ValueError when prediction row count mismatches eval_dataset_manifest')
    except ValueError as error:
        assert 'so mau' in str(error) or 'khop' in str(error)

    # Cung so luong mau (2 vs 2) nhung KHAC tap sample_id -> PHAI ValueError
    manifest_2 = tmp_path / 'val_2.csv'
    manifest_2.write_text('sample_id,class_id\ns3,64\ns4,91\n', encoding='utf-8')
    try:
        eval_mod.build_evaluation_report(
            export_dir=exp_dir,
            dataset_id='val',
            predictions_path=preds_2,
            eval_dataset_manifest_path=manifest_2,
        )
        raise AssertionError('Expected ValueError when prediction sample IDs mismatch eval_dataset_manifest')
    except ValueError as error:
        assert 'sample' in str(error).lower() or 'dinh danh' in str(error) or 'khop' in str(error)

    # Cung so luong va khop sample_id -> PASS
    manifest_match = tmp_path / 'val_match.csv'
    manifest_match.write_text('sample_id,class_id\ns1,64\ns2,64\n', encoding='utf-8')
    ok_rep = eval_mod.build_evaluation_report(
        export_dir=exp_dir,
        dataset_id='val',
        predictions_path=preds_2,
        eval_dataset_manifest_path=manifest_match,
    )
    assert ok_rep['sample_count'] == 2


def test_review5_worker_job_label_coverage_and_smoke_manifest_label_priority(tmp_path):
    import sys
    import zipfile

    repo_root = Path(__file__).resolve().parents[3]
    worker_spec = importlib.util.spec_from_file_location(
        'train_worker_r5', repo_root / 'model' / 'scripts' / 'train_worker.py'
    )
    gen_spec = importlib.util.spec_from_file_location(
        'gen_smoke_r5', repo_root / 'model' / 'scripts' / 'generate_onnx_smoke_tests.py'
    )
    bridge_spec = importlib.util.spec_from_file_location(
        'bridge_r5', repo_root / 'model' / 'scripts' / 'run_train_and_export.py'
    )
    eval_spec = importlib.util.spec_from_file_location(
        'eval_rec_r5', repo_root / 'model' / 'scripts' / 'evaluate_recognition_bundle.py'
    )
    assert (
        worker_spec and worker_spec.loader
        and gen_spec and gen_spec.loader
        and bridge_spec and bridge_spec.loader
        and eval_spec and eval_spec.loader
    )
    worker_mod = importlib.util.module_from_spec(worker_spec)
    gen_mod = importlib.util.module_from_spec(gen_spec)
    bridge_mod = importlib.util.module_from_spec(bridge_spec)
    eval_mod = importlib.util.module_from_spec(eval_spec)
    worker_spec.loader.exec_module(worker_mod)
    gen_spec.loader.exec_module(gen_mod)
    bridge_spec.loader.exec_module(bridge_mod)
    eval_spec.loader.exec_module(eval_mod)

    # 1. Review #5 Comment 1 (Worker): job yeu cau train them thuoc moi '120', nhung config.json
    #    chi co class_names=['64', '91'] (quen cap nhat --class-order) -> worker PHAI fail_job neu ro '120'
    class _StaleClassOrderClient:
        def __init__(self) -> None:
            self.uploaded_bundle: Path | None = None
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 120,
                'target_version': '10.0.0',
                'note': 'them thuoc 120',
                'dataset_url': '/api/training-jobs/120/dataset.zip',
                'complete_url': '/api/training-jobs/120/complete',
                'fail_url': '/api/training-jobs/120/fail',
                'targets': [
                    {'code': 'MC-064', 'recognition_label': '64'},
                    {'code': 'MC-120', 'recognition_label': '120'},
                ],
            }

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, bundle_path: Path, _log: str):
            self.uploaded_bundle = bundle_path
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    stale_script = tmp_path / 'stale_class_order_train.py'
    stale_script.write_text(
        'import json, os, pathlib\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64", "91"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99, "91": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 2], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    stale_client = _StaleClassOrderClient()
    worker_mod.process_one_job(
        client=stale_client,
        work_root=tmp_path / 'worker_r5_stale',
        demo=False,
        train_cmd=f'"{sys.executable}" "{stale_script}"',
    )
    assert stale_client.uploaded_bundle is None
    assert stale_client.failed_log is not None
    assert '120' in stale_client.failed_log

    # run_train_and_export.export_artifacts cung chan som neu --class-order bo sot nhan trong dataset
    w_r5 = tmp_path / 'weights_r5'
    w_r5.mkdir()
    (w_r5 / 'recognition.onnx').write_bytes(b'rec')
    try:
        bridge_mod.export_artifacts(
            export_dir=tmp_path / 'out_r5_missing_cls',
            version='10.0.0',
            targets=['64', '120'],
            image_count=4,
            weights_dir=w_r5,
            class_order=['64', '91'],
        )
        raise AssertionError('Expected ValueError when class_order misses dataset target 120')
    except ValueError as error:
        assert '120' in str(error)

    # 2. Review #5 Comment 2 (generate_onnx_smoke_tests.py): train-manifest.csv do bridge sinh ra
    #    chua CA target_code ('MC-064') VA recognition_label ('64') -> phai uu tien recognition_label ('64')
    ds_dir = tmp_path / 'bridge_ds'
    (ds_dir / 'MC-064').mkdir(parents=True)
    img_file = ds_dir / 'MC-064' / 'front.jpg'
    img_file.write_bytes(b'fake-jpg')
    (ds_dir / 'dataset_manifest.json').write_text(
        json.dumps(
            {
                'job_id': 120,
                'target_version': '10.0.0',
                'images': [
                    {
                        'target_id': 1,
                        'target_code': 'MC-064',
                        'target_name': 'Thuoc 64',
                        'recognition_label': '64',
                        'file': 'MC-064/front.jpg',
                    }
                ],
            }
        ),
        encoding='utf-8',
    )
    train_csv, _rows, targets_seen = bridge_mod.prepare_dataset_csv(ds_dir)
    assert targets_seen == ['64']
    entries, _stats = gen_mod._resolve_manifest_image_entries(train_csv, limit=1)
    assert len(entries) == 1
    assert entries[0][1] == '64'
    assert (
        gen_mod._verify_smoke_prediction(
            model_rel='recognition.onnx',
            image_path=entries[0][0],
            true_label=entries[0][1],
            class_names=['64', '91'],
            output_shape=[1, 2],
            predicted_class_index=0,
        )
        == 0
    )

    # 3. evaluate_recognition_bundle.py: --predictions dung image_sha256 trong khi --eval-dataset-manifest
    #    chi co crop_path (cung so mau) -> khong duoc bao loi gia do khac mien khoa
    exp_dir = tmp_path / 'exp_sha_vs_path'
    exp_dir.mkdir()
    (exp_dir / 'recognition.onnx').write_bytes(b'rec')
    (exp_dir / 'detector.onnx').write_bytes(b'det')
    (exp_dir / 'defect.onnx').write_bytes(b'def')
    sha_preds = tmp_path / 'sha_preds.csv'
    sha_preds.write_text(
        f'image_sha256,true_label,pred_label\n{"a" * 64},64,64\n{"b" * 64},91,91\n',
        encoding='utf-8',
    )
    path_manifest = tmp_path / 'path_val.csv'
    path_manifest.write_text('crop_path,class_id\ncrops/1.jpg,64\ncrops/2.jpg,91\n', encoding='utf-8')
    rep = eval_mod.build_evaluation_report(
        export_dir=exp_dir,
        dataset_id='val',
        predictions_path=sha_preds,
        eval_dataset_manifest_path=path_manifest,
    )
    assert rep['sample_count'] == 2


def test_train_worker_stops_process_tree_on_server_cancel_and_preserves_chunked_stdout(tmp_path):
    import os
    import subprocess
    import sys
    import time
    import zipfile

    repo_root = Path(__file__).resolve().parents[3]
    worker_spec = importlib.util.spec_from_file_location(
        'train_worker_cancel_mod', repo_root / 'model' / 'scripts' / 'train_worker.py'
    )
    assert worker_spec and worker_spec.loader
    worker_mod = importlib.util.module_from_spec(worker_spec)
    worker_spec.loader.exec_module(worker_mod)

    def _is_pid_alive(pid: int) -> bool:
        if pid <= 0:
            return False
        if os.name != 'nt':
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            except PermissionError:
                return True
            stat_file = Path(f'/proc/{pid}/stat')
            if stat_file.is_file():
                parts = stat_file.read_text(encoding='utf-8', errors='replace').rsplit(')', 1)
                if len(parts) == 2 and parts[1].strip().startswith('Z'):
                    return False
            return True
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)

    class _CancelAwareClient:
        def __init__(self, status_fn) -> None:
            self._status_fn = status_fn
            self.status_polls = 0
            self.completed_log: str | None = None
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 150,
                'target_version': '11.0.0',
                'note': 'cancel test',
                'dataset_url': '/api/training-jobs/150/dataset.zip',
                'status_url': '/api/training-jobs/150/status',
                'complete_url': '/api/training-jobs/150/complete',
                'fail_url': '/api/training-jobs/150/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def get_job_status(self, _status_url: str) -> str | None:
            self.status_polls += 1
            return self._status_fn(self.status_polls)

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, log: str):
            self.completed_log = log
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    # 1. Kiem tra doc stdout nhieu dot qua nhieu chu ky poll (ke ca khi 1 lan mang chap chon tra None)
    chunked_script = tmp_path / 'chunked_train.py'
    chunked_script.write_text(
        'import json, os, pathlib, sys, time\n'
        'sys.stdout.buffer.write("Bước 1: khởi tạo huấn luyện\\n".encode("utf-8"))\n'
        'sys.stdout.flush()\n'
        'time.sleep(0.35)\n'
        'sys.stdout.buffer.write("Bước 2: xuất ONNX thành công\\n".encode("utf-8"))\n'
        'sys.stdout.flush()\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 1], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )
    ok_client = _CancelAwareClient(lambda poll_idx: None if poll_idx == 1 else 'running')
    worker_mod.process_one_job(
        client=ok_client,
        work_root=tmp_path / 'worker_chunked_ok',
        demo=False,
        train_cmd=f'"{sys.executable}" "{chunked_script}"',
        train_timeout_seconds=30.0,
        cancel_poll_seconds=0.12,
    )
    assert ok_client.status_polls >= 1
    assert ok_client.failed_log is None
    assert ok_client.completed_log is not None
    assert 'Bước 1: khởi tạo huấn luyện' in ok_client.completed_log
    assert 'Bước 2: xuất ONNX thành công' in ok_client.completed_log

    # 2. Khi admin bam Huy giua luc cay tien trinh 2 tang dang chay (timeout dai 60s):
    #    worker PHAI phat hien 'cancelled', diet ngay tien trinh chau giu GPU va KHONG goi fail_job/complete_job!
    grandchild_pid_file = tmp_path / 'cancel_grandchild.pid'
    grandchild_script = tmp_path / 'cancel_grandchild_gpu.py'
    grandchild_script.write_text(
        'import os, pathlib, sys, time\n'
        f'pathlib.Path({str(grandchild_pid_file)!r}).write_text(str(os.getpid()), encoding="utf-8")\n'
        'sys.stdout.write("training-on-gpu\\n")\n'
        'sys.stdout.flush()\n'
        'time.sleep(10)\n',
        encoding='utf-8',
    )
    bridge_script = tmp_path / 'cancel_bridge.py'
    nested_cmd = f'"{sys.executable}" "{grandchild_script}"'
    bridge_script.write_text(
        'import subprocess\n'
        f'subprocess.run({nested_cmd!r}, shell=True, check=False)\n',
        encoding='utf-8',
    )

    # Chi tra ve 'cancelled' SAU khi tien trinh chau da thuc su khoi dong va ghi PID
    cancel_client = _CancelAwareClient(
        lambda _poll_idx: 'cancelled' if grandchild_pid_file.is_file() else 'running'
    )
    t0 = time.monotonic()
    spawned_pid = 0
    alive_after_cancel = False
    try:
        worked = worker_mod.process_one_job(
            client=cancel_client,
            work_root=tmp_path / 'worker_cancelled',
            demo=False,
            train_cmd=f'"{sys.executable}" "{bridge_script}"',
            train_timeout_seconds=60.0,
            cancel_poll_seconds=0.15,
        )
        elapsed = time.monotonic() - t0
        assert worked is True
        assert grandchild_pid_file.is_file(), 'Grandchild GPU process must have started before cancel'
        spawned_pid = int(grandchild_pid_file.read_text(encoding='utf-8').strip())
        time.sleep(0.15)
        alive_after_cancel = _is_pid_alive(spawned_pid)
    finally:
        if spawned_pid > 0 and _is_pid_alive(spawned_pid):
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(spawned_pid)], capture_output=True, check=False)
            else:
                try:
                    os.kill(spawned_pid, 9)
                except OSError:
                    pass

    assert elapsed < 5.0, f'Worker khong dung kip thoi khi job bi huy ({elapsed:.2f}s)'
    assert alive_after_cancel is False, f'Tien trinh chau (PID={spawned_pid}) van con song sau khi huy!'
    assert cancel_client.completed_log is None
    assert cancel_client.failed_log is None


def test_review7_worker_done_status_log_tail_file_streaming_and_cleanup(tmp_path, capsys):
    import sys
    import time
    import zipfile

    repo_root = Path(__file__).resolve().parents[3]
    worker_spec = importlib.util.spec_from_file_location(
        'train_worker_r7_mod', repo_root / 'model' / 'scripts' / 'train_worker.py'
    )
    assert worker_spec and worker_spec.loader
    worker_mod = importlib.util.module_from_spec(worker_spec)
    worker_spec.loader.exec_module(worker_mod)

    # 1. fail_job phai giu phan DUOI log[-3900:] (noi chua dong traceback cuoi cung), khong cat dau log[:3900]
    sent_bodies: list[bytes] = []

    class _DummyResp:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _DummyOpener:
        def open(self, req, timeout=None):  # noqa: ARG002
            sent_bodies.append(req.data)
            return _DummyResp()

    real_client = worker_mod.TrainingWorkerClient('http://127.0.0.1:8000', 'key-123')
    real_client._opener = _DummyOpener()
    long_traceback = ('Header line\n' * 500) + 'ValueError: FINAL_ROOT_CAUSE_LINE'
    real_client.fail_job('/api/training-jobs/1/fail', long_traceback)
    sent_payload = json.loads(sent_bodies[0].decode('utf-8'))
    assert len(sent_payload['log']) <= 3900
    assert sent_payload['log'].endswith('ValueError: FINAL_ROOT_CAUSE_LINE')

    # 2. Khi complete_job thanh cong tren server (status='done') nhung phan hoi mang bi dut:
    #    worker KHONG duoc coi la 'cancelled', KHONG goi fail_job, va phai don sach job_dir!
    class _DoneAfterNetBlipClient:
        def __init__(self) -> None:
            self.status_value = 'running'
            self.failed_log: str | None = None

        def claim_next(self):
            return {
                'id': 201,
                'target_version': '12.0.0',
                'note': 'network blip on complete',
                'dataset_url': '/api/training-jobs/201/dataset.zip',
                'status_url': '/api/training-jobs/201/status',
                'complete_url': '/api/training-jobs/201/complete',
                'fail_url': '/api/training-jobs/201/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            }

        def get_job_status(self, _url: str) -> str | None:
            return self.status_value

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, _log: str):
            # Server da commit DONE nhung ket noi bi reset truoc khi worker doc duoc HTTP 200
            self.status_value = 'done'
            raise TimeoutError('Connection reset after server committed DONE')

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_log = log

    blip_client = _DoneAfterNetBlipClient()
    work_done = tmp_path / 'work_done_blip'
    capsys.readouterr()
    worker_mod.process_one_job(
        client=blip_client,
        work_root=work_done,
        demo=True,
        train_cmd=None,
    )
    out = capsys.readouterr().out
    assert blip_client.failed_log is None
    assert 'da bi huy' not in out.lower()
    assert 'done' in out.lower() or 'hoan tat' in out.lower()
    assert not (work_done / 'job_201_v12.0.0').exists(), 'Job da DONE phai duoc don sach job_dir'

    # 3. _run_train_command ghi stdout/stderr ra tep tren dia (khong tich luy toan bo vao RAM) va doc phan duoi,
    #    dong thoi job thanh cong xoa job_dir va job loi chi giu toi da keep_failed_jobs thu muc gan nhat!
    heavy_log_script = tmp_path / 'heavy_stdout.py'
    heavy_log_script.write_text(
        'import json, os, pathlib, sys\n'
        'for i in range(2000):\n'
        '    sys.stdout.write(f"progress-line-{i:04d}-" + ("x" * 40) + "\\n")\n'
        'sys.stdout.write("TAIL_MARKER_SUCCESS\\n")\n'
        'sys.stdout.flush()\n'
        'exp = pathlib.Path(os.environ["EXPORT_DIR"])\n'
        '(exp / "recognition.onnx").write_bytes(b"rec")\n'
        '(exp / "smoke").mkdir(exist_ok=True)\n'
        '(exp / "smoke" / "s0.npy").write_bytes(b"npy")\n'
        '(exp / "config.json").write_text(json.dumps({"recognition": {"file": "recognition.onnx", "class_names": ["64"]}}), encoding="utf-8")\n'
        '(exp / "evaluation.json").write_text(json.dumps({"recognition": {"accuracy": 0.99, "macro_f1": 0.99, "per_class_f1": {"64": 0.99}}}), encoding="utf-8")\n'
        '(exp / "smoke_tests.json").write_text(json.dumps([{"model": "recognition.onnx", "input": "smoke/s0.npy", "expected_shape": [1, 1], "expected_class_index": 0}]), encoding="utf-8")\n',
        encoding='utf-8',
    )

    class _SeqClient:
        def __init__(self, jobs: list[dict]) -> None:
            self._jobs = list(jobs)
            self.completed_logs: list[str] = []
            self.failed_logs: list[str] = []

        def claim_next(self):
            return self._jobs.pop(0) if self._jobs else None

        def download_dataset(self, _url: str, dest_zip: Path) -> None:
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, _url: str, _bundle_path: Path, log: str):
            self.completed_logs.append(log)
            return {}

        def fail_job(self, _url: str, log: str) -> None:
            self.failed_logs.append(log)

    work_cleanup = tmp_path / 'work_cleanup'
    seq_client = _SeqClient(
        [
            {
                'id': 300,
                'target_version': '13.0.0',
                'note': 'ok',
                'dataset_url': '/api/training-jobs/300/dataset.zip',
                'complete_url': '/api/training-jobs/300/complete',
                'fail_url': '/api/training-jobs/300/fail',
                'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
            },
            *[
                {
                    'id': 301 + idx,
                    'target_version': f'13.0.{idx + 1}',
                    'note': 'fail',
                    'dataset_url': f'/api/training-jobs/{301 + idx}/dataset.zip',
                    'complete_url': f'/api/training-jobs/{301 + idx}/complete',
                    'fail_url': f'/api/training-jobs/{301 + idx}/fail',
                    'targets': [{'code': 'MC-064', 'recognition_label': '64'}],
                }
                for idx in range(4)
            ],
        ]
    )
    # Job #300 thanh cong -> giu duoc TAIL_MARKER_SUCCESS va xoa luon thu muc job_300_v13.0.0
    worker_mod.process_one_job(
        client=seq_client,
        work_root=work_cleanup,
        demo=False,
        train_cmd=f'"{sys.executable}" "{heavy_log_script}"',
        keep_failed_jobs=2,
    )
    assert len(seq_client.completed_logs) == 1
    assert 'TAIL_MARKER_SUCCESS' in seq_client.completed_logs[0]
    assert not (work_cleanup / 'job_300_v13.0.0').exists()

    # 4 job that bai lien tiep voi keep_failed_jobs=2 -> chi giu dung 2 thu muc loi moi nhat (303 va 304)
    fail_script = tmp_path / 'fail_tail.py'
    fail_script.write_text('import sys; sys.stderr.write("ERR_FAIL\\n"); raise SystemExit(1)\n', encoding='utf-8')
    for _ in range(4):
        worker_mod.process_one_job(
            client=seq_client,
            work_root=work_cleanup,
            demo=False,
            train_cmd=f'"{sys.executable}" "{fail_script}"',
            keep_failed_jobs=2,
        )
        time.sleep(0.02)
    remaining_dirs = sorted(p.name for p in work_cleanup.iterdir() if p.is_dir())
    assert remaining_dirs == ['job_303_v13.0.3', 'job_304_v13.0.4']
