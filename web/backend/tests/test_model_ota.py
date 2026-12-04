import hashlib
import io
import json
import tarfile

from conftest import auth_headers, make_user


def _make_bundle_bytes(version: str, *, corrupt_hash: bool = False) -> bytes:
    payload = f'demo-model-weights-{version}'.encode('utf-8')
    det_payload = b'fixed-detector-weights'
    def_payload = b'fixed-defect-weights'
    sample_npy = b'fake-npy-tensor'
    digest = hashlib.sha256(payload).hexdigest()
    det_digest = hashlib.sha256(det_payload).hexdigest()
    def_digest = hashlib.sha256(def_payload).hexdigest()
    sample_digest = hashlib.sha256(sample_npy).hexdigest()
    if corrupt_hash:
        digest = '0' * 64
    manifest = {
        'schema_version': 1,
        'version': version,
        'bundle_kind': 'production',
        'deployment_scope': 'academic_experiment_only',
        'supported_targets': ['MC-064'],
        'notes': f'Ghi chu {version}',
        'files': {
            'recognition.onnx': digest,
            'detector.onnx': det_digest,
            'defect.onnx': def_digest,
            'smoke/sample.npy': sample_digest,
        },
        'smoke_tests': [
            {
                'model': 'recognition.onnx',
                'input': 'smoke/sample.npy',
                'expected_shape': [1, 1],
                'expected_class_index': 0,
            }
        ],
        'evaluation': {
            'protocol_version': 'recognition_v1',
            'dataset_id': 'golden_eval_v1',
            'dataset_fingerprint': 'fp-golden-v1',
            'sample_count': 200,
            'evaluated_classes': ['MC-064'],
            'includes_previous_classes': True,
            'recognition': {
                'model_file': 'recognition.onnx',
                'model_sha256': digest,
                'accuracy': 0.97,
                'macro_f1': 0.97,
                'per_class_f1': {'MC-064': 0.97},
            },
            'verifier': {'status': 'not_included', 'identity_gate_validated': False},
            'fixed_components': {
                'detector': {'file': 'detector.onnx', 'sha256': det_digest, 'compatible': True},
                'defect': {'file': 'defect.onnx', 'sha256': def_digest, 'compatible': True},
            },
        },
    }
    manifest_bytes = json.dumps(manifest).encode('utf-8')

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        for arcname, data in (
            ('manifest.json', manifest_bytes),
            ('recognition.onnx', payload),
            ('detector.onnx', det_payload),
            ('defect.onnx', def_payload),
            ('smoke/sample.npy', sample_npy),
        ):
            info = tarfile.TarInfo(arcname)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_ota_upload_publish_download_and_report(client, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'ota-admin', 'admin')
    op_hdrs = auth_headers(client, 'ota-op', 'operator')
    _, api_key = make_user(client, 'pi-quay-1', 'machine')
    pi_hdrs = {'X-API-Key': api_key}

    # Chua co ban nao xuat ban -> 404
    assert client.get('/api/device/model/latest', headers=pi_hdrs).status_code == 404

    # Operator khong duoc upload/xuat ban; admin khong goi duoc endpoint device
    bundle_v1 = _make_bundle_bytes('1.0.0')
    assert (
        client.post(
            '/api/model-releases',
            headers=op_hdrs,
            files={'file': ('model-v1.0.0.tar.gz', bundle_v1, 'application/gzip')},
        ).status_code
        == 403
    )
    assert client.get('/api/device/model/latest', headers=admin_hdrs).status_code == 403

    # Goi sai SHA-256 bi tu choi 422
    bad_bundle = _make_bundle_bytes('1.0.0', corrupt_hash=True)
    assert (
        client.post(
            '/api/model-releases',
            headers=admin_hdrs,
            files={'file': ('bad.tar.gz', bad_bundle, 'application/gzip')},
        ).status_code
        == 422
    )

    # Admin upload v1.0.0 (draft) -> Pi chua thay
    up1 = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        data={'changelog': 'Ban khoi dau'},
        files={'file': ('pill-model-v1.0.0.tar.gz', bundle_v1, 'application/gzip')},
    )
    assert up1.status_code == 201
    rel1 = up1.json()
    assert rel1['version'] == '1.0.0'
    assert rel1['status'] == 'draft'
    assert rel1['uploaded_by_username'] == 'ota-admin'
    assert rel1['published_by_username'] is None
    assert client.get('/api/device/model/latest', headers=pi_hdrs).status_code == 404
    assert client.get('/api/device/model/1.0.0/download', headers=pi_hdrs).status_code == 404

    # Admin publish v1.0.0 -> Pi thay va tai duoc dung SHA-256
    pub1 = client.post(f'/api/model-releases/{rel1["id"]}/publish', headers=admin_hdrs)
    assert pub1.status_code == 200
    assert pub1.json()['status'] == 'published'
    assert pub1.json()['published_by_username'] == 'ota-admin'

    latest = client.get('/api/device/model/latest', headers=pi_hdrs)
    assert latest.status_code == 200
    assert latest.json()['version'] == '1.0.0'
    assert latest.json()['sha256'] == hashlib.sha256(bundle_v1).hexdigest()

    dl = client.get(latest.json()['download_url'], headers=pi_hdrs)
    assert dl.status_code == 200
    assert dl.content == bundle_v1
    assert dl.headers['X-Model-SHA256'] == latest.json()['sha256']

    # Pi bao cao trang thai applied -> admin xem duoc o /devices
    rep = client.post(
        '/api/device/model/report',
        headers=pi_hdrs,
        json={'current_version': '1.0.0', 'target_version': '1.0.0', 'state': 'applied'},
    )
    assert rep.status_code == 200
    devices = client.get('/api/model-releases/devices', headers=admin_hdrs).json()
    assert len(devices) == 1
    assert devices[0]['machine_username'] == 'pi-quay-1'
    assert devices[0]['current_version'] == '1.0.0'
    assert devices[0]['state'] == 'applied'

    # Upload & publish v1.1.0 -> v1.0.0 tu dong chuyen sang archived
    bundle_v2 = _make_bundle_bytes('1.1.0')
    rel2 = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('pill-model-v1.1.0.tar.gz', bundle_v2, 'application/gzip')},
    ).json()
    client.post(f'/api/model-releases/{rel2["id"]}/publish', headers=admin_hdrs)
    releases = {r['version']: r['status'] for r in client.get('/api/model-releases', headers=admin_hdrs).json()}
    assert releases == {'1.1.0': 'published', '1.0.0': 'archived'}

    # Phan trang limit / offset va cursor before_id (khong nhay mat phien ban khi co upload chen giua)
    page1 = client.get('/api/model-releases?limit=1&offset=0', headers=admin_hdrs).json()
    page2 = client.get('/api/model-releases?limit=1&offset=1', headers=admin_hdrs).json()
    assert [r['version'] for r in page1] == ['1.1.0']
    assert [r['version'] for r in page2] == ['1.0.0']

    bundle_v3 = _make_bundle_bytes('1.2.0')
    client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('pill-model-v1.2.0.tar.gz', bundle_v3, 'application/gzip')},
    )
    cursor_next = client.get(
        f'/api/model-releases?limit=1&before_id={page1[0]["id"]}',
        headers=admin_hdrs,
    ).json()
    assert [r['version'] for r in cursor_next] == ['1.0.0']


def _build_custom_tar(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_ota_rejects_traversal_extra_files_duplicates_and_non_string_notes(client, tmp_path, monkeypatch):
    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'sec-admin', 'admin')

    payload = b'weights-data'
    digest = hashlib.sha256(payload).hexdigest()
    manifest_bytes = json.dumps(
        {'schema_version': 1, 'version': '3.0.0', 'files': {'detector.stub': digest}}
    ).encode('utf-8')

    # 1. Duong dan traversal dung ../ hoac backslash bi chan 422
    for bad_name in ('../../etc/passwd', '/etc/passwd', r'sub\..\evil.stub'):
        bad_tar = _build_custom_tar([
            ('manifest.json', manifest_bytes),
            ('detector.stub', payload),
            (bad_name, b'x'),
        ])
        res = client.post(
            '/api/model-releases',
            headers=admin_hdrs,
            files={'file': ('bad.tar.gz', bad_tar, 'application/gzip')},
        )
        assert res.status_code == 422, f'Expected 422 for {bad_name}, got {res.status_code}'

    # 2. Tep thua khong khai bao trong manifest.json bi chan 422
    extra_tar = _build_custom_tar([
        ('manifest.json', manifest_bytes),
        ('detector.stub', payload),
        ('sneaky.py', b'print(1)'),
    ])
    assert (
        client.post(
            '/api/model-releases',
            headers=admin_hdrs,
            files={'file': ('extra.tar.gz', extra_tar, 'application/gzip')},
        ).status_code
        == 422
    )

    # 3. Trung ten tep trong tar bi chan 422
    dup_tar = _build_custom_tar([
        ('manifest.json', manifest_bytes),
        ('detector.stub', b'tampered'),
        ('detector.stub', payload),
    ])
    assert (
        client.post(
            '/api/model-releases',
            headers=admin_hdrs,
            files={'file': ('dup.tar.gz', dup_tar, 'application/gzip')},
        ).status_code
        == 422
    )

    # 4. manifest.notes khong phai chuoi (vd int/dict) khong lam crash 500
    weird_notes_manifest = json.dumps(
        {'schema_version': 1, 'version': '3.0.1', 'notes': {'a': 1}, 'files': {'detector.stub': digest}}
    ).encode('utf-8')
    ok_tar = _build_custom_tar([('manifest.json', weird_notes_manifest), ('detector.stub', payload)])
    res = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('ok.tar.gz', ok_tar, 'application/gzip')},
    )
    assert res.status_code == 201
    assert res.json()['changelog'] is None


def test_device_ota_helpers_block_traversal_and_cross_origin(tmp_path):
    import importlib.util
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Chan URL ngoai server goc
    assert mod._resolve_same_origin_url('http://127.0.0.1:8000', '/api/device/model/1.0.0/download') == (
        'http://127.0.0.1:8000/api/device/model/1.0.0/download'
    )
    try:
        mod._resolve_same_origin_url('http://127.0.0.1:8000', 'http://evil.example/api/device/model/1.0.0/download')
        raise AssertionError('Expected RuntimeError for cross-origin URL')
    except RuntimeError:
        pass

    # Chan version doc hai
    try:
        mod.validate_version('../etc')
        raise AssertionError('Expected RuntimeError for malicious version')
    except RuntimeError:
        pass

    # safe_extract_tar_gz chan tep thua va rollback khong ghi de previous
    payload = b'weights'
    manifest = json.dumps(
        {'schema_version': 1, 'version': '1.0.0', 'files': {'a.stub': hashlib.sha256(payload).hexdigest()}}
    ).encode('utf-8')
    bad_tar_path = tmp_path / 'bad.tar.gz'
    bad_tar_path.write_bytes(
        _build_custom_tar([('manifest.json', manifest), ('a.stub', payload), ('extra.txt', b'1')])
    )
    try:
        mod.safe_extract_tar_gz(bad_tar_path, tmp_path / 'out')
        raise AssertionError('Expected RuntimeError for undeclared file')
    except RuntimeError:
        pass

    # rollback_release giu nguyen previous
    models_dir = tmp_path / 'models'
    v1 = models_dir / 'releases' / 'v1.0.0'
    v2 = models_dir / 'releases' / 'v2.0.0'
    v1.mkdir(parents=True)
    v2.mkdir(parents=True)
    mod.switch_release(models_dir, v1)
    old = mod.switch_release(models_dir, v2)
    assert old is not None
    mod.rollback_release(models_dir, old)
    assert (models_dir / 'current.txt').read_text(encoding='utf-8').strip() == '1.0.0'
    if (models_dir / 'previous').is_symlink():
        assert (models_dir / 'current').resolve() == v1.resolve()
        assert (models_dir / 'previous').resolve() == v1.resolve()
    else:
        assert (models_dir / 'previous.txt').read_text(encoding='utf-8').strip() == '1.0.0'
