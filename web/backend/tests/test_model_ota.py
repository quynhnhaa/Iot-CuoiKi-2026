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


def test_device_ota_relative_models_dir_first_install_recovery_and_self_test_python(tmp_path, monkeypatch):
    import importlib.util
    import os
    import subprocess
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_phase1_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. BUG-04 + Review #6 Comment 1: Duong dan tuong doi ./tmp-pi-models va chuyen 3 phien ban lien tiep
    #    (v1.0.0 -> v2.0.0 -> v3.0.0) KHONG duoc lam hong symlink current tu lan cap nhat thu 2 tro di.
    monkeypatch.chdir(tmp_path)
    rel_models = Path('./tmp-pi-models')
    rel_v1 = rel_models / 'releases' / 'v1.0.0'
    rel_v2 = rel_models / 'releases' / 'v2.0.0'
    rel_v3 = rel_models / 'releases' / 'v3.0.0'
    for ver_str, rel_dir in (('1.0.0', rel_v1), ('2.0.0', rel_v2), ('3.0.0', rel_v3)):
        rel_dir.mkdir(parents=True)
        (rel_dir / 'manifest.json').write_text(json.dumps({'version': ver_str}), encoding='utf-8')

    captured_targets: list[tuple[Path, Path | str]] = []
    orig_symlink_to = Path.symlink_to

    def _spy_symlink_to(self: Path, target, target_is_directory: bool = False):
        captured_targets.append((self, target))
        return orig_symlink_to(self, target, target_is_directory=target_is_directory)

    monkeypatch.setattr(Path, 'symlink_to', _spy_symlink_to)
    for expected_cur, expected_prev, rel_dir in (
        ('1.0.0', None, rel_v1),
        ('2.0.0', '1.0.0', rel_v2),
        ('3.0.0', '2.0.0', rel_v3),
    ):
        mod.switch_release(rel_models, rel_dir)
        assert mod.read_current_version(rel_models) == expected_cur
        if (rel_models / 'current').is_symlink():
            assert (rel_models / 'current' / 'manifest.json').is_file()
            assert (rel_models / 'current').resolve() == rel_dir.resolve()
            if expected_prev is not None:
                assert (rel_models / 'previous' / 'manifest.json').is_file()
                prev_manifest = json.loads((rel_models / 'previous' / 'manifest.json').read_text(encoding='utf-8'))
                assert prev_manifest['version'] == expected_prev

    assert captured_targets, 'Expected symlink_to to be attempted'
    for _link_arg, target_arg in captured_targets:
        norm_target = str(target_arg).replace('\\', '/')
        assert not norm_target.startswith('tmp-pi-models/')
        assert norm_target in ('releases/v1.0.0', 'releases/v2.0.0', 'releases/v3.0.0') or Path(target_arg).is_absolute()

    # Kiem chung truc tiep hanh vi POSIX symlink da ton tai ke ca khi chay tren Windows khong co quyen symlink:
    # khi link_path da tro toi releases/v1.0.0, link_path.resolve() di xuyen qua symlink cu!
    posix_models = Path('./tmp-posix-sim')
    p_dirs: dict[str, Path] = {}
    for ver_str in ('1.0.0', '2.0.0', '3.0.0'):
        d = posix_models / 'releases' / f'v{ver_str}'
        d.mkdir(parents=True)
        (d / 'manifest.json').write_text(json.dumps({'version': ver_str}), encoding='utf-8')
        p_dirs[ver_str] = d

    fake_symlinks: dict[str, Path] = {}
    orig_resolve = Path.resolve

    def _posix_like_resolve(self: Path, strict: bool = False) -> Path:
        lexical_abs = os.path.abspath(os.fspath(self))
        if lexical_abs in fake_symlinks:
            rel_dest = fake_symlinks[lexical_abs]
            return orig_resolve(Path(os.path.dirname(lexical_abs)) / rel_dest, strict=strict)
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, 'resolve', _posix_like_resolve)
    try:
        sim_current = Path(os.path.abspath(os.fspath(posix_models / 'current')))
        for ver_str, d in p_dirs.items():
            rel_target = mod._resolve_symlink_target(posix_models / 'current', d)
            fake_symlinks[os.fspath(sim_current)] = rel_target
            deref_dir = (posix_models / 'current').resolve()
            assert (deref_dir / 'manifest.json').is_file(), (
                f'Symlink current hong o phien ban v{ver_str}: target={rel_target!r}, deref={deref_dir}'
            )
            assert json.loads((deref_dir / 'manifest.json').read_text(encoding='utf-8'))['version'] == ver_str
    finally:
        monkeypatch.setattr(Path, 'resolve', orig_resolve)
    monkeypatch.setattr(Path, 'symlink_to', orig_symlink_to)

    # 2. BUG-05 + Review #6 Comment 2:
    #    Khi service loi luc khoi dong (ca lan cai dau tien old_target=None lan khi rollback tu ban cu),
    #    OTA PHAI ghi dau SHA loi (staging/v<ver>.failed) va BO QUA o chu ky ke tiep cho den khi co SHA moi,
    #    tranh vong lap restart dich vu moi 2 phut!
    def _make_simple_bundle(ver: str, weights_bytes: bytes) -> tuple[bytes, str]:
        mf = json.dumps(
            {
                'schema_version': 1,
                'version': ver,
                'files': {'model.stub': hashlib.sha256(weights_bytes).hexdigest()},
            }
        ).encode('utf-8')
        raw = _build_custom_tar([('manifest.json', mf), ('model.stub', weights_bytes)])
        return raw, hashlib.sha256(raw).hexdigest()

    bad_v1_bytes, bad_v1_sha = _make_simple_bundle('1.0.0', b'broken-weights-v1')
    good_v1_bytes, good_v1_sha = _make_simple_bundle('1.0.0', b'fixed-weights-v1')
    bad_v2_bytes, bad_v2_sha = _make_simple_bundle('2.0.0', b'broken-weights-v2')
    good_v201_bytes, good_v201_sha = _make_simple_bundle('2.0.1', b'fixed-weights-v201')

    class _ConfigurableOtaClient:
        def __init__(self, version: str, sha: str, payload_bytes: bytes) -> None:
            self.version = version
            self.sha = sha
            self.payload_bytes = payload_bytes
            self.reports: list[dict] = []
            self.downloads = 0

        def set_release(self, version: str, sha: str, payload_bytes: bytes) -> None:
            self.version = version
            self.sha = sha
            self.payload_bytes = payload_bytes

        def get_latest(self):
            return {
                'version': self.version,
                'sha256': self.sha,
                'download_url': f'/api/device/model/{self.version}/download',
            }

        def download_bundle(self, _url: str, destination: Path) -> None:
            self.downloads += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.payload_bytes)

        def report(self, *, state: str, current_version=None, target_version=None, last_error=None) -> None:
            self.reports.append(
                {
                    'state': state,
                    'current_version': current_version,
                    'target_version': target_version,
                    'last_error': last_error,
                }
            )

    fresh_models = Path('./fresh-models')
    stub_client = _ConfigurableOtaClient('1.0.0', bad_v1_sha, bad_v1_bytes)
    orig_run_self_test = mod._run_self_test
    orig_restart_and_check_service = mod.restart_and_check_service
    monkeypatch.setattr(mod, '_run_self_test', lambda _release_dir, **_kwargs: None)

    restart_calls = 0

    def _fail_restart(_svc: str, _wait: float) -> tuple[bool, str]:
        nonlocal restart_calls
        restart_calls += 1
        return False, 'pill-ai.service failed'

    def _ok_restart(_svc: str, _wait: float) -> tuple[bool, str]:
        nonlocal restart_calls
        restart_calls += 1
        return True, ''

    # (2a) Lan cai dau tien that bai -> xoa current, ghi v1.0.0.failed
    monkeypatch.setattr(mod, 'restart_and_check_service', _fail_restart)
    rc1 = mod.run_once(
        client=stub_client,
        models_dir=fresh_models,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
    )
    assert rc1 == 1
    assert restart_calls == 1
    assert stub_client.downloads == 1
    assert stub_client.reports[-1]['state'] == 'failed'
    assert mod.read_current_version(fresh_models) is None
    assert not (fresh_models / 'current').is_symlink()
    assert not (fresh_models / 'current.txt').exists()
    assert (fresh_models / 'staging' / 'v1.0.0.failed').is_file()

    # Chu ky timer ke tiep voi CUNG bad_v1_sha -> PHAI bo qua ngay (khong tai lai, khong restart, khong doi state)
    rc1_repeat = mod.run_once(
        client=stub_client,
        models_dir=fresh_models,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
    )
    assert rc1_repeat == 0
    assert restart_calls == 1
    assert stub_client.downloads == 1
    assert stub_client.reports[-1]['state'] == 'failed'

    # Khi server cap nhat goi moi (SHA khac: good_v1_sha) -> cho phep tai va ap dung thanh cong
    stub_client.set_release('1.0.0', good_v1_sha, good_v1_bytes)
    monkeypatch.setattr(mod, 'restart_and_check_service', _ok_restart)
    rc1_fixed = mod.run_once(
        client=stub_client,
        models_dir=fresh_models,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
    )
    assert rc1_fixed == 0
    assert restart_calls == 2
    assert stub_client.downloads == 2
    assert stub_client.reports[-1]['state'] == 'applied'
    assert mod.read_current_version(fresh_models) == '1.0.0'

    # (2b) Dang chay v1.0.0 on dinh, nang cap len v2.0.0 bi loi khoi dong -> rollback ve v1.0.0 (ban cu khoi dong OK)
    #      va chu ky 2 phut tiep theo TUYET DOI KHONG restart lai dich vu dang chay tot!
    stub_client.set_release('2.0.0', bad_v2_sha, bad_v2_bytes)

    def _fail_v2_ok_v1(_svc: str, _wait: float) -> tuple[bool, str]:
        nonlocal restart_calls
        restart_calls += 1
        if mod.read_current_version(fresh_models) == '2.0.0':
            return False, 'pill-ai.service failed on v2.0.0'
        return True, ''

    monkeypatch.setattr(mod, 'restart_and_check_service', _fail_v2_ok_v1)
    rc2_fail = mod.run_once(
        client=stub_client,
        models_dir=fresh_models,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
    )
    assert rc2_fail == 1
    assert restart_calls == 4
    assert stub_client.downloads == 3
    assert stub_client.reports[-1]['state'] == 'rolled_back'
    assert mod.read_current_version(fresh_models) == '1.0.0'
    assert (fresh_models / 'staging' / 'v2.0.0.failed').is_file()

    # Chu ky timer tiep theo voi cung bad_v2_sha -> bo qua ngay, giu nguyen rolled_back va khong dung toi service
    reports_count_before = len(stub_client.reports)
    rc2_repeat = mod.run_once(
        client=stub_client,
        models_dir=fresh_models,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
    )
    assert rc2_repeat == 0
    assert restart_calls == 4
    assert stub_client.downloads == 3
    assert len(stub_client.reports) == reports_count_before
    assert mod.read_current_version(fresh_models) == '1.0.0'

    # Admin phat hanh ban sua loi v2.0.1 -> cap nhat thanh cong va don sach staging
    stub_client.set_release('2.0.1', good_v201_sha, good_v201_bytes)
    monkeypatch.setattr(mod, 'restart_and_check_service', _ok_restart)
    rc2_fixed = mod.run_once(
        client=stub_client,
        models_dir=fresh_models,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
    )
    assert rc2_fixed == 0
    assert restart_calls == 5
    assert stub_client.reports[-1]['state'] == 'applied'
    assert mod.read_current_version(fresh_models) == '2.0.1'
    assert not (fresh_models / 'staging').exists()

    # 3. RISK-01 & RISK-04: OTA_SELF_TEST_PYTHON va timeout + encoding='utf-8' cho subprocess
    monkeypatch.setattr(mod, '_run_self_test', orig_run_self_test)
    monkeypatch.setattr(mod, 'restart_and_check_service', orig_restart_and_check_service)
    custom_py = tmp_path / 'ai-venv' / 'python'
    monkeypatch.setenv('OTA_SELF_TEST_PYTHON', str(custom_py))
    seen_calls: list[dict] = []

    class _DoneProc:
        returncode = 0
        stdout = 'ok'
        stderr = ''

    def _fake_subproc_ok(cmd, **kwargs):
        seen_calls.append({'cmd': cmd, 'kwargs': kwargs})
        return _DoneProc()

    monkeypatch.setattr(mod.subprocess, 'run', _fake_subproc_ok)
    mod._run_self_test(rel_v1)
    assert seen_calls[0]['cmd'][0] == str(custom_py)
    assert seen_calls[0]['kwargs'].get('encoding') == 'utf-8'
    assert seen_calls[0]['kwargs'].get('errors') == 'replace'
    assert (seen_calls[0]['kwargs'].get('timeout') or 0) > 0

    def _fake_subproc_timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get('timeout') or 1)

    monkeypatch.setattr(mod.subprocess, 'run', _fake_subproc_timeout)
    try:
        mod._run_self_test(rel_v1)
        raise AssertionError('Expected RuntimeError on self_test timeout')
    except RuntimeError as error:
        assert 'qua thoi gian' in str(error) or 'timeout' in str(error).lower()

    ok_svc, err_svc = mod.restart_and_check_service('pill-ai.service', 0.0)
    assert ok_svc is False
    assert 'timeout' in err_svc.lower() or 'qua thoi gian' in err_svc.lower()


def test_device_ota_quarantines_self_test_failure_and_reports_broken_rollback(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import urllib.error
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_verify_rb_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    def _bundle(ver: str, body: bytes) -> tuple[bytes, str]:
        mf = json.dumps(
            {'schema_version': 1, 'version': ver, 'files': {'model.stub': hashlib.sha256(body).hexdigest()}}
        ).encode('utf-8')
        raw = _build_custom_tar([('manifest.json', mf), ('model.stub', body)])
        return raw, hashlib.sha256(raw).hexdigest()

    v1_bytes, v1_sha = _bundle('1.0.0', b'v1-good')
    v2_bad_bytes, v2_bad_sha = _bundle('2.0.0', b'v2-self-test-fail')
    v2_good_bytes, v2_good_sha = _bundle('2.0.0', b'v2-self-test-pass')

    class _Client:
        def __init__(self, version: str, sha: str, data: bytes) -> None:
            self.version = version
            self.sha = sha
            self.data = data
            self.downloads = 0
            self.fail_network_once = False
            self.reports: list[dict] = []

        def get_latest(self):
            return {
                'version': self.version,
                'sha256': self.sha,
                'download_url': f'/api/device/model/{self.version}/download',
            }

        def download_bundle(self, _url: str, destination: Path) -> None:
            self.downloads += 1
            if self.fail_network_once:
                self.fail_network_once = False
                raise urllib.error.URLError('Temporary Wi-Fi drop')
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.data)

        def report(self, *, state: str, current_version=None, target_version=None, last_error=None) -> None:
            self.reports.append(
                {
                    'state': state,
                    'current_version': current_version,
                    'target_version': target_version,
                    'last_error': last_error,
                }
            )

    models_dir = tmp_path / 'models-verify-rb'

    # 1. Loi mang tam thoi (URLError) KHONG duoc ghi .failed de chu ky sau tai lai duoc;
    #    nhung loi self-test that (self_test.py tra ma khac 0) PHAI ghi .failed de chu ky 2 khong tai lai!
    client = _Client('1.0.0', v1_sha, v1_bytes)
    client.fail_network_once = True
    ok_self_test = tmp_path / 'ok_self_test.py'
    ok_self_test.write_text('raise SystemExit(0)\n', encoding='utf-8')
    monkeypatch.setattr(mod, 'SELF_TEST_SCRIPT', ok_self_test)
    assert (
        mod.run_once(
            client=client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
            self_test_python=sys.executable,
        )
        == 1
    )
    assert not (models_dir / 'staging' / 'v1.0.0.failed').exists()

    assert (
        mod.run_once(
            client=client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
            self_test_python=sys.executable,
        )
        == 0
    )
    assert mod.read_current_version(models_dir) == '1.0.0'

    # Bay gio server xuat ban v2.0.0 bi do self-test (ma thoat xac dinh EXIT_BUNDLE_INVALID=10)
    # -> chu ky 1 fail & ghi .failed; chu ky 2 BO QUA khong tai lai!
    client.version, client.sha, client.data = '2.0.0', v2_bad_sha, v2_bad_bytes
    downloads_before = client.downloads
    fail_self_test = tmp_path / 'fail_self_test.py'
    fail_self_test.write_text(
        'import sys; sys.stderr.write("Self-test ONNX output mismatch\\n"); raise SystemExit(10)\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(mod, 'SELF_TEST_SCRIPT', fail_self_test)
    rc_st1 = mod.run_once(
        client=client,
        models_dir=models_dir,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=False,
        health_wait_seconds=0.0,
        keep_releases=3,
        self_test_python=sys.executable,
    )
    assert rc_st1 == 1
    assert client.downloads == downloads_before + 1
    assert (models_dir / 'staging' / 'v2.0.0.failed').is_file()

    rc_st2 = mod.run_once(
        client=client,
        models_dir=models_dir,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=False,
        health_wait_seconds=0.0,
        keep_releases=3,
        self_test_python=sys.executable,
    )
    assert rc_st2 == 0
    assert client.downloads == downloads_before + 1, 'Chu ky 2 khong duoc tai lai goi da truot self-test'

    # 2. Rollback ma ban cu v1.0.0 CUNG khong khoi dong lai duoc -> trang thai bao phai la 'failed' (khong phai 'rolled_back')
    client.version, client.sha, client.data = '2.0.0', v2_good_sha, v2_good_bytes
    monkeypatch.setattr(mod, 'SELF_TEST_SCRIPT', ok_self_test)
    monkeypatch.setattr(
        mod,
        'restart_and_check_service',
        lambda _svc, _wait: (False, 'systemd unit crashed on both new and old'),
    )
    rc_rb_dead = mod.run_once(
        client=client,
        models_dir=models_dir,
        batch_lock_file=None,
        service_name='pill-ai.service',
        use_systemd=True,
        health_wait_seconds=0.0,
        keep_releases=3,
        self_test_python=sys.executable,
    )
    assert rc_rb_dead == 1
    assert client.reports[-1]['state'] == 'failed'
    assert 'rollback' in (client.reports[-1]['last_error'] or '').lower()


def test_device_ota_detects_truncated_download_and_env_errors_without_quarantine(tmp_path, monkeypatch):
    import email.message
    import http.client
    import importlib.util
    import urllib.error
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_trunc_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mf = json.dumps(
        {'schema_version': 1, 'version': '1.0.0', 'files': {'model.stub': hashlib.sha256(b'good-v1').hexdigest()}}
    ).encode('utf-8')
    good_bytes = _build_custom_tar([('manifest.json', mf), ('model.stub', b'good-v1')])
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    # 1. OtaClient.download_bundle: ket noi dut som (doc duoc it byte hon Content-Length)
    #    PHAI nem IncompleteRead, xoa tep tam va KHONG duoc ghi .failed cho ban tot!
    class _TruncatedHTTPResp:
        def __init__(self, partial: bytes, declared_len: int) -> None:
            self._buf = io.BytesIO(partial)
            msg = email.message.Message()
            msg['Content-Length'] = str(declared_len)
            self.headers = msg

        def read(self, amt: int = -1) -> bytes:
            return self._buf.read(amt)

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    class _DynamicOpener:
        def __init__(self) -> None:
            self.mode = 'truncated'
            self.downloads = 0

        def open(self, req, timeout=None):  # noqa: ARG002
            url = req.full_url
            if url.endswith('/api/device/model/latest'):
                body = json.dumps(
                    {
                        'version': '1.0.0',
                        'sha256': good_sha,
                        'download_url': '/api/device/model/1.0.0/download',
                    }
                ).encode('utf-8')
                return _TruncatedHTTPResp(body, len(body))
            if url.endswith('/api/device/model/report'):
                return _TruncatedHTTPResp(b'{}', 2)
            self.downloads += 1
            if self.mode == 'truncated':
                return _TruncatedHTTPResp(good_bytes[:40], len(good_bytes))
            if self.mode == 'http_401':
                raise urllib.error.HTTPError(url, 401, 'Rotated API key', None, None)
            if self.mode == 'http_403':
                raise urllib.error.HTTPError(url, 403, 'Forbidden', None, None)
            if self.mode == 'http_404':
                raise urllib.error.HTTPError(url, 404, 'Release unpublished mid-flight', None, None)
            if self.mode == 'disk_full':
                raise OSError(28, 'No space left on device')
            return _TruncatedHTTPResp(good_bytes, len(good_bytes))

    real_client = mod.OtaClient('http://127.0.0.1:8000', 'pi-key')
    dyn_opener = _DynamicOpener()
    real_client._opener = dyn_opener

    # Kiem tra truc tiep download_bundle nem IncompleteRead va xoa file do dang
    partial_dest = tmp_path / 'partial.tar.gz'
    try:
        real_client.download_bundle('/api/device/model/1.0.0/download', partial_dest)
        raise AssertionError('Expected IncompleteRead when payload is shorter than Content-Length')
    except http.client.IncompleteRead:
        pass
    assert not partial_dest.exists()

    models_dir = tmp_path / 'models-transient'
    monkeypatch.setattr(mod, '_run_self_test', lambda _d, **_kw: None)

    # Cac ca loi mang / moi truong (truncated, 401, 403, 404, OSError ENOSPC during download OR extract)
    # TUYET DOI KHONG duoc ghi v1.0.0.failed!
    for transient_mode in ('truncated', 'http_401', 'http_403', 'http_404', 'disk_full'):
        dyn_opener.mode = transient_mode
        rc = mod.run_once(
            client=real_client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        assert rc == 1
        assert not (models_dir / 'staging' / 'v1.0.0.failed').exists(), (
            f'Loi tam thoi ({transient_mode}) khong duoc cach ly vinh vien ban tot!'
        )

    # Kiem tra OSError (het dia ENOSPC) ngay trong safe_extract_tar_gz cung KHONG ghi .failed
    dyn_opener.mode = 'ok'
    orig_extract = mod.safe_extract_tar_gz

    def _disk_full_extract(*_args, **_kwargs):
        raise OSError(28, 'No space left on device while extracting')

    monkeypatch.setattr(mod, 'safe_extract_tar_gz', _disk_full_extract)
    assert (
        mod.run_once(
            client=real_client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 1
    )
    assert not (models_dir / 'staging' / 'v1.0.0.failed').exists()
    monkeypatch.setattr(mod, 'safe_extract_tar_gz', orig_extract)

    # Khi mang/dia phuc hoi -> tai va ap dung thanh cong ngay CUNG SHA ban dau!
    assert (
        mod.run_once(
            client=real_client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 0
    )
    assert mod.read_current_version(models_dir) == '1.0.0'


def test_device_ota_retries_sha_mismatch_before_quarantine_and_supports_clear_failed_cli(
    tmp_path, monkeypatch
):
    import importlib.util
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_sha_retry_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mf = json.dumps(
        {'schema_version': 1, 'version': '1.0.0', 'files': {'model.stub': hashlib.sha256(b'ok').hexdigest()}}
    ).encode('utf-8')
    good_bytes = _build_custom_tar([('manifest.json', mf), ('model.stub', b'ok')])
    good_sha = hashlib.sha256(good_bytes).hexdigest()

    class _ShaTestClient:
        def __init__(self) -> None:
            self.payload = b'corrupted-middlebox-bytes'
            self.downloads = 0

        def get_latest(self):
            return {
                'version': '1.0.0',
                'sha256': good_sha,
                'download_url': '/api/device/model/1.0.0/download',
            }

        def download_bundle(self, _url: str, destination: Path) -> None:
            self.downloads += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(self.payload)

        def report(self, **_kwargs) -> None:
            pass

    models_dir = tmp_path / 'models-sha-retry'
    monkeypatch.setattr(mod, '_run_self_test', lambda _d, **_kw: None)
    sha_client = _ShaTestClient()

    # Lan 1 & lan 2 sai SHA: chua ghi .failed (cho phep thu lai)
    for attempt in (1, 2):
        assert (
            mod.run_once(
                client=sha_client,
                models_dir=models_dir,
                batch_lock_file=None,
                service_name='pill-ai.service',
                use_systemd=False,
                health_wait_seconds=0.0,
                keep_releases=3,
            )
            == 1
        )
        assert sha_client.downloads == attempt
        assert not (models_dir / 'staging' / 'v1.0.0.failed').exists()

    # Lan 3 sai SHA lien tiep cho cung expected_sha -> ghi .failed cach ly; lan 4 khong tai lai nua!
    assert (
        mod.run_once(
            client=sha_client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 1
    )
    assert sha_client.downloads == 3
    assert (models_dir / 'staging' / 'v1.0.0.failed').is_file()

    assert (
        mod.run_once(
            client=sha_client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 0
    )
    assert sha_client.downloads == 3

    # Co CLI --clear-failed giup quan tri vien go cach ly thu cong (khong can api-key) va tai lai ban tot!
    rc_clear = mod.main(['--models-dir', str(models_dir), '--clear-failed'])
    assert rc_clear == 0
    assert not (models_dir / 'staging' / 'v1.0.0.failed').exists()

    sha_client.payload = good_bytes
    assert (
        mod.run_once(
            client=sha_client,
            models_dir=models_dir,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 0
    )
    assert mod.read_current_version(models_dir) == '1.0.0'


def test_device_ota_batch_lock_keeps_live_pid_past_max_age_and_parses_iso_json(tmp_path):
    from datetime import datetime, timezone
    import importlib.util
    import os
    import time
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_lock_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    lock_file = tmp_path / 'batch.running'

    # 1. JSON co started_at dang chuoi ISO-8601 (hoac khong phai float) VAN phai giu duoc pid hop le!
    parsed_pid, parsed_ts = mod._parse_lock_metadata(
        json.dumps({'pid': os.getpid(), 'started_at': '2026-12-05T10:30:00Z'})
    )
    assert parsed_pid == os.getpid()
    assert parsed_ts is not None

    parsed_pid_bad_ts, parsed_bad_ts = mod._parse_lock_metadata(
        json.dumps({'pid': os.getpid(), 'started_at': 'not-a-timestamp'})
    )
    assert parsed_pid_bad_ts == os.getpid()
    assert parsed_bad_ts is None

    # 2. Khi PID con song (tien trinh phan cung dang chay me dem keo dai > max_age_seconds),
    #    TUYET DOI KHONG xoa tep khoa ke ca khi tuoi tep > max_age_seconds!
    #    (a) Tren /proc that cua Linux va Windows: started_at >= thoi diem khoi dong tien trinh hien tai,
    #        nhung tuoi khoa da vuot max_age_seconds:
    very_old = time.time() - 10 * 3600
    now_iso = datetime.now(timezone.utc).isoformat().replace('+00:00', 'Z')
    lock_file.write_text(
        json.dumps({'pid': os.getpid(), 'started_at': now_iso}),
        encoding='utf-8',
    )
    os.utime(lock_file, (very_old, very_old))
    time.sleep(0.05)
    assert mod._is_batch_running(lock_file, max_age_seconds=0.01) is True
    assert lock_file.exists(), 'Khong duoc xoa tep khoa khi tien trinh phan cung (PID) van con song!'

    #    (b) Gia lap tien trinh tren Linux /proc da chay lien tuc 10 gio (> 4 gio mac dinh):
    clk_tck = (
        int(os.sysconf('SC_CLK_TCK'))
        if hasattr(os, 'sysconf') and 'SC_CLK_TCK' in getattr(os, 'sysconf_names', ())
        else 100
    )
    long_proc = tmp_path / 'proc_10h'
    (long_proc / str(os.getpid())).mkdir(parents=True)
    boot_ts = int(very_old) - 100
    (long_proc / 'stat').write_text(f'cpu  1 2 3 4\nbtime {boot_ts}\n', encoding='utf-8')
    after_comm = ['S'] + ['0'] * 18 + [str(95 * clk_tck), '0', '0']
    (long_proc / str(os.getpid()) / 'stat').write_text(
        f'{os.getpid()} (pill-hw) ' + ' '.join(after_comm) + '\n',
        encoding='utf-8',
    )
    very_old_iso = datetime.fromtimestamp(very_old, tz=timezone.utc).isoformat().replace('+00:00', 'Z')
    lock_file.write_text(
        json.dumps({'pid': os.getpid(), 'started_at': very_old_iso}),
        encoding='utf-8',
    )
    os.utime(lock_file, (very_old, very_old))
    assert mod._is_batch_running(lock_file, max_age_seconds=60, proc_root=long_proc) is True
    assert lock_file.exists()

    # 3. Khi PID da chet -> xoa ngay khong can cho max_age_seconds
    lock_file.write_text(json.dumps({'pid': 99999999, 'started_at': '2026-12-05T10:30:00Z'}), encoding='utf-8')
    assert mod._is_batch_running(lock_file, max_age_seconds=3600) is False
    assert not lock_file.exists()

    # 4. Chi khi KHONG doc duoc PID (vd tep rong) moi dung nguong tuoi max_age_seconds
    lock_file.write_text('', encoding='utf-8')
    os.utime(lock_file, (very_old, very_old))
    assert mod._is_batch_running(lock_file, max_age_seconds=3600) is False
    assert not lock_file.exists()


def test_device_ota_self_test_distinguishes_env_timeout_from_corrupt_bundle(tmp_path, monkeypatch):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]
    updater_spec = importlib.util.spec_from_file_location('ota_updater_st_mod', repo_root / 'device' / 'ota_updater.py')
    self_test_spec = importlib.util.spec_from_file_location('self_test_exit_mod', repo_root / 'device' / 'self_test.py')
    assert updater_spec and updater_spec.loader and self_test_spec and self_test_spec.loader
    mod = importlib.util.module_from_spec(updater_spec)
    st_mod = importlib.util.module_from_spec(self_test_spec)
    updater_spec.loader.exec_module(mod)
    self_test_spec.loader.exec_module(st_mod)

    # 1. Kiem tra ma thoat cua device/self_test.py:
    #    - Thieu onnxruntime/numpy khi chay smoke_tests -> ma thoat 1 (loi moi truong, KHONG phai EXIT_BUNDLE_INVALID)
    env_err_dir = tmp_path / 'rel_missing_ort'
    env_err_dir.mkdir()
    (env_err_dir / 'recognition.onnx').write_bytes(b'fake-onnx')
    (env_err_dir / 'smoke.npy').write_bytes(b'fake-npy')
    (env_err_dir / 'manifest.json').write_text(
        json.dumps(
            {
                'schema_version': 1,
                'version': '1.0.0',
                'files': {
                    'recognition.onnx': hashlib.sha256(b'fake-onnx').hexdigest(),
                    'smoke.npy': hashlib.sha256(b'fake-npy').hexdigest(),
                },
                'smoke_tests': [{'model': 'recognition.onnx', 'input': 'smoke.npy'}],
            }
        ),
        encoding='utf-8',
    )
    monkeypatch.setitem(sys.modules, 'onnxruntime', None)
    assert st_mod.main(['--model-dir', str(env_err_dir)]) == 1

    #    - Sai SHA-256 tep trong goi -> ma thoat EXIT_BUNDLE_INVALID (10)
    corrupt_dir = tmp_path / 'rel_corrupt_sha'
    corrupt_dir.mkdir()
    (corrupt_dir / 'model.stub').write_bytes(b'tampered')
    (corrupt_dir / 'manifest.json').write_text(
        json.dumps({'schema_version': 1, 'version': '1.0.0', 'files': {'model.stub': '0' * 64}}),
        encoding='utf-8',
    )
    assert st_mod.main(['--model-dir', str(corrupt_dir)]) == st_mod.EXIT_BUNDLE_INVALID

    # 2. Kiem tra ota_updater.run_once:
    #    - Loi tam thoi / moi truong o self-test (TimeoutExpired hoac ma thoat != 10 nhu thieu onnxruntime)
    #      PHAI giu lai thu muc da giai nen (khong tai lai goi 500 MB moi 2 phut!),
    #      va sau N=3 lan loi lien tiep thi cach ly .failed kem bao cao ly do!
    mf = json.dumps(
        {'schema_version': 1, 'version': '1.0.0', 'files': {'model.stub': hashlib.sha256(b'ok').hexdigest()}}
    ).encode('utf-8')
    bundle_bytes = _build_custom_tar([('manifest.json', mf), ('model.stub', b'ok')])
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()

    class _CountingClient:
        def __init__(self) -> None:
            self.downloads = 0
            self.reports: list[dict] = []

        def get_latest(self):
            return {'version': '1.0.0', 'sha256': bundle_sha, 'download_url': '/api/device/model/1.0.0/download'}

        def download_bundle(self, _url: str, destination: Path) -> None:
            self.downloads += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle_bytes)

        def report(self, **kwargs) -> None:
            self.reports.append(kwargs)

    # (a) Chu ky 1 self-test timeout -> giu thu muc giai nen; chu ky 2 self-test OK -> ap dung ma KHONG tai lai!
    models_timeout_recover = tmp_path / 'models-st-timeout-recover'
    client_recover = _CountingClient()
    orig_subproc_run = mod.subprocess.run

    def _timeout_run(cmd, **_kwargs):
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)

    monkeypatch.setattr(mod.subprocess, 'run', _timeout_run)
    assert (
        mod.run_once(
            client=client_recover,
            models_dir=models_timeout_recover,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 1
    )
    assert client_recover.downloads == 1
    assert (models_timeout_recover / 'releases' / 'v1.0.0').is_dir(), 'Phai giu lai thu muc da qua kiem SHA'
    assert not (models_timeout_recover / 'staging' / 'v1.0.0.failed').exists()

    monkeypatch.setattr(mod.subprocess, 'run', orig_subproc_run)
    ok_st_script = tmp_path / 'ok_st.py'
    ok_st_script.write_text('raise SystemExit(0)\n', encoding='utf-8')
    monkeypatch.setattr(mod, 'SELF_TEST_SCRIPT', ok_st_script)
    assert (
        mod.run_once(
            client=client_recover,
            models_dir=models_timeout_recover,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
            self_test_python=sys.executable,
        )
        == 0
    )
    assert client_recover.downloads == 1, 'Chu ky 2 phai dung lai thu muc da giai nen, KHONG tai lai goi!'
    assert mod.read_current_version(models_timeout_recover) == '1.0.0'

    # (b) Loi moi truong (ma thoat 1: chua cai onnxruntime) lap lai:
    #     - Lan 1 & 2: KHONG tai lai (downloads giu nguyen = 1), chua ghi .failed
    #     - Lan 3: dat nguong -> ghi .failed, xoa thu muc giai nen va bao failed kem ly do
    #     - Lan 4: bo qua ngay (return 0, khong tai lai, khong chay self-test nua)
    models_env_streak = tmp_path / 'models-st-env-streak'
    client_streak = _CountingClient()
    env_fail_script = tmp_path / 'env_fail_st.py'
    env_fail_script.write_text(
        'import sys; sys.stderr.write("No module named onnxruntime\\n"); raise SystemExit(1)\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(mod, 'SELF_TEST_SCRIPT', env_fail_script)

    for attempt in (1, 2):
        assert (
            mod.run_once(
                client=client_streak,
                models_dir=models_env_streak,
                batch_lock_file=None,
                service_name='pill-ai.service',
                use_systemd=False,
                health_wait_seconds=0.0,
                keep_releases=3,
                self_test_python=sys.executable,
            )
            == 1
        )
        assert client_streak.downloads == 1, f'Lan thu {attempt} khong duoc tai lai goi model!'
        assert not (models_env_streak / 'staging' / 'v1.0.0.failed').exists()

    assert (
        mod.run_once(
            client=client_streak,
            models_dir=models_env_streak,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
            self_test_python=sys.executable,
        )
        == 1
    )
    assert client_streak.downloads == 1
    assert (models_env_streak / 'staging' / 'v1.0.0.failed').is_file()
    assert not (models_env_streak / 'releases' / 'v1.0.0').exists()
    assert client_streak.reports[-1]['state'] == 'failed'
    assert 'onnxruntime' in (client_streak.reports[-1]['last_error'] or '')

    assert (
        mod.run_once(
            client=client_streak,
            models_dir=models_env_streak,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
            self_test_python=sys.executable,
        )
        == 0
    )
    assert client_streak.downloads == 1


def test_device_ota_idle_gate_skips_download_and_self_test_during_batch_and_guards_pid_reuse(
    tmp_path, monkeypatch
):
    import importlib.util
    import os
    from pathlib import Path

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_idle_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mf = json.dumps(
        {'schema_version': 1, 'version': '1.0.0', 'files': {'model.stub': hashlib.sha256(b'ok').hexdigest()}}
    ).encode('utf-8')
    bundle_bytes = _build_custom_tar([('manifest.json', mf), ('model.stub', b'ok')])
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()

    class _TrackingClient:
        def __init__(self) -> None:
            self.downloads = 0
            self.reports: list[dict] = []

        def get_latest(self):
            return {'version': '1.0.0', 'sha256': bundle_sha, 'download_url': '/api/device/model/1.0.0/download'}

        def download_bundle(self, _url: str, destination: Path) -> None:
            self.downloads += 1
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle_bytes)

        def report(self, **kwargs) -> None:
            self.reports.append(kwargs)

    self_test_runs = 0

    def _spy_self_test(_release_dir: Path, **_kwargs) -> None:
        nonlocal self_test_runs
        self_test_runs += 1

    monkeypatch.setattr(mod, '_run_self_test', _spy_self_test)
    models_dir = tmp_path / 'models-idle-gate'
    lock_file = tmp_path / 'batch.running'
    lock_file.write_text(str(os.getpid()), encoding='utf-8')
    client = _TrackingClient()

    # 1. Me dem dang chay TRUOC khi tai -> hoan ngay o dau chu ky (0 download, 0 self-test)!
    assert (
        mod.run_once(
            client=client,
            models_dir=models_dir,
            batch_lock_file=lock_file,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 0
    )
    assert client.downloads == 0
    assert self_test_runs == 0
    assert client.reports[-1]['state'] == 'idle'

    # 2. Gia lap goi da tai & ghi .verified tu truoc khi me bat dau -> 3 chu ky timer giua me
    #    TUYET DOI KHONG chay lai _run_self_test (tranh tranh chap CPU voi pipeline dem thuoc)!
    rel_v1 = models_dir / 'releases' / 'v1.0.0'
    rel_v1.mkdir(parents=True)
    (rel_v1 / 'manifest.json').write_bytes(mf)
    (rel_v1 / 'model.stub').write_bytes(b'ok')
    (models_dir / 'staging').mkdir(parents=True, exist_ok=True)
    (models_dir / 'staging' / 'v1.0.0.verified').write_text(bundle_sha, encoding='utf-8')

    for _ in range(3):
        assert (
            mod.run_once(
                client=client,
                models_dir=models_dir,
                batch_lock_file=lock_file,
                service_name='pill-ai.service',
                use_systemd=False,
                health_wait_seconds=0.0,
                keep_releases=3,
            )
            == 0
        )
    assert self_test_runs == 0
    assert client.downloads == 0

    # Khi me dem ket thuc -> chay _run_self_test dung 1 lan truoc khi doi symlink sang v1.0.0!
    lock_file.unlink()
    assert (
        mod.run_once(
            client=client,
            models_dir=models_dir,
            batch_lock_file=lock_file,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 0
    )
    assert self_test_runs == 1
    assert mod.read_current_version(models_dir) == '1.0.0'

    # 3. Kiem tra chong tai su dung PID bang truong starttime (field 22 cua /proc/<pid>/stat, don vi clock ticks)
    #    ma KHONG bi anh huong khi Raspberry Pi khong co RTC va NTP nhay gio dong ho tuong (btime thay doi)!
    fake_proc = tmp_path / 'fake_proc'
    pid_dir = fake_proc / str(os.getpid())
    pid_dir.mkdir(parents=True)
    # Gia lap NTP vua nhay btime len nam 2026 (1_796_500_000), starttime = 50_000 ticks
    (fake_proc / 'stat').write_text('cpu  1 2 3 4\nbtime 1796500000\n', encoding='utf-8')
    after_comm = ['S'] + ['0'] * 18 + ['50000', '0', '0']
    (pid_dir / 'stat').write_text(f'{os.getpid()} (python3) ' + ' '.join(after_comm) + '\n', encoding='utf-8')

    # (a) Pi khoi dong chua co mang (gio tuong con o nam 2020), phan cung chi ghi started_at nam 2020 (khong co starttime):
    #     Khi co mang va NTP nhay gio, TUYET DOI KHONG duoc xoa nham khoa cua me dang chay!
    lock_file.write_text(
        json.dumps({'pid': os.getpid(), 'started_at': '2020-01-01T00:00:10Z'}),
        encoding='utf-8',
    )
    assert mod._is_batch_running(lock_file, proc_root=fake_proc) is True
    assert lock_file.exists(), 'NTP nhay gio tren Pi khong RTC khong duoc lam mat khoa me dang chay!'

    # (b) Phan cung ghi starttime (field 22 cua /proc/self/stat):
    #     - starttime lech (25000 != 50000 -> PID da bi tai su dung sau khi crash) -> xoa khoa!
    lock_file.write_text(json.dumps({'pid': os.getpid(), 'starttime': 25000}), encoding='utf-8')
    assert mod._is_batch_running(lock_file, proc_root=fake_proc) is False
    assert not lock_file.exists()

    #     - starttime khop (50000 == 50000 -> dung chu khoa ke ca khi started_at lech do NTP) -> giu khoa!
    lock_file.write_text(
        json.dumps({'pid': os.getpid(), 'starttime': 50000, 'started_at': '2020-01-01T00:00:10Z'}),
        encoding='utf-8',
    )
    assert mod._is_batch_running(lock_file, proc_root=fake_proc) is True
    assert lock_file.exists()

    # 4. --clear-failed giu khoa .ota.lock (neu 1 tien trinh ota_updater khac dang giu khoa thi khong dua tranh)
    (models_dir / 'staging').mkdir(parents=True, exist_ok=True)
    (models_dir / 'staging' / 'v2.0.0.failed').write_text('deadbeef', encoding='utf-8')
    with mod._acquire_updater_lock(models_dir) as acquired:
        assert acquired is True
        rc_busy = mod.main(['--models-dir', str(models_dir), '--clear-failed', '--lock-wait', '0.05'])
        assert rc_busy == 1
        assert (models_dir / 'staging' / 'v2.0.0.failed').is_file()
    assert mod.main(['--models-dir', str(models_dir), '--clear-failed']) == 0
    assert not (models_dir / 'staging' / 'v2.0.0.failed').exists()


def test_device_ota_truncates_long_last_error_and_re_reports_applied_state(client, tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    from app.config import get_settings

    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'ota-r9-admin', 'admin')
    _, api_key = make_user(client, 'pi-r9-1', 'machine')
    pi_hdrs = {'X-API-Key': api_key}

    updater_path = Path(__file__).resolve().parents[3] / 'device' / 'ota_updater.py'
    spec = importlib.util.spec_from_file_location('ota_updater_rep_mod', updater_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. OtaClient.report cat gon last_error <= 2000 ky tu (giu phan duoi) de server khong tu choi 422!
    captured_payloads: list[dict] = []

    class _TestClientOpener:
        def open(self, req, timeout=None):  # noqa: ARG002
            body = json.loads(req.data.decode('utf-8')) if req.data else None
            if body is not None:
                captured_payloads.append(body)
            path = req.full_url.removeprefix('http://testserver')
            res = client.request(req.get_method(), path, headers=dict(req.header_items()), content=req.data)
            assert res.status_code < 400, f'Server rejected {path} with {res.status_code}: {res.text}'

            class _Resp:
                def read(self, _amt: int = -1) -> bytes:
                    return res.content

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

            return _Resp()

    ota_client = mod.OtaClient('http://testserver', api_key)
    ota_client._opener = _TestClientOpener()

    huge_error = ('onnxruntime warning line\n' * 150) + 'FINAL_SELF_TEST_ROOT_CAUSE'
    assert len(huge_error) > 3000
    ota_client.report(
        state='failed',
        # So khac 1.0.0 dung o buoc 2: server khong cho tai len so phien ban Pi da tung bao.
        current_version='0.9.0',
        target_version='0.9.1',
        last_error=huge_error,
    )
    devices = client.get('/api/model-releases/devices', headers=admin_hdrs).json()
    assert devices[0]['state'] == 'failed'
    assert devices[0]['last_error'] is not None
    assert len(devices[0]['last_error']) <= 2000
    assert devices[0]['last_error'].endswith('FINAL_SELF_TEST_ROOT_CAUSE')

    # 2. Khi current_version == target_version, run_once VẪN gui report(state='applied')
    #    de tu phuc hoi neu ban tin applied truoc do bi rot mang va cap nhat updated_at!
    b_v1 = _make_bundle_bytes('1.0.0')
    up = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('pill-model-v1.0.0.tar.gz', b_v1, 'application/gzip')},
    ).json()
    assert client.post(f'/api/model-releases/{up["id"]}/publish', headers=admin_hdrs).status_code == 200

    # Gia lap tren Web dang ket o trang thai cu 'verifying' do lan report applied truoc bi mat mang
    assert (
        client.post(
            '/api/device/model/report',
            headers=pi_hdrs,
            json={'current_version': '0.9.0', 'target_version': '1.0.0', 'state': 'verifying'},
        ).status_code
        == 200
    )

    pi_models = tmp_path / 'pi-already-on-v1'
    v1_dir = pi_models / 'releases' / 'v1.0.0'
    v1_dir.mkdir(parents=True)
    (v1_dir / 'manifest.json').write_text(json.dumps({'version': '1.0.0'}), encoding='utf-8')
    mod.switch_release(pi_models, v1_dir)
    assert mod.read_current_version(pi_models) == '1.0.0'

    assert (
        mod.run_once(
            client=ota_client,
            models_dir=pi_models,
            batch_lock_file=None,
            service_name='pill-ai.service',
            use_systemd=False,
            health_wait_seconds=0.0,
            keep_releases=3,
        )
        == 0
    )
    devices_after = client.get('/api/model-releases/devices', headers=admin_hdrs).json()
    assert devices_after[0]['state'] == 'applied'
    assert devices_after[0]['current_version'] == '1.0.0'
    assert devices_after[0]['target_version'] == '1.0.0'


def test_ota_and_training_complete_reject_truncated_tar_gz_with_422_and_return_utc_timestamps(
    client, tmp_path, monkeypatch
):
    from app.config import get_settings

    settings = get_settings()
    releases_dir = tmp_path / 'releases'
    monkeypatch.setattr(settings, 'model_releases_dir', releases_dir)
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')

    admin_hdrs = auth_headers(client, 'trunc-admin', 'admin')
    _, pi_key = make_user(client, 'pi-trunc-1', 'machine')
    _, trainer_key = make_user(client, 'gpu-trunc-1', 'trainer')
    pi_hdrs = {'X-API-Key': pi_key}
    worker_hdrs = {'X-API-Key': trainer_key}

    valid_bundle = _make_bundle_bytes('4.0.0')
    # Cat nua dau cua goi .tar.gz hop le: tarfile.open('r:gz') qua duoc header dau,
    # nhung getmembers()/read() nem EOFError / zlib.error giua chung -> PHAI tra 422 thay vi 500!
    truncated_half = valid_bundle[: len(valid_bundle) // 2]

    res_upload = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('truncated.tar.gz', truncated_half, 'application/gzip')},
    )
    assert res_upload.status_code == 422
    if releases_dir.exists():
        assert list(releases_dir.iterdir()) == [], 'Tep tam .upload-*.tmp phai duoc don sach khi goi cat cut'

    # Kiem tra luon endpoint POST /api/training-jobs/{id}/complete dung chung stream_and_verify_bundle
    fake_png = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
    assert (
        client.post(
            '/api/targets/with-images',
            headers=admin_hdrs,
            data={'code': 'MC-064', 'name': 'Thuoc 64', 'recognition_label': 'MC-064'},
            files=[('images', ('a.png', fake_png + b'a', 'image/png')), ('images', ('b.png', fake_png + b'b', 'image/png'))],
        ).status_code
        == 201
    )
    assert client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '4.0.0'}).status_code == 201
    claimed = client.post('/api/training-jobs/claim', headers=worker_hdrs).json()

    res_complete = client.post(
        claimed['complete_url'],
        headers=worker_hdrs,
        files={'file': ('truncated-worker.tar.gz', truncated_half, 'application/gzip')},
    )
    assert res_complete.status_code == 422

    # Kiem tra cac moc thoi gian tra ve tu /api/model-releases va /api/model-releases/devices co hau to UTC ro rang
    ok_up = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('pill-model-v4.0.1.tar.gz', _make_bundle_bytes('4.0.1'), 'application/gzip')},
    )
    assert ok_up.status_code == 201
    rel_id = ok_up.json()['id']
    pub = client.post(f'/api/model-releases/{rel_id}/publish', headers=admin_hdrs).json()
    assert pub['created_at'].endswith(('Z', '+00:00'))
    assert pub['published_at'].endswith(('Z', '+00:00'))

    rep = client.post(
        '/api/device/model/report',
        headers=pi_hdrs,
        json={'current_version': '4.0.1', 'target_version': '4.0.1', 'state': 'applied'},
    ).json()
    assert rep['updated_at'].endswith(('Z', '+00:00'))
    devs = client.get('/api/model-releases/devices', headers=admin_hdrs).json()
    assert devs[0]['updated_at'].endswith(('Z', '+00:00'))
