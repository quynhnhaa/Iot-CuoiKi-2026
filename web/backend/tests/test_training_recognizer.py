"""Chon model nhan dien khi tao yeu cau train va smoke test NCNN cho goi Pi 4."""
from __future__ import annotations

import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest

from conftest import auth_headers, make_user

FAKE_PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32
REPO_ROOT = Path(__file__).resolve().parents[3]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_target(client, admin_hdrs):
    up = client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-REC', 'name': 'Viên thử', 'recognition_label': 'rec_1'},
        files=[
            ('images', ('a.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('b.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    assert up.status_code == 201


def test_training_job_stores_selected_recognizer_and_claim_returns_it(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    admin_hdrs = auth_headers(client, 'rec-admin', 'admin')
    _, trainer_key = make_user(client, 'rec-gpu', 'trainer')
    worker_hdrs = {'X-API-Key': trainer_key}
    _seed_target(client, admin_hdrs)

    # Khong gui recognizer -> model mac dinh cua goi Pi 4
    default_job = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.0'})
    assert default_job.status_code == 201
    assert default_job.json()['recognizer'] == 'dinov2_small'

    chosen = client.post(
        '/api/training-jobs',
        headers=admin_hdrs,
        json={'target_version': '3.0.1', 'recognizer': 'convnext_nano'},
    )
    assert chosen.status_code == 201
    assert chosen.json()['recognizer'] == 'convnext_nano'

    # Model khong chay duoc tren goi NCNN (hoac ten la) -> 422, khong tao job
    for bad in ('mobileclip2_s0', 'dinov2_base', 'rm -rf'):
        rejected = client.post(
            '/api/training-jobs',
            headers=admin_hdrs,
            json={'target_version': '3.0.9', 'recognizer': bad},
        )
        assert rejected.status_code == 422, bad

    listed = {job['target_version']: job['recognizer'] for job in client.get('/api/training-jobs', headers=admin_hdrs).json()}
    assert listed == {'3.0.0': 'dinov2_small', '3.0.1': 'convnext_nano'}

    first = client.post('/api/training-jobs/claim', headers=worker_hdrs).json()
    second = client.post('/api/training-jobs/claim', headers=worker_hdrs).json()
    assert (first['target_version'], first['recognizer']) == ('3.0.0', 'dinov2_small')
    assert (second['target_version'], second['recognizer']) == ('3.0.1', 'convnext_nano')
    assert client.get(f'/api/training-jobs/{second["id"]}', headers=admin_hdrs).json()['recognizer'] == 'convnext_nano'


def test_migration_007_adds_recognizer_with_default_for_existing_jobs(tmp_path):
    from sqlalchemy import create_engine, inspect, text

    migrations = Path(__file__).resolve().parents[1] / 'migrations'
    mig_006 = _load('mig_006_for_007', migrations / '006_create_ota_and_training_tables.py')
    mig_007 = _load('mig_007_mod', migrations / '007_add_training_job_recognizer.py')

    engine = create_engine(f'sqlite:///{tmp_path / "upgrade_007.db"}')
    try:
        with engine.begin() as conn:
            conn.execute(text('CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(64))'))
        # 007 truoc 006 -> bao loi ro rang thay vi tao bang thieu cot
        with pytest.raises(RuntimeError):
            mig_007.run_migration(engine)
        mig_006.run_migration(engine)
        with engine.begin() as conn:
            conn.execute(text(
                "INSERT INTO training_jobs (target_version, status, created_at) VALUES ('1.0.0', 'done', '2026-12-01')"
            ))
        mig_007.run_migration(engine)
        mig_007.run_migration(engine)  # chay lai khong loi
        assert 'recognizer' in {c['name'] for c in inspect(engine).get_columns('training_jobs')}
        with engine.begin() as conn:
            assert conn.execute(text('SELECT recognizer FROM training_jobs')).scalar_one() == 'dinov2_small'
    finally:
        engine.dispose()


def _ncnn_manifest(smoke: dict, files: dict | None = None) -> dict:
    return {
        'version': '4.0.0',
        'files': files if files is not None else {
            'recognition_dinov2_small.ncnn.param': 'a' * 64,
            'recognition_dinov2_small.ncnn.bin': 'b' * 64,
            'smoke/recognition_image.npy': 'c' * 64,
            'smoke/recognition_geometry.npy': 'd' * 64,
            'smoke/recognition_expected.npy': 'e' * 64,
        },
        'smoke_tests': [smoke],
    }


NCNN_SMOKE = {
    'runtime': 'ncnn',
    'model': 'recognition_dinov2_small.ncnn.bin',
    'input': 'smoke/recognition_image.npy',
    'extra_inputs': ['smoke/recognition_geometry.npy'],
    'expected_output': 'smoke/recognition_expected.npy',
    'atol': 0.05,
    'expected_shape': [1, 5],
    'expected_class_index': 2,
}


def test_quality_gate_accepts_ncnn_smoke_tests_and_rejects_incomplete_pairs():
    from app.services.quality_gate import validate_manifest_evaluation

    validate_manifest_evaluation(_ncnn_manifest(dict(NCNN_SMOKE)))

    bad_cases = [
        # Thieu .ncnn.param di kem
        _ncnn_manifest(dict(NCNN_SMOKE), files={
            'recognition_dinov2_small.ncnn.bin': 'b' * 64,
            'smoke/recognition_image.npy': 'c' * 64,
            'smoke/recognition_geometry.npy': 'd' * 64,
            'smoke/recognition_expected.npy': 'e' * 64,
        }),
        # Runtime ncnn nhung tro vao .onnx
        _ncnn_manifest(dict(NCNN_SMOKE, model='recognition.onnx')),
        # Runtime la
        _ncnn_manifest(dict(NCNN_SMOKE, runtime='tflite')),
        # Input phu khong phai .npy / khong co trong goi
        _ncnn_manifest(dict(NCNN_SMOKE, extra_inputs=['smoke/geo.bin'])),
        _ncnn_manifest(dict(NCNN_SMOKE, expected_output='smoke/missing.npy')),
        _ncnn_manifest(dict(NCNN_SMOKE, atol=-1)),
    ]
    for manifest in bad_cases:
        with pytest.raises(ValueError):
            validate_manifest_evaluation(manifest)


def test_package_bundle_validates_ncnn_smoke_tests():
    package = _load('package_bundle_ncnn', REPO_ROOT / 'model' / 'scripts' / 'package_model_bundle.py')
    files = set(_ncnn_manifest(NCNN_SMOKE)['files'])
    assert package._validate_smoke_tests([dict(NCNN_SMOKE)], files) == [NCNN_SMOKE]
    with pytest.raises(ValueError):
        package._validate_smoke_tests([dict(NCNN_SMOKE)], files - {'recognition_dinov2_small.ncnn.param'})
    with pytest.raises(ValueError):
        package._validate_smoke_tests([dict(NCNN_SMOKE)], files - {'smoke/recognition_geometry.npy'})
    with pytest.raises(ValueError):
        package._validate_smoke_tests([dict(NCNN_SMOKE, runtime='tflite')], files)


def test_worker_passes_selected_recognizer_to_train_command_and_rejects_unsafe_names(tmp_path):
    worker = _load('train_worker_recognizer', REPO_ROOT / 'model' / 'scripts' / 'train_worker.py')

    class _StubClient:
        def __init__(self, recognizer):
            self.recognizer = recognizer
            self.failed_log = None

        def claim_next(self):
            job = {
                'id': 11,
                'target_version': '11.0.0',
                'note': None,
                'dataset_url': '/api/training-jobs/11/dataset.zip',
                'complete_url': '/api/training-jobs/11/complete',
                'fail_url': '/api/training-jobs/11/fail',
                'targets': [{'code': 'MC-REC', 'recognition_label': 'rec_1'}],
            }
            if self.recognizer is not None:
                job['recognizer'] = self.recognizer
            return job

        def download_dataset(self, _url, dest_zip):
            dest_zip.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dest_zip, 'w') as zf:
                zf.writestr('dataset_manifest.json', json.dumps({'images': []}))

        def complete_job(self, *_args, **_kwargs):
            return {}

        def fail_job(self, _url, log):
            self.failed_log = log

    seen = tmp_path / 'seen.txt'
    fake_train = tmp_path / 'fake_train.py'
    fake_train.write_text(
        'import os, pathlib, sys\n'
        f'pathlib.Path({str(seen)!r}).write_text(os.environ["RECOGNIZER"])\n'
        'sys.exit(3)\n',
        encoding='utf-8',
    )
    command = f'"{sys.executable}" "{fake_train}"'

    for recognizer, expected in (('convnext_femto', 'convnext_femto'), (None, 'dinov2_small')):
        seen.unlink(missing_ok=True)
        stub = _StubClient(recognizer)
        worker.process_one_job(client=stub, work_root=tmp_path / 'jobs', demo=False, train_cmd=command)
        assert seen.read_text() == expected
        assert stub.failed_log is not None  # lenh train gia thoat ma 3

    seen.unlink(missing_ok=True)
    stub = _StubClient('x; touch /tmp/pwned')
    worker.process_one_job(client=stub, work_root=tmp_path / 'jobs', demo=False, train_cmd=command)
    assert not seen.exists()
    assert 'Model nhan dien khong hop le' in stub.failed_log


def test_job_list_shows_release_metrics_and_gate_summary(client, session_factory):
    """Bang lich su train hien luon Acc/F1/trang thai Gate cua goi ma job tao ra."""
    from app.models import ModelRelease, TrainingJob

    admin_hdrs = auth_headers(client, 'rec-admin-sum', 'admin')
    manifest = {
        'version': '4.0.0',
        'bundle_kind': 'production',
        'evaluation': {
            'sample_count': 10,
            'recognition': {
                'accuracy': 0.9,
                'macro_f1': 0.87,
                'per_class_f1': {'a': 0.94, 'b': 0.67},
                'per_class_support': {'a': 8, 'b': 2},
            },
        },
    }
    testing_session, _ = session_factory
    with testing_session() as session:
        release = ModelRelease(
            version='4.0.0', filename='b.tar.gz', stored_name='b-4.tar.gz', sha256='0' * 64,
            size_bytes=1, manifest_json=json.dumps(manifest),
        )
        session.add(release)
        session.flush()
        session.add(TrainingJob(target_version='4.0.0', status='done', release_id=release.id))
        session.add(TrainingJob(target_version='4.0.1', status='pending'))
        session.commit()
        release_id = release.id

    jobs = {job['target_version']: job for job in client.get('/api/training-jobs', headers=admin_hdrs).json()}
    assert jobs['4.0.1']['release'] is None
    summary = jobs['4.0.0']['release']
    assert summary['id'] == release_id and summary['version'] == '4.0.0'
    assert (summary['accuracy'], summary['macro_f1'], summary['sample_count']) == (0.9, 0.87, 10)
    assert (summary['min_per_class_label'], summary['min_per_class_f1']) == ('b', 0.67)
    assert summary['gate_status'] in ('passed', 'failed')
    assert isinstance(summary['warning_count'], int)
    detail = client.get(f'/api/training-jobs/{jobs["4.0.0"]["id"]}', headers=admin_hdrs).json()
    assert detail['release']['id'] == release_id


def test_delete_release_rules(client, session_factory, tmp_path, monkeypatch):
    """Xoa duoc goi nhap va ban da luu tru; khong xoa ban dang phat hanh hay ban Pi dang chay."""
    from app.config import get_settings
    from app.models import DeviceOtaStatus, ModelRelease, TrainingJob

    settings = get_settings()
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path)
    admin_hdrs = auth_headers(client, 'rel-del-admin', 'admin')
    machine_id, _ = make_user(client, 'rel-del-pi', 'machine')
    testing_session, _ = session_factory
    ids = {}
    with testing_session() as session:
        for version, status in (('5.0.0', 'archived'), ('5.1.0', 'archived'), ('5.2.0', 'published'), ('5.3.0', 'draft')):
            (tmp_path / f'{version}.tar.gz').write_bytes(b'x')
            rel = ModelRelease(version=version, status=status, filename='f', stored_name=f'{version}.tar.gz',
                               sha256='0' * 64, size_bytes=1, manifest_json='{}')
            session.add(rel)
            session.flush()
            ids[version] = rel.id
        session.add(TrainingJob(target_version='5.3.0', status='done', release_id=ids['5.3.0']))
        # Pi chua kip len 5.2.0, van dang chay 5.1.0
        session.add(DeviceOtaStatus(machine_user_id=machine_id, current_version='5.1.0', state='idle'))
        session.commit()

    assert client.delete(f'/api/model-releases/{ids["5.2.0"]}', headers=admin_hdrs).status_code == 409
    blocked = client.delete(f'/api/model-releases/{ids["5.1.0"]}', headers=admin_hdrs)
    assert blocked.status_code == 409 and 'đang chạy' in blocked.json()['detail']
    assert client.delete(f'/api/model-releases/{ids["5.0.0"]}', headers=admin_hdrs).status_code == 204
    assert client.delete(f'/api/model-releases/{ids["5.3.0"]}', headers=admin_hdrs).status_code == 204
    assert client.delete(f'/api/model-releases/{ids["5.3.0"]}', headers=admin_hdrs).status_code == 404

    left = {r['version'] for r in client.get('/api/model-releases', headers=admin_hdrs).json()}
    assert left == {'5.1.0', '5.2.0'}
    assert sorted(p.name for p in tmp_path.iterdir()) == ['5.1.0.tar.gz', '5.2.0.tar.gz']
    job = client.get('/api/training-jobs', headers=admin_hdrs).json()[0]
    assert job['release_id'] is None and job['release'] is None and job['status'] == 'done'

    # Nguoi khong phai admin khong xoa duoc
    op_hdrs = auth_headers(client, 'rel-del-op', 'operator')
    assert client.delete(f'/api/model-releases/{ids["5.1.0"]}', headers=op_hdrs).status_code == 403


def test_delete_blocked_while_pi_downloads_that_release(client, session_factory, tmp_path, monkeypatch):
    """Pi dang tai/kiem tra ban da luu tru (vd vua quay lai ban khac giua chung): chua cho xoa."""
    from app.config import get_settings
    from app.models import DeviceOtaStatus, ModelRelease

    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path)
    admin_hdrs = auth_headers(client, 'rel-dl-admin', 'admin')
    machine_id, _ = make_user(client, 'rel-dl-pi', 'machine')
    testing_session, _ = session_factory
    with testing_session() as session:
        (tmp_path / '6.1.0.tar.gz').write_bytes(b'x')
        rel = ModelRelease(version='6.1.0', status='archived', filename='f', stored_name='6.1.0.tar.gz',
                           sha256='0' * 64, size_bytes=1, manifest_json='{}')
        session.add(rel)
        status_row = DeviceOtaStatus(machine_user_id=machine_id, current_version='6.0.0',
                                     target_version='6.1.0', state='downloading')
        session.add(status_row)
        session.commit()
        rid = rel.id

    blocked = client.delete(f'/api/model-releases/{rid}', headers=admin_hdrs)
    assert blocked.status_code == 409 and 'đang tải' in blocked.json()['detail']

    with testing_session() as session:
        session.query(DeviceOtaStatus).update({'state': 'failed'})
        session.commit()
    assert client.delete(f'/api/model-releases/{rid}', headers=admin_hdrs).status_code == 204


def test_delete_still_succeeds_when_file_cannot_be_removed(client, session_factory, tmp_path, monkeypatch):
    from pathlib import Path as _Path

    from app.config import get_settings
    from app.models import ModelRelease

    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path)
    admin_hdrs = auth_headers(client, 'rel-unlink-admin', 'admin')
    testing_session, _ = session_factory
    with testing_session() as session:
        rel = ModelRelease(version='6.2.0', status='draft', filename='f', stored_name='6.2.0.tar.gz',
                           sha256='0' * 64, size_bytes=1, manifest_json='{}')
        session.add(rel)
        session.commit()
        rid = rel.id

    def deny(self, missing_ok=False):  # noqa: ARG001
        raise PermissionError('khong co quyen')

    monkeypatch.setattr(_Path, 'unlink', deny)
    assert client.delete(f'/api/model-releases/{rid}', headers=admin_hdrs).status_code == 204


def test_unknown_recognizer_value_does_not_break_job_list(client, session_factory):
    from app.models import TrainingJob

    admin_hdrs = auth_headers(client, 'rec-unknown-admin', 'admin')
    testing_session, _ = session_factory
    with testing_session() as session:
        session.add(TrainingJob(target_version='9.0.0', status='pending', recognizer='mo_hinh_la'))
        session.commit()
    response = client.get('/api/training-jobs', headers=admin_hdrs)
    assert response.status_code == 200 and response.json()[0]['recognizer'] == 'dinov2_small'
