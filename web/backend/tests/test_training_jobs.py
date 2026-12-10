import hashlib
import io
import json
import tarfile
import zipfile
from uuid import uuid4

from conftest import auth_headers, make_user

FAKE_PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32


def _make_bundle(version: str, *, supported_targets: list[str] | None = None, notes: str | None = None) -> bytes:
    payload = f'trained-weights-{version}'.encode('utf-8')
    manifest = {
        **({'notes': notes} if notes is not None else {}),
        'schema_version': 1,
        'version': version,
        'supported_targets': supported_targets if supported_targets is not None else ['new_1'],
        'files': {'detector.stub': hashlib.sha256(payload).hexdigest()},
    }
    m_bytes = json.dumps(manifest).encode('utf-8')
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as archive:
        mi = tarfile.TarInfo('manifest.json')
        mi.size = len(m_bytes)
        archive.addfile(mi, io.BytesIO(m_bytes))
        wi = tarfile.TarInfo('detector.stub')
        wi.size = len(payload)
        archive.addfile(wi, io.BytesIO(payload))
    return buf.getvalue()


def test_training_job_end_to_end_with_trainer_role_and_ownership(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'train-admin', 'admin')
    _, pi_key = make_user(client, 'pi-field-1', 'machine')
    _, trainer1_key = make_user(client, 'gpu-worker-1', 'trainer')
    _, trainer2_key = make_user(client, 'gpu-worker-2', 'trainer')
    pi_hdrs = {'X-API-Key': pi_key}
    worker1_hdrs = {'X-API-Key': trainer1_key}
    worker2_hdrs = {'X-API-Key': trainer2_key}

    # Pi (machine) khong duoc goi training-jobs; trainer khong duoc goi device OTA
    assert client.post('/api/training-jobs/claim', headers=pi_hdrs).status_code == 403
    assert client.get('/api/device/model/latest', headers=worker1_hdrs).status_code == 403

    # Chua co anh mau -> tao job bi chan 409
    assert (
        client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '2.0.0'}).status_code
        == 409
    )

    # Admin tao mau chuan kem 2 anh mau
    up = client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-NEW', 'name': 'Viên mới', 'recognition_label': 'new_1'},
        files=[
            ('images', ('mat-truoc.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('mat-sau.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    assert up.status_code == 201

    # Admin tao yeu cau train v2.0.0
    created = client.post(
        '/api/training-jobs',
        headers=admin_hdrs,
        json={'target_version': '2.0.0', 'note': 'Train them MC-NEW'},
    )
    assert created.status_code == 201
    job = created.json()
    assert job['status'] == 'pending'

    # Trainer 1 claim job
    claim = client.post('/api/training-jobs/claim', headers=worker1_hdrs)
    assert claim.status_code == 200
    claimed = claim.json()
    assert claimed['id'] == job['id']
    assert claimed['target_version'] == '2.0.0'
    assert claimed['targets'][0]['code'] == 'MC-NEW'
    assert claimed['targets'][0]['image_count'] == 2

    # Claim tiep khi khong con pending -> 204
    assert client.post('/api/training-jobs/claim', headers=worker2_hdrs).status_code == 204

    # Trainer 2 khong phai chu job -> 403 o ca dataset, complete, fail
    assert client.get(claimed['dataset_url'], headers=worker2_hdrs).status_code == 403
    assert client.post(claimed['fail_url'], headers=worker2_hdrs, json={'log': 'phá'}).status_code == 403

    # Trainer 1 tai dataset.zip
    ds = client.get(claimed['dataset_url'], headers=worker1_hdrs)
    assert ds.status_code == 200
    with zipfile.ZipFile(io.BytesIO(ds.content), 'r') as zf:
        names = zf.namelist()
        assert 'dataset_manifest.json' in names
        manifest = json.loads(zf.read('dataset_manifest.json').decode('utf-8'))
        assert len(manifest['images']) == 2

    # Goi model thieu nhan recognition_label cua job (vd worker quen cap nhat --class-order
    # hoac gui target.code thay vi recognition_label) -> server chan ngay 422, giu job RUNNING
    for bad_targets in (['64', '91'], ['MC-NEW']):
        bad_bundle = _make_bundle('2.0.0', supported_targets=bad_targets)
        rejected = client.post(
            claimed['complete_url'],
            headers=worker1_hdrs,
            data={'log': 'Goi thieu lop moi'},
            files={'file': ('pill-model-v2.0.0.tar.gz', bad_bundle, 'application/gzip')},
        )
        assert rejected.status_code == 422
        assert 'new_1' in rejected.json()['detail']
    if (tmp_path / 'releases').exists():
        assert list((tmp_path / 'releases').iterdir()) == []

    # Neu admin them mau thuoc khac SAU khi job da duoc claim (started_at), job hien tai khong bi bat oan
    import time

    time.sleep(0.02)
    up_later = client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-LATER', 'name': 'Viên thêm sau', 'recognition_label': 'later_2'},
        files=[
            ('images', ('sau-1.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('sau-2.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    assert up_later.status_code == 201

    # Trainer 1 gui goi .tar.gz hoan thanh (co du new_1) -> tu tao ModelRelease draft
    bundle = _make_bundle('2.0.0', supported_targets=['64', '91', 'new_1'])
    done = client.post(
        claimed['complete_url'],
        headers=worker1_hdrs,
        data={'log': 'Train xong tren RTX 3060'},
        files={'file': ('pill-model-v2.0.0.tar.gz', bundle, 'application/gzip')},
    )
    assert done.status_code == 200
    done_job = done.json()
    assert done_job['status'] == 'done'
    assert done_job['release_id'] is not None

    # Job da done -> khong duoc tai lai dataset hoac ghi de fail (409)
    assert client.get(claimed['dataset_url'], headers=worker1_hdrs).status_code == 409
    assert client.post(claimed['fail_url'], headers=worker1_hdrs, json={'log': 'ghi de'}).status_code == 409

    releases = client.get('/api/model-releases', headers=admin_hdrs).json()
    assert len(releases) == 1
    assert releases[0]['version'] == '2.0.0'
    assert releases[0]['status'] == 'draft'
    assert releases[0]['uploaded_by_username'] == 'gpu-worker-1'


def test_training_job_prevents_duplicate_active_version_and_supports_admin_cancel(
    client, tmp_path, monkeypatch
):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'train-admin-2', 'admin')
    _, trainer_key = make_user(client, 'gpu-worker-cancel', 'trainer')
    _, other_trainer_key = make_user(client, 'gpu-worker-other', 'trainer')
    worker_hdrs = {'X-API-Key': trainer_key}
    other_worker_hdrs = {'X-API-Key': other_trainer_key}

    up = client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-DUP', 'name': 'Viên test'},
        files=[
            ('images', ('a.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('b.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    assert up.status_code == 201

    job1 = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '2.1.0'})
    assert job1.status_code == 201
    job1_id = job1.json()['id']

    # Tao trung job dang pending cho cung phien ban -> 409
    dup_pending = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '2.1.0'})
    assert dup_pending.status_code == 409

    # Claim -> dang running, tao trung van bi chan 409; claim tra kem status_url de worker poll lenh huy
    claim = client.post('/api/training-jobs/claim', headers=worker_hdrs)
    assert claim.status_code == 200
    status_url = claim.json()['status_url']
    assert status_url == f'/api/training-jobs/{job1_id}/status'
    assert client.get(status_url).status_code == 401
    assert client.get(status_url, headers=admin_hdrs).status_code == 403
    assert client.get(status_url, headers=other_worker_hdrs).status_code == 403
    st_running = client.get(status_url, headers=worker_hdrs)
    assert st_running.status_code == 200
    assert st_running.json() == {'id': job1_id, 'status': 'running'}
    jobs_while_running = client.get('/api/training-jobs', headers=admin_hdrs).json()
    assert jobs_while_running[0]['last_seen_at'] is not None

    dup_running = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '2.1.0'})
    assert dup_running.status_code == 409

    # Trainer khong duoc goi endpoint cancel cua admin -> 403
    assert client.post(f'/api/training-jobs/{job1_id}/cancel', headers=worker_hdrs).status_code == 403

    # Gia lap worker da ghi log dang chay truoc khi admin huy
    from app.models import TrainingJob

    with client.session_factory() as session:
        row = session.get(TrainingJob, job1_id)
        assert row is not None
        row.log = 'Epoch 5/20: macro_f1=0.91'
        session.commit()

    # Admin huy job RUNNING -> chuyen sang CANCELLED (tach biet FAILED) va worker doc duoc 'cancelled' qua status_url
    cancelled = client.post(f'/api/training-jobs/{job1_id}/cancel', headers=admin_hdrs)
    assert cancelled.status_code == 200
    assert cancelled.json()['status'] == 'cancelled'
    assert 'Epoch 5/20: macro_f1=0.91' in (cancelled.json()['log'] or '')
    assert 'Đã hủy bởi quản trị viên' in (cancelled.json()['log'] or '')

    st_cancelled = client.get(status_url, headers=worker_hdrs)
    assert st_cancelled.status_code == 200
    assert st_cancelled.json() == {'id': job1_id, 'status': 'cancelled'}

    bundle = _make_bundle('2.1.0')
    late_complete = client.post(
        f'/api/training-jobs/{job1_id}/complete',
        headers=worker_hdrs,
        files={'file': ('pill-model-v2.1.0.tar.gz', bundle, 'application/gzip')},
    )
    assert late_complete.status_code == 409

    # Sau khi job cu da cancelled, admin co the tao lai job moi cho cung phien ban 2.1.0
    job2 = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '2.1.0'})
    assert job2.status_code == 201


def test_training_job_status_heartbeat_cursor_pagination_and_log_preview(client, tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    import inspect as py_inspect

    from app.api import training_jobs as tj_api
    from app.config import get_settings
    from app.models import TrainingJob

    # list_training_jobs chi dung 1 co che phan trang con tro (limit + before_id), khong nhan ca offset gay nham lan
    sig_params = set(py_inspect.signature(tj_api.list_training_jobs).parameters)
    assert 'before_id' in sig_params
    assert 'offset' not in sig_params

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'train-admin-hb', 'admin')
    _, trainer_key = make_user(client, 'gpu-worker-hb', 'trainer')
    worker_hdrs = {'X-API-Key': trainer_key}

    assert (
        client.post(
            '/api/targets/with-images',
            headers=admin_hdrs,
            data={'code': 'MC-HB', 'name': 'Viên HB'},
            files=[
                ('images', ('a.png', FAKE_PNG + uuid4().bytes, 'image/png')),
                ('images', ('b.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ],
        ).status_code
        == 201
    )

    j1 = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.1'}).json()
    claimed = client.post('/api/training-jobs/claim', headers=worker_hdrs).json()
    assert claimed['id'] == j1['id']

    # Gia lap last_seen_at cu (cach day 10 phut) -> worker goi GET /status PHAI cap nhat last_seen_at moi hon!
    old_seen = datetime.now(timezone.utc) - timedelta(minutes=10)
    with client.session_factory() as session:
        row = session.get(TrainingJob, j1['id'])
        assert row is not None
        row.last_seen_at = old_seen
        session.commit()

    hb_res = client.get(claimed['status_url'], headers=worker_hdrs)
    assert hb_res.status_code == 200
    assert hb_res.json() == {'id': j1['id'], 'status': 'running'}

    after_hb = client.get(f'/api/training-jobs/{j1["id"]}', headers=admin_hdrs)
    assert after_hb.status_code == 200
    updated_seen = datetime.fromisoformat(after_hb.json()['last_seen_at'].replace('Z', '+00:00'))
    assert updated_seen > old_seen + timedelta(minutes=5)

    # Bao loi voi log dai -> danh sach GET /api/training-jobs chi tra preview ngan (giu phan duoi),
    # con GET /api/training-jobs/{id} tra day du log de xem chi tiet!
    full_log = ('Epoch progress line\n' * 120) + 'RuntimeError: CUDA_OOM_FINAL_LINE'
    assert client.post(claimed['fail_url'], headers=worker_hdrs, json={'log': full_log}).status_code == 200

    j2 = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.2'}).json()
    j3 = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.3'}).json()

    page1 = client.get('/api/training-jobs?limit=2', headers=admin_hdrs).json()
    assert [item['id'] for item in page1] == [j3['id'], j2['id']]
    assert page1[0]['log_truncated'] is False

    # Tao them job moi j4 chen giua khi admin dang phan trang -> before_id van tra dung j1 khong bi lap j2!
    j4 = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.4'}).json()
    assert j4['id'] > j3['id']

    page2 = client.get(f'/api/training-jobs?limit=2&before_id={page1[-1]["id"]}', headers=admin_hdrs).json()
    assert [item['id'] for item in page2] == [j1['id']]
    assert page2[0]['log_truncated'] is True
    assert len(page2[0]['log']) < len(full_log)
    assert page2[0]['log'].endswith('RuntimeError: CUDA_OOM_FINAL_LINE')

    detail = client.get(f'/api/training-jobs/{j1["id"]}', headers=admin_hdrs).json()
    assert detail['log_truncated'] is False
    assert detail['log'] == full_log


def test_migration_006_creates_and_upgrades_last_seen_at_without_lifespan_alter(tmp_path):
    import importlib.util
    from pathlib import Path

    from sqlalchemy import create_engine, inspect, text

    import app.main as main_mod

    # Khong chay ALTER TABLE trong lifespan cua FastAPI (tranh race condition khi chay nhieu worker uvicorn)
    assert not hasattr(main_mod, 'ensure_schema_upgrades')

    mig_path = (
        Path(__file__).resolve().parents[1]
        / 'migrations'
        / '006_create_ota_and_training_tables.py'
    )
    spec = importlib.util.spec_from_file_location('mig_006_mod', mig_path)
    assert spec and spec.loader
    mig_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mig_mod)

    # 1. CSDL moi tinh chua co bang training_jobs -> migration 006 tao day du cot last_seen_at
    fresh_engine = create_engine(f'sqlite:///{tmp_path / "fresh_006.db"}')
    try:
        with fresh_engine.begin() as conn:
            conn.execute(text('CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(64))'))
        mig_mod.run_migration(fresh_engine)
        cols_fresh = {c['name'] for c in inspect(fresh_engine).get_columns('training_jobs')}
        assert 'last_seen_at' in cols_fresh
    finally:
        fresh_engine.dispose()

    # 2. CSDL da tao bang training_jobs tu ban nhap truoc (thieu last_seen_at) -> migration 006 bo sung idempotent
    legacy_engine = create_engine(f'sqlite:///{tmp_path / "legacy_006.db"}')
    try:
        with legacy_engine.begin() as conn:
            conn.execute(text('CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(64))'))
            conn.execute(
                text(
                    'CREATE TABLE training_jobs ('
                    'id INTEGER PRIMARY KEY, target_version VARCHAR(64) NOT NULL, '
                    'status VARCHAR(16) NOT NULL DEFAULT \'pending\', created_at DATETIME NOT NULL)'
                )
            )
        mig_mod.run_migration(legacy_engine)
        mig_mod.run_migration(legacy_engine)
        cols_legacy = {c['name'] for c in inspect(legacy_engine).get_columns('training_jobs')}
        assert 'last_seen_at' in cols_legacy
    finally:
        legacy_engine.dispose()

    # 3. Migration 006 chi ho tro SQLite (khong chua nhanh PostgreSQL nua voi voi DATETIME sai kieu)
    class _FakeDialect:
        name = 'postgresql'

    class _FakeNonSqliteEngine:
        dialect = _FakeDialect()

    try:
        mig_mod.run_migration(_FakeNonSqliteEngine())
        raise AssertionError('Expected RuntimeError for non-SQLite dialect in migration 006')
    except RuntimeError as error:
        assert 'sqlite' in str(error).lower()


def test_version_of_deleted_release_cannot_be_reused(client, tmp_path, monkeypatch):
    """OTA chi so so phien ban: xoa goi v3.0.0 roi tao lai v3.0.0 se lam Pi dang chay ban cu bo qua ban moi."""
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')

    admin_hdrs = auth_headers(client, 'reuse-admin', 'admin')
    _, trainer_key = make_user(client, 'gpu-worker-reuse', 'trainer')
    worker_hdrs = {'X-API-Key': trainer_key}
    up = client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-REUSE', 'name': 'Viên test', 'recognition_label': 'new_1'},
        files=[
            ('images', ('a.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('b.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    assert up.status_code == 201

    job = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.0'})
    assert job.status_code == 201
    claimed = client.post('/api/training-jobs/claim', headers=worker_hdrs).json()
    done = client.post(
        claimed['complete_url'],
        headers=worker_hdrs,
        data={'log': 'xong'},
        files={'file': ('pill-model-v3.0.0.tar.gz', _make_bundle('3.0.0'), 'application/gzip')},
    )
    assert done.status_code == 200
    release_id = done.json()['release_id']

    # Goi con: trung danh sach phat hanh
    again = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.0'})
    assert again.status_code == 409

    # Xoa goi: so 3.0.0 van bi chan, ca khi tao yeu cau train lan tai goi len tay
    assert client.delete(f'/api/model-releases/{release_id}', headers=admin_hdrs).status_code == 204
    reuse = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.0'})
    assert reuse.status_code == 409
    assert 'đã từng được train' in reuse.json()['detail']
    manual = client.post(
        '/api/model-releases',
        headers=admin_hdrs,
        files={'file': ('model-v3.0.0.tar.gz', _make_bundle('3.0.0'), 'application/gzip')},
    )
    assert manual.status_code == 409
    assert not list((tmp_path / 'releases').glob('*.tar.gz'))       # khong de lai tep tam

    # So moi thi duoc
    fresh = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '3.0.1'})
    assert fresh.status_code == 201


def test_failed_or_cancelled_job_version_can_be_reused(client, tmp_path, monkeypatch):
    """Job loi / bi huy khong tao goi nao -> duoc dung lai so phien ban."""
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'reuse-admin-2', 'admin')
    client.post(
        '/api/targets/with-images',
        headers=admin_hdrs,
        data={'code': 'MC-REUSE2', 'name': 'Viên test', 'recognition_label': 'new_1'},
        files=[
            ('images', ('a.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('b.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    job = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '4.0.0'}).json()
    assert client.post(f'/api/training-jobs/{job["id"]}/cancel', headers=admin_hdrs).status_code == 200
    again = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '4.0.0'})
    assert again.status_code == 201


def test_release_from_job_without_note_does_not_use_training_log_as_changelog(client, tmp_path, monkeypatch):
    """Worker nhet ca nhat ky train vao manifest.notes khi job khong co ghi chu; ghi chu phien ban khong duoc la nhat ky."""
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin_hdrs = auth_headers(client, 'note-admin', 'admin')
    _, trainer_key = make_user(client, 'note-worker', 'trainer')
    worker_hdrs = {'X-API-Key': trainer_key}
    client.post(
        '/api/targets/with-images', headers=admin_hdrs,
        data={'code': 'MC-N', 'name': 'Viên', 'recognition_label': 'new_1'},
        files=[('images', (f'{i}.png', FAKE_PNG + uuid4().bytes, 'image/png')) for i in range(2)],
    )
    job = client.post('/api/training-jobs', headers=admin_hdrs, json={'target_version': '4.0.0'}).json()
    claimed = client.post('/api/training-jobs/claim', headers=worker_hdrs).json()
    log = '[TRAIN] job=1 version=4.0.0 ...\n[TRAIN] epoch 1/6 loss=0.2'
    done = client.post(
        claimed['complete_url'], headers=worker_hdrs, data={'log': log},
        files={'file': ('pill-model-v4.0.0.tar.gz', _make_bundle('4.0.0', notes=log), 'application/gzip')},
    )
    assert done.status_code == 200, done.text
    release = client.get('/api/model-releases', headers=admin_hdrs).json()[0]
    assert release['changelog'] == f'Tạo từ yêu cầu train #{job["id"]}'
