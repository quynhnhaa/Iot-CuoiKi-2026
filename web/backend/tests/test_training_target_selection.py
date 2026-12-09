"""Chọn loại thuốc khi tạo yêu cầu train: job chỉ dùng các loại đã chọn."""
import io
import json
import zipfile

import pytest
from conftest import auth_headers, make_user
from test_training_jobs import FAKE_PNG, _make_bundle


@pytest.fixture
def env(client, tmp_path, monkeypatch):
    from app.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin = auth_headers(client, 'sel-admin', 'admin')
    _, key = make_user(client, 'sel-gpu', 'trainer')
    return {'admin': admin, 'worker': {'X-API-Key': key}}


def add_target(client, admin, code, label=None, images=2):
    data = {'code': code, 'name': f'Thuốc {code}'}
    if label is not None:
        data['recognition_label'] = label
    if images == 0:
        resp = client.post('/api/targets', headers=admin, json=data)
    else:
        files = [('images', (f'{code}-{i}.png', FAKE_PNG, 'image/png')) for i in range(images)]
        resp = client.post('/api/targets/with-images', headers=admin, data=data, files=files)
    assert resp.status_code == 201, resp.text
    return resp.json()['id']


def create_job(client, admin, version, target_ids='omit'):
    body = {'target_version': version}
    if target_ids != 'omit':
        body['target_ids'] = target_ids
    return client.post('/api/training-jobs', headers=admin, json=body)


def dataset_codes(client, claimed, worker):
    ds = client.get(claimed['dataset_url'], headers=worker)
    assert ds.status_code == 200
    with zipfile.ZipFile(io.BytesIO(ds.content)) as zf:
        manifest = json.loads(zf.read('dataset_manifest.json'))
    return sorted({entry['target_code'] for entry in manifest['images']})


def test_selected_targets_flow_through_claim_dataset_and_complete(client, env):
    a = add_target(client, env['admin'], 'A', 'lab_a')
    b = add_target(client, env['admin'], 'B')                 # nhãn trống -> dùng mã
    add_target(client, env['admin'], 'C', 'lab_c')            # không chọn

    created = create_job(client, env['admin'], '3.0.0', [b, a, a])   # trùng + lộn thứ tự
    assert created.status_code == 201, created.text
    assert created.json()['targets'] == [
        {'id': a, 'code': 'A', 'label': 'lab_a'},
        {'id': b, 'code': 'B', 'label': 'B'},
    ]

    claimed = client.post('/api/training-jobs/claim', headers=env['worker']).json()
    assert sorted(t['code'] for t in claimed['targets']) == ['A', 'B']
    assert dataset_codes(client, claimed, env['worker']) == ['A', 'B']

    # Gói chỉ có 2 nhãn đã chọn -> không bị đòi nhãn của C
    bundle = _make_bundle('3.0.0', supported_targets=['lab_a', 'B'])
    done = client.post(
        claimed['complete_url'], headers=env['worker'],
        files={'file': ('m.tar.gz', bundle, 'application/gzip')},
    )
    assert done.status_code == 200, done.text
    listed = client.get('/api/training-jobs', headers=env['admin']).json()[0]
    assert [t['code'] for t in listed['targets']] == ['A', 'B']


@pytest.mark.parametrize('case', ['unknown', 'no_images', 'one_label', 'same_label', 'empty'])
def test_invalid_selection_is_rejected(client, env, case):
    a = add_target(client, env['admin'], 'A', 'lab_a')
    a2 = add_target(client, env['admin'], 'A2', 'lab_a')       # cùng nhãn với A
    b = add_target(client, env['admin'], 'B', 'lab_b')
    empty = add_target(client, env['admin'], 'E', 'lab_e', images=0)
    ids = {
        'unknown': [a, b, 99999],
        'no_images': [a, b, empty],
        'one_label': [a],
        'same_label': [a, a2],
        'empty': [],
    }[case]
    resp = create_job(client, env['admin'], '3.1.0', ids)
    assert resp.status_code == 422, resp.text
    assert isinstance(resp.json()['detail'], str)
    assert client.get('/api/training-jobs', headers=env['admin']).json() == []


def test_too_many_ids_rejected(client, env):
    resp = create_job(client, env['admin'], '3.2.0', list(range(1, 502)))
    assert resp.status_code == 422


def test_without_target_ids_keeps_old_behavior(client, env):
    add_target(client, env['admin'], 'A', 'lab_a')
    add_target(client, env['admin'], 'B', 'lab_b')
    add_target(client, env['admin'], 'E', 'lab_e', images=0)
    created = create_job(client, env['admin'], '3.3.0')
    assert created.status_code == 201
    assert created.json()['targets'] is None
    claimed = client.post('/api/training-jobs/claim', headers=env['worker']).json()
    assert sorted(t['code'] for t in claimed['targets']) == ['A', 'B']
    assert dataset_codes(client, claimed, env['worker']) == ['A', 'B']


def test_target_losing_images_after_creation_is_skipped(client, env):
    from app.models import TargetImage

    a = add_target(client, env['admin'], 'A', 'lab_a')
    b = add_target(client, env['admin'], 'B', 'lab_b')
    c = add_target(client, env['admin'], 'C', 'lab_c')
    assert create_job(client, env['admin'], '3.4.0', [a, b, c]).status_code == 201
    session = client.session_factory()
    session.query(TargetImage).filter(TargetImage.target_id == c).delete()
    session.commit()
    session.close()

    claimed = client.post('/api/training-jobs/claim', headers=env['worker'])
    assert claimed.status_code == 200
    assert sorted(t['code'] for t in claimed.json()['targets']) == ['A', 'B']
    assert dataset_codes(client, claimed.json(), env['worker']) == ['A', 'B']


def test_corrupt_stored_selection_selects_nothing(client, env):
    from app.models import TrainingJob

    add_target(client, env['admin'], 'A', 'lab_a')
    add_target(client, env['admin'], 'B', 'lab_b')
    job_id = create_job(client, env['admin'], '3.5.0').json()['id']
    session = client.session_factory()
    session.get(TrainingJob, job_id).target_ids_json = '{"hong": 1}'
    session.commit()
    session.close()
    claimed = client.post('/api/training-jobs/claim', headers=env['worker']).json()
    assert claimed['targets'] == []
    assert dataset_codes(client, claimed, env['worker']) == []


def test_schema_upgrade_adds_column(tmp_path):
    from sqlalchemy import create_engine, inspect, text

    from app.schema_upgrade import ensure_added_columns

    engine = create_engine(f'sqlite:///{tmp_path / "old.db"}')
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE training_jobs (id INTEGER PRIMARY KEY)'))
    assert 'training_jobs.target_ids_json' in ensure_added_columns(engine)
    assert 'target_ids_json' in {c['name'] for c in inspect(engine).get_columns('training_jobs')}
