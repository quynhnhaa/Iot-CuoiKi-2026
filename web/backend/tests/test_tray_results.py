"""Kiem thu API snapshot dem theo khay tu AI."""
import pytest

from conftest import auth_headers

from app.models import Role


@pytest.fixture
def roles(client):
    return {
        'admin': auth_headers(client, 'quan-tri-khay', Role.ADMIN),
        'operator': auth_headers(client, 'van-hanh-khay', Role.OPERATOR),
    }


def running_batch(client, roles):
    target = client.post(
        '/api/targets',
        json={'code': 'THUOC-A', 'name': 'Thuoc A', 'recognition_label': 'drug_a'},
        headers=roles['admin'],
    ).json()
    batch = client.post('/api/batches', json={'target_id': target['id']}, headers=roles['operator']).json()
    client.patch(
        f'/api/batches/{batch["id"]}/status', json={'status': 'running'}, headers=roles['operator']
    )
    return batch


def test_tray_result_is_replaced_instead_of_accumulated(client, roles):
    batch = running_batch(client, roles)
    url = f'/api/batches/{batch["id"]}/tray-results/1'

    first = client.put(url, json={'counts': [{'label': 'drug_a', 'count': 2}]}, headers=roles['operator'])
    assert first.status_code == 200
    assert first.json()['counts'] == [{'label': 'drug_a', 'count': 2}]

    replacement = client.put(
        url,
        json={'counts': [{'label': 'drug_a', 'count': 3}, {'label': 'broken', 'count': 1}]},
        headers=roles['operator'],
    )
    assert replacement.status_code == 200

    results = client.get(f'/api/batches/{batch["id"]}/tray-results', headers=roles['operator'])
    assert results.status_code == 200
    body = results.json()
    assert len(body) == 1
    assert body[0]['tray_number'] == 1
    assert body[0]['counts'] == [{'label': 'drug_a', 'count': 3}, {'label': 'broken', 'count': 1}]
    assert body[0]['image_path'] is None


def test_tray_result_requires_a_running_batch(client, roles):
    target = client.post(
        '/api/targets', json={'code': 'T', 'name': 'T'}, headers=roles['admin']
    ).json()
    batch = client.post('/api/batches', json={'target_id': target['id']}, headers=roles['operator']).json()
    response = client.put(
        f'/api/batches/{batch["id"]}/tray-results/4',
        json={'counts': [{'label': 'drug_a', 'count': 1}]},
        headers=roles['operator'],
    )
    assert response.status_code == 422


def test_empty_tray_is_stored_as_zero_pills(client, roles):
    """Danh sach rong = may da dem, khay khong co vien nao (khac voi chua gui)."""
    batch = running_batch(client, roles)
    url = f'/api/batches/{batch["id"]}/tray-results/2'
    response = client.put(url, json={'counts': []}, headers=roles['operator'])
    assert response.status_code == 200
    assert response.json()['counts'] == []
    body = client.get(f'/api/batches/{batch["id"]}/tray-results', headers=roles['operator']).json()
    assert [(item['tray_number'], item['counts']) for item in body] == [(2, [])]


def test_empty_tray_can_be_replaced_by_real_count(client, roles):
    batch = running_batch(client, roles)
    url = f'/api/batches/{batch["id"]}/tray-results/1'
    client.put(url, json={'counts': []}, headers=roles['operator'])
    client.put(url, json={'counts': [{'label': 'drug_a', 'count': 4}]}, headers=roles['operator'])
    body = client.get(f'/api/batches/{batch["id"]}/tray-results', headers=roles['operator']).json()
    assert body[0]['counts'] == [{'label': 'drug_a', 'count': 4}]


def test_zero_count_label_still_rejected(client, roles):
    batch = running_batch(client, roles)
    response = client.put(
        f'/api/batches/{batch["id"]}/tray-results/1',
        json={'counts': [{'label': 'drug_a', 'count': 0}]},
        headers=roles['operator'],
    )
    assert response.status_code == 422


def test_counts_field_still_required(client, roles):
    batch = running_batch(client, roles)
    response = client.put(
        f'/api/batches/{batch["id"]}/tray-results/1', json={}, headers=roles['operator']
    )
    assert response.status_code == 422


# --- Anh chot khay -------------------------------------------------------------

JPEG = b'\xff\xd8\xff\xe0' + b'anh-gia' * 10
PNG = b'\x89PNG\r\n\x1a\n' + b'anh-gia' * 10


@pytest.fixture
def image_dir(tmp_path):
    from app.config import get_settings

    settings = get_settings()
    previous = settings.tray_images_dir
    settings.tray_images_dir = tmp_path
    yield tmp_path
    settings.tray_images_dir = previous


def put_image(client, batch_id, tray, body, headers, content_type='image/jpeg'):
    return client.put(
        f'/api/batches/{batch_id}/tray-results/{tray}/image',
        content=body,
        headers={**headers, 'Content-Type': content_type},
    )


def test_machine_uploads_image_after_counts_and_reader_can_view(client, roles, image_dir):
    from conftest import make_user

    _, key = make_user(client, 'may-dem', Role.MACHINE)
    machine = {'X-API-Key': key}
    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=machine)

    response = put_image(client, batch['id'], 1, JPEG, machine)
    assert response.status_code == 200
    url = f'/api/batches/{batch["id"]}/tray-results/1/image'
    assert response.json()['image_path'] == url
    assert (image_dir / str(batch['id']) / 'tray1.jpg').read_bytes() == JPEG

    image = client.get(url, headers=roles['operator'])
    assert image.status_code == 200
    assert image.content == JPEG
    assert image.headers['content-type'] == 'image/jpeg'
    # Tai khoan may chi ghi, khong xem duoc anh; chua dang nhap cung khong.
    assert client.get(url, headers=machine).status_code == 403
    assert client.get(url).status_code == 401


def test_resending_counts_keeps_image(client, roles, image_dir):
    batch = running_batch(client, roles)
    counts_url = f'/api/batches/{batch["id"]}/tray-results/2'
    client.put(counts_url, json={'counts': []}, headers=roles['operator'])
    put_image(client, batch['id'], 2, JPEG, roles['operator'])
    again = client.put(counts_url, json={'counts': [{'label': 'drug_a', 'count': 1}]}, headers=roles['operator'])
    assert again.json()['image_path'] == f'/api/batches/{batch["id"]}/tray-results/2/image'


def test_new_image_replaces_old_even_with_other_format(client, roles, image_dir):
    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=roles['operator'])
    put_image(client, batch['id'], 1, JPEG, roles['operator'])
    assert put_image(client, batch['id'], 1, PNG, roles['operator'], 'image/png').status_code == 200
    folder = image_dir / str(batch['id'])
    assert sorted(p.name for p in folder.iterdir()) == ['tray1.png']
    image = client.get(f'/api/batches/{batch["id"]}/tray-results/1/image', headers=roles['operator'])
    assert image.content == PNG


def test_image_needs_counts_first(client, roles, image_dir):
    batch = running_batch(client, roles)
    assert put_image(client, batch['id'], 1, JPEG, roles['operator']).status_code == 404


def test_image_rejects_wrong_type_and_fake_content(client, roles, image_dir):
    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=roles['operator'])
    assert put_image(client, batch['id'], 1, b'GIF89a...', roles['operator'], 'image/gif').status_code == 415
    assert put_image(client, batch['id'], 1, b'khong-phai-anh', roles['operator']).status_code == 422
    assert put_image(client, batch['id'], 4, JPEG, roles['operator']).status_code == 422


def test_image_too_large_rejected(client, roles, image_dir):
    from app.config import get_settings

    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=roles['operator'])
    settings = get_settings()
    previous = settings.max_tray_image_bytes
    settings.max_tray_image_bytes = 20
    try:
        assert put_image(client, batch['id'], 1, JPEG, roles['operator']).status_code == 413
    finally:
        settings.max_tray_image_bytes = previous


def test_image_accepted_after_batch_done(client, roles, image_dir):
    """Anh gui loi luc chay -> gui bo sung sau khi me tu ket thuc van duoc."""
    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=roles['operator'])
    client.patch(f'/api/batches/{batch["id"]}/status', json={'status': 'done'}, headers=roles['operator'])
    assert put_image(client, batch['id'], 1, JPEG, roles['operator']).status_code == 200


def test_image_rejected_when_batch_aborted(client, roles, image_dir):
    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=roles['operator'])
    client.patch(f'/api/batches/{batch["id"]}/status', json={'status': 'aborted'}, headers=roles['operator'])
    assert put_image(client, batch['id'], 1, JPEG, roles['operator']).status_code == 409


def test_missing_image_is_404(client, roles, image_dir):
    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=roles['operator'])
    response = client.get(f'/api/batches/{batch["id"]}/tray-results/1/image', headers=roles['operator'])
    assert response.status_code == 404


def test_tray_result_stores_each_pill_with_its_box(client, roles):
    batch = running_batch(client, roles)
    url = f'/api/batches/{batch["id"]}/tray-results/1'
    pill = {'id': 1, 'label': 'drug_a', 'confidence': 0.98, 'defect': 'NORMAL', 'p_defect': 0.01,
            'bbox': [0.1, 0.2, 0.3, 0.25]}
    response = client.put(
        url, json={'counts': [{'label': 'drug_a', 'count': 1}], 'objects': [pill]}, headers=roles['operator']
    )
    assert response.status_code == 200
    assert response.json()['objects'] == [{**pill, 'verdict': 'correct'}]

    # May cu khong gui tung vien: snapshot moi khong con tung vien cu.
    client.put(url, json={'counts': [{'label': 'drug_a', 'count': 2}]}, headers=roles['operator'])
    body = client.get(f'/api/batches/{batch["id"]}/tray-results', headers=roles['operator']).json()
    assert body[0]['objects'] is None


@pytest.mark.parametrize('bbox', [[0.8, 0.1, 0.3, 0.2], [-0.1, 0.1, 0.2, 0.2], [0.1, 0.1, 0, 0.2], [0.1, 0.2, 0.3]])
def test_bad_box_is_dropped_without_losing_the_tray_counts(client, roles, bbox):
    batch = running_batch(client, roles)
    response = client.put(
        f'/api/batches/{batch["id"]}/tray-results/1',
        json={'counts': [{'label': 'drug_a', 'count': 1}],
              'objects': [{'id': 1, 'label': 'drug_a', 'bbox': bbox}, 'rac', {'id': 0}]},
        headers=roles['operator'],
    )
    assert response.status_code == 200
    body = response.json()
    assert body['counts'] == [{'label': 'drug_a', 'count': 1}]
    assert body['objects'] == [{'id': 1, 'label': 'drug_a', 'confidence': None, 'defect': None,
                                'p_defect': None, 'bbox': None, 'verdict': 'correct'}]


def test_old_database_gets_the_new_columns_and_verdicts(tmp_path):
    """DB tao truoc khi co objects_json / correct / wrong / broken: khoi dong thi them cot va tinh bu."""
    from sqlalchemy import create_engine, inspect, text

    from app.models import Base
    from app.schema_upgrade import ensure_added_columns

    engine = create_engine(f'sqlite:///{tmp_path / "old.db"}')
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text('DROP TABLE tray_results'))
        connection.execute(text(
            'CREATE TABLE tray_results (id INTEGER PRIMARY KEY, batch_id INTEGER, tray_number INTEGER, '
            'counts_json TEXT, image_path VARCHAR(512), created_at DATETIME, updated_at DATETIME)'))
        connection.execute(text("INSERT INTO targets (id, code, name, recognition_label, created_at) "
                                "VALUES (1, 'A', 'Thuoc A', 'drug_a', '2026-12-01')"))
        connection.execute(text("INSERT INTO batches (id, target_id, status, created_at) "
                                "VALUES (1, 1, 'done', '2026-12-01')"))
        connection.execute(text("INSERT INTO tray_results (batch_id, tray_number, counts_json, created_at, updated_at) "
                                "VALUES (1, 1, '[{\"label\": \"drug_a\", \"count\": 2}, "
                                "{\"label\": \"x\", \"count\": 1}]', '2026-12-01', '2026-12-01')"))

    added = ensure_added_columns(engine)

    assert set(added) == {'tray_results.objects_json', 'tray_results.correct', 'tray_results.wrong',
                          'tray_results.broken'}
    assert {'objects_json', 'correct', 'wrong', 'broken'} <= {c['name'] for c in inspect(engine).get_columns('tray_results')}
    with engine.connect() as connection:
        assert connection.execute(text('SELECT correct, wrong, broken FROM tray_results')).one() == (2, 1, 0)
    assert ensure_added_columns(engine) == []


def test_backend_stores_the_verdict_of_each_tray_and_pill(client, roles):
    batch = running_batch(client, roles)  # mau: recognition_label 'drug_a'
    response = client.put(
        f'/api/batches/{batch["id"]}/tray-results/1',
        json={'counts': [{'label': 'Drug_A', 'count': 2}, {'label': 'other', 'count': 1}, {'label': 'broken', 'count': 1}],
              'objects': [{'id': 1, 'label': 'drug_a'}, {'id': 2, 'label': 'other'},
                          {'id': 3, 'label': 'drug_a', 'defect': 'DEFECTIVE'}]},
        headers=roles['operator'],
    )
    body = response.json()
    assert (body['correct'], body['wrong'], body['broken']) == (2, 1, 1)
    assert [pill['verdict'] for pill in body['objects']] == ['correct', 'wrong', 'broken']


def test_old_database_gets_verdicts_backfilled(client, roles):
    from sqlalchemy import text

    from app.db import engine
    from app.schema_upgrade import backfill_tray_verdicts

    batch = running_batch(client, roles)
    client.put(f'/api/batches/{batch["id"]}/tray-results/1',
               json={'counts': [{'label': 'drug_a', 'count': 2}]}, headers=roles['operator'])
    with engine.begin() as connection:
        connection.execute(text('UPDATE tray_results SET correct = 0, wrong = 0, broken = 0'))
    assert backfill_tray_verdicts(engine) >= 1
    body = client.get(f'/api/batches/{batch["id"]}/tray-results', headers=roles['operator']).json()
    assert body[0]['correct'] == 2
