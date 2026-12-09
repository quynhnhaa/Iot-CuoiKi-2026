"""Thông báo trong ứng dụng: ai thấy gì, và sự kiện nào sinh ra thông báo."""
from uuid import uuid4
from datetime import datetime, timedelta, timezone

import httpx
import pytest
from conftest import auth_headers, make_user

from app.config import get_settings
from app.models import Notification, NotificationLevel, Role
from app.services import machine
from app.services.notifications import notify

FAKE_PNG = b'\x89PNG\r\n\x1a\n' + b'\x00' * 32


def _push(client, **kwargs):
    session = client.session_factory()
    try:
        item = notify(session, kind='test', title='Tiêu đề', message='Nội dung', **kwargs)
        session.commit()
        return item.id
    finally:
        session.close()


def _inbox(client, headers, **params):
    response = client.get('/api/notifications', headers=headers, params=params)
    assert response.status_code == 200
    return response.json()


def _kinds(client, headers):
    return [item['kind'] for item in _inbox(client, headers)['items']]


# --- Ai thấy gì ---------------------------------------------------------------


def test_broadcast_reaches_everyone_and_role_broadcast_only_that_role(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    viewer = auth_headers(client, 'nguoi-xem', Role.VIEWER)

    everyone = _push(client)
    admins_only = _push(client, audience_role=Role.ADMIN)

    assert [item['id'] for item in _inbox(client, admin)['items']] == [admins_only, everyone]
    assert [item['id'] for item in _inbox(client, viewer)['items']] == [everyone]


def test_targeted_notification_is_private(client):
    admin_id, _ = make_user(client, 'quan-tri', Role.ADMIN)
    make_user(client, 'quan-tri-khac', Role.ADMIN)
    from conftest import enrol_and_login

    admin = enrol_and_login(client, 'quan-tri')['headers']
    other = enrol_and_login(client, 'quan-tri-khac')['headers']

    target = _push(client, recipient_id=admin_id)

    assert [item['id'] for item in _inbox(client, admin)['items']] == [target]
    assert _inbox(client, other)['items'] == []
    # Người khác không đánh dấu đã đọc hộ được, và không dò ra được id nào có thật.
    assert client.post(f'/api/notifications/{target}/read', headers=other).status_code == 404


def test_broadcast_from_before_the_account_existed_is_hidden(client):
    old = _push(client)
    # Lùi hẳn mốc thời gian: đồng hồ Windows có độ phân giải thô, hai dòng tạo
    # sát nhau có thể trùng mốc đến từng micro giây.
    session = client.session_factory()
    session.get(Notification, old).created_at = datetime.now(timezone.utc) - timedelta(hours=1)
    session.commit()
    session.close()
    newcomer = auth_headers(client, 'nguoi-moi', Role.OPERATOR)
    fresh = _push(client)

    ids = [item['id'] for item in _inbox(client, newcomer)['items']]
    assert fresh in ids and old not in ids


def test_read_state_is_per_user(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    viewer = auth_headers(client, 'nguoi-xem', Role.VIEWER)
    first, second = _push(client), _push(client)

    assert _inbox(client, admin)['unread_count'] == 2
    assert client.post(f'/api/notifications/{first}/read', headers=admin).status_code == 204
    # Đánh dấu hai lần không lỗi.
    assert client.post(f'/api/notifications/{first}/read', headers=admin).status_code == 204

    inbox = _inbox(client, admin)
    assert inbox['unread_count'] == 1
    assert {item['id']: item['is_read'] for item in inbox['items']} == {first: True, second: False}
    # Người khác đọc là chuyện của người khác.
    assert _inbox(client, viewer)['unread_count'] == 2

    assert client.post('/api/notifications/read-all', headers=viewer).status_code == 204
    assert _inbox(client, viewer)['unread_count'] == 0
    assert _inbox(client, admin)['unread_count'] == 1


def test_after_id_returns_only_newer_items(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    first = _push(client)
    second = _push(client, level=NotificationLevel.ERROR)

    newer = _inbox(client, admin, after_id=first)
    assert [item['id'] for item in newer['items']] == [second]
    assert newer['items'][0]['level'] == 'error'
    # Số chưa đọc luôn là của cả hộp thư, không chỉ của phần vừa hỏi.
    assert newer['unread_count'] == 2
    assert _inbox(client, admin, after_id=second)['items'] == []


def test_machine_and_anonymous_cannot_read_notifications(client):
    _, api_key = make_user(client, 'pi-1', Role.MACHINE)
    assert client.get('/api/notifications').status_code == 401
    assert client.get('/api/notifications', headers={'X-API-Key': api_key}).status_code == 403


def test_created_at_carries_a_timezone(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    _push(client)
    stamp = _inbox(client, admin)['items'][0]['created_at']
    assert stamp.endswith('Z') or stamp.endswith('+00:00')


# --- Sự kiện train ------------------------------------------------------------


@pytest.fixture
def training(client, tmp_path, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, 'target_images_dir', tmp_path / 'target-images')
    monkeypatch.setattr(settings, 'model_releases_dir', tmp_path / 'releases')
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    other_admin = auth_headers(client, 'quan-tri-khac', Role.ADMIN)
    viewer = auth_headers(client, 'nguoi-xem', Role.VIEWER)
    _, trainer_key = make_user(client, 'gpu-1', Role.TRAINER)
    created = client.post(
        '/api/targets/with-images',
        headers=admin,
        data={'code': 'MC-1', 'name': 'Viên thử', 'recognition_label': 'new_1'},
        files=[
            ('images', ('a.png', FAKE_PNG + uuid4().bytes, 'image/png')),
            ('images', ('b.png', FAKE_PNG + uuid4().bytes, 'image/png')),
        ],
    )
    assert created.status_code == 201
    return {
        'admin': admin,
        'other_admin': other_admin,
        'viewer': viewer,
        'trainer': {'X-API-Key': trainer_key},
    }


def test_training_request_notifies_admins_and_marks_the_requester(client, training):
    response = client.post(
        '/api/training-jobs', headers=training['admin'], json={'target_version': '2.0.0'}
    )
    assert response.status_code == 201

    mine = _inbox(client, training['admin'])['items'][0]
    assert mine['kind'] == 'training.requested'
    assert mine['is_own'] is True
    assert '2.0.0' in mine['message']

    theirs = _inbox(client, training['other_admin'])['items'][0]
    assert theirs['kind'] == 'training.requested' and theirs['is_own'] is False
    # Người chỉ xem không vào được trang train, nên không nhận thông báo về nó.
    assert _kinds(client, training['viewer']) == []


def test_rejected_training_request_leaves_no_notification(client, training):
    assert client.post(
        '/api/training-jobs', headers=training['admin'], json={'target_version': 'sai phiên bản!'}
    ).status_code == 422
    assert _kinds(client, training['admin']) == []


def test_worker_claim_notifies_only_the_requester(client, training):
    client.post('/api/training-jobs', headers=training['admin'], json={'target_version': '2.0.0'})
    assert client.post('/api/training-jobs/claim', headers=training['trainer']).status_code == 200

    assert _kinds(client, training['admin']) == ['training.started', 'training.requested']
    assert _kinds(client, training['other_admin']) == ['training.requested']


def test_training_failure_and_cancel_notify_admins(client, training):
    job = client.post(
        '/api/training-jobs', headers=training['admin'], json={'target_version': '2.0.0'}
    ).json()
    client.post('/api/training-jobs/claim', headers=training['trainer'])
    assert client.post(
        f'/api/training-jobs/{job["id"]}/fail', headers=training['trainer'], json={'log': 'CUDA OOM'}
    ).status_code == 200
    failed = _inbox(client, training['other_admin'])['items'][0]
    assert failed['kind'] == 'training.failed' and failed['level'] == 'error'

    second = client.post(
        '/api/training-jobs', headers=training['admin'], json={'target_version': '2.0.1'}
    ).json()
    assert client.post(
        f'/api/training-jobs/{second["id"]}/cancel', headers=training['other_admin']
    ).status_code == 200
    cancelled = _inbox(client, training['admin'])['items'][0]
    assert cancelled['kind'] == 'training.cancelled' and cancelled['is_own'] is False
    # Huỷ lần hai bị từ chối thì không sinh thêm thông báo.
    assert client.post(
        f'/api/training-jobs/{second["id"]}/cancel', headers=training['other_admin']
    ).status_code == 409
    assert _kinds(client, training['admin']).count('training.cancelled') == 1


# --- Pi báo đã nhận model -----------------------------------------------------


def _report(client, key, **payload):
    response = client.post('/api/device/model/report', headers={'X-API-Key': key}, json=payload)
    assert response.status_code == 200


def test_pi_applying_a_model_notifies_everyone_once(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    viewer = auth_headers(client, 'nguoi-xem', Role.VIEWER)
    _, key = make_user(client, 'pi-1', Role.MACHINE)

    _report(client, key, state='downloading', current_version='1.0.0', target_version='2.0.0')
    _report(client, key, state='verifying', current_version='1.0.0', target_version='2.0.0')
    assert _kinds(client, viewer) == []

    _report(client, key, state='applied', current_version='2.0.0', target_version='2.0.0')
    applied = _inbox(client, viewer)['items'][0]
    assert applied['kind'] == 'model.applied' and applied['level'] == 'success'
    assert 'pi-1' in applied['message'] and '2.0.0' in applied['message']

    # Pi báo lại đúng trạng thái đó theo chu kỳ: không sinh thông báo trùng.
    _report(client, key, state='applied', current_version='2.0.0', target_version='2.0.0')
    assert _kinds(client, viewer) == ['model.applied']
    assert _kinds(client, admin) == ['model.applied']

    # Bản kế tiếp là một sự kiện mới.
    _report(client, key, state='applied', current_version='2.1.0', target_version='2.1.0')
    assert _kinds(client, viewer) == ['model.applied', 'model.applied']


def test_pi_update_failure_goes_to_admins_only(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    viewer = auth_headers(client, 'nguoi-xem', Role.VIEWER)
    _, key = make_user(client, 'pi-1', Role.MACHINE)

    _report(
        client, key, state='failed', current_version='1.0.0', target_version='2.0.0',
        last_error='SHA-256 không khớp',
    )
    failed = _inbox(client, admin)['items'][0]
    assert failed['kind'] == 'model.update_failed' and failed['level'] == 'error'
    assert 'SHA-256 không khớp' in failed['message']
    assert _kinds(client, viewer) == []

    _report(client, key, state='rolled_back', current_version='1.0.0', target_version='2.0.0')
    assert _inbox(client, admin)['items'][0]['kind'] == 'model.rolled_back'


# --- Máy tự kết thúc mẻ -------------------------------------------------------


def test_machine_finishing_a_batch_notifies_operators(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    operator = auth_headers(client, 'van-hanh', Role.OPERATOR)
    _, key = make_user(client, 'pi-1', Role.MACHINE)
    target = client.post('/api/targets', json={'code': 'KEO', 'name': 'Viên thử'}, headers=admin).json()
    batch = client.post('/api/batches', json={'target_id': target['id']}, headers=operator).json()
    client.patch(f'/api/batches/{batch["id"]}/status', json={'status': 'running'}, headers=operator)

    assert client.post(
        f'/api/batches/{batch["id"]}/finish', headers={'X-API-Key': key}
    ).status_code == 200
    item = _inbox(client, operator)['items'][0]
    assert item['kind'] == 'batch.finished_by_machine'
    assert item['link'] == f'/batches/{batch["id"]}'


# --- Cấu hình máy -------------------------------------------------------------

PI = 'http://pi.example.test:5000'
SECTIONS = [{'name': 'hardware', 'title': 'Phần cứng', 'apply': 'restart', 'fields': [], 'values': {}}]


class FakePi:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, dict | None]] = []
        self.put_reply: tuple[int, dict] = (
            200, {'ok': True, 'sections': SECTIONS, 'restart_required': True, 'running': False},
        )
        self.get_reply: tuple[int, dict] = (
            200, {'ok': True, 'sections': SECTIONS, 'restart_required': False, 'running': False},
        )
        self.down = False
        self.preview_reply: tuple[int, bytes, str] = (200, b'\xff\xd8\xffanh', 'image/jpeg')

    def get(self, url, timeout):  # noqa: ARG002
        self.calls.append(('GET', url, None))
        if self.down:
            raise httpx.ConnectError('Pi tat')
        return self.get_reply

    def put(self, url, payload, timeout):  # noqa: ARG002
        self.calls.append(('PUT', url, payload))
        if self.down:
            raise httpx.ConnectError('Pi tat')
        return self.put_reply

    def post(self, url, payload, timeout):  # noqa: ARG002
        return 200, {'ok': True}

    def get_bytes(self, url, timeout):  # noqa: ARG002
        self.calls.append(('GET', url, None))
        if self.down:
            raise httpx.ConnectError('Pi tat')
        return self.preview_reply


@pytest.fixture
def pi():
    settings = get_settings()
    previous = settings.machine_url
    settings.machine_url = PI
    fake = FakePi()
    old = machine.set_transport(fake)
    yield fake
    machine.set_transport(old)
    settings.machine_url = previous


def test_config_page_reports_no_machine_when_url_is_empty(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    assert client.get('/api/machine/config', headers=admin).json() == {'enabled': False}
    assert client.put(
        '/api/machine/config/hardware', headers=admin, json={'values': {'port': 5000}}
    ).status_code == 503


def test_only_admin_reads_or_writes_machine_config(client, pi):
    operator = auth_headers(client, 'van-hanh', Role.OPERATOR)
    assert client.get('/api/machine/config', headers=operator).status_code == 403
    assert client.put(
        '/api/machine/config/hardware', headers=operator, json={'values': {}}
    ).status_code == 403
    assert pi.calls == []


def test_saving_config_forwards_to_pi_and_notifies_other_admins(client, pi):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    other = auth_headers(client, 'quan-tri-khac', Role.ADMIN)

    assert client.get('/api/machine/config', headers=admin).json()['sections'] == SECTIONS
    response = client.put(
        '/api/machine/config/hardware', headers=admin, json={'values': {'servo_pin': 18}}
    )
    assert response.status_code == 200
    assert response.json()['restart_required'] is True
    assert pi.calls[-1] == ('PUT', f'{PI}/api/config/hardware', {'values': {'servo_pin': 18}})

    item = _inbox(client, other)['items'][0]
    assert item['kind'] == 'machine.config_updated'
    assert 'chạy lại' in item['message']

    client.put('/api/machine/config/process', headers=admin, json={'reset': True})
    assert pi.calls[-1] == ('PUT', f'{PI}/api/config/process', {'reset': True})


def test_pi_rejecting_values_returns_field_errors_and_no_notification(client, pi):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    pi.put_reply = (
        400, {'ok': False, 'error': 'Chân servo: phải từ 2 đến 27', 'errors': {'servo_pin': 'phải từ 2 đến 27'}},
    )
    response = client.put(
        '/api/machine/config/hardware', headers=admin, json={'values': {'servo_pin': 99}}
    )
    assert response.status_code == 422
    body = response.json()
    assert isinstance(body['detail'], str)
    assert body['field_errors'] == {'servo_pin': 'phải từ 2 đến 27'}
    assert _kinds(client, admin) == []


def test_machine_config_errors_map_to_clear_statuses(client, pi):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    assert client.put('/api/machine/config/khong-co', headers=admin, json={'values': {}}).status_code == 404

    pi.put_reply = (409, {'ok': False, 'error': 'Chu trình đang chạy'})
    assert client.put(
        '/api/machine/config/process', headers=admin, json={'values': {'tmin': 30}}
    ).status_code == 409

    # Pi còn chạy bản cũ, chưa có /api/config.
    pi.get_reply = (404, {})
    assert client.get('/api/machine/config', headers=admin).status_code == 502

    pi.down = True
    assert client.get('/api/machine/config', headers=admin).status_code == 503
    assert client.put(
        '/api/machine/config/process', headers=admin, json={'values': {'tmin': 30}}
    ).status_code == 503


# --- Nhom Camera ---------------------------------------------------------------


def test_camera_section_is_forwarded_and_notifies(client, pi):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    other = auth_headers(client, 'quan-tri-khac', Role.ADMIN)
    response = client.put('/api/machine/config/camera', headers=admin, json={'values': {'ev': -1.0, 'mode': '4:3'}})
    assert response.status_code == 200
    assert pi.calls[-1] == ('PUT', f'{PI}/api/config/camera', {'values': {'ev': -1.0, 'mode': '4:3'}})
    item = _inbox(client, other)['items'][0]
    assert 'camera' in item['message']


def test_camera_preview_proxies_jpeg_for_admin_and_operator(client, pi):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    operator = auth_headers(client, 'van-hanh', Role.OPERATOR)
    viewer = auth_headers(client, 'chi-xem', Role.VIEWER)
    response = client.get('/api/machine/camera-preview', headers=admin)
    assert response.status_code == 200
    assert response.headers['content-type'] == 'image/jpeg'
    assert response.content == b'\xff\xd8\xffanh'
    assert pi.calls[-1] == ('GET', f'{PI}/api/camera/preview.jpg', None)
    assert client.get('/api/machine/camera-preview', headers=operator).status_code == 200
    assert client.get('/api/machine/camera-preview', headers=viewer).status_code == 403


def test_camera_preview_overlay_asks_pi_to_draw_predict(client, pi):
    operator = auth_headers(client, 'van-hanh', Role.OPERATOR)
    response = client.get('/api/machine/camera-preview?overlay=true', headers=operator)
    assert response.status_code == 200
    assert pi.calls[-1] == ('GET', f'{PI}/api/camera/preview.jpg?overlay=1', None)


def test_camera_preview_errors(client, pi):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    pi.preview_reply = (503, b'{}', 'application/json')
    assert client.get('/api/machine/camera-preview', headers=admin).status_code == 503
    pi.preview_reply = (404, b'', 'text/html')
    assert client.get('/api/machine/camera-preview', headers=admin).status_code == 502
    pi.down = True
    assert client.get('/api/machine/camera-preview', headers=admin).status_code == 503


def test_camera_preview_without_machine(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    assert client.get('/api/machine/camera-preview', headers=admin).status_code == 409
