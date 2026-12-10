"""Kiểm thử gọi máy đếm (Pi) khi mẻ đổi trạng thái. Không cần Pi thật."""
import httpx
import pytest
from conftest import auth_headers, make_user

from app.config import get_settings
from app.models import Role
from app.services import machine

PI = 'http://pi.example.test:5000'


class FakePi:
    """Ghi lại các lệnh; trả lời theo cấu hình của từng test."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.start_reply: tuple[int, dict] = (200, {'ok': True})
        self.down = False
        self.retry_reply: tuple[int, dict] = (200, {'ok': True, 'message': 'đã gửi ảnh (117 KB)'})

    def post(self, url, payload, timeout):  # noqa: ARG002
        self.calls.append((url, payload))
        if self.down:
            raise httpx.ConnectError('Pi tat')
        if url.endswith('/api/start'):
            return self.start_reply
        if url.endswith('/api/retry_image'):
            return self.retry_reply
        return 200, {'ok': True, 'stopped': True}

    def get(self, url, timeout):
        self.calls.append((url, None))
        self.last_get_timeout = timeout
        if self.down:
            raise httpx.ConnectError('Pi tat')
        return 200, {'running': True, 'batch_id': 7, 'phase': 'tray1', 'step': 'Khay 1: lắc',
                     'error': None, 'finish': None, 'finish_msg': '', 'results': [],
                     'progress': {'shake_s': 12, 'tmin': 60}, 'server': {'url': 'bi mat'}}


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


@pytest.fixture
def operator(client):
    admin = auth_headers(client, 'quan-tri', Role.ADMIN)
    op = auth_headers(client, 'van-hanh', Role.OPERATOR)
    target = client.post(
        '/api/targets', json={'code': 'KEO-TRANG', 'name': 'Vien mo phong'}, headers=admin
    ).json()
    client.target_id = target['id']
    return op


def new_batch(client, headers):
    return client.post('/api/batches', json={'target_id': client.target_id}, headers=headers).json()


def set_status(client, headers, batch_id, value):
    return client.patch(f'/api/batches/{batch_id}/status', json={'status': value}, headers=headers)


def test_no_machine_configured_calls_nothing(client, operator):
    fake = FakePi()
    old = machine.set_transport(fake)
    try:
        batch = new_batch(client, operator)
        assert set_status(client, operator, batch['id'], 'running').status_code == 200
    finally:
        machine.set_transport(old)
    assert fake.calls == []


def test_start_sends_batch_id_to_pi(client, operator, pi):
    batch = new_batch(client, operator)
    response = set_status(client, operator, batch['id'], 'running')
    assert response.status_code == 200
    assert response.json()['status'] == 'running'
    # Lenh dau la start; sau do web hoi status 1 lan de ghi phien ban model cua me.
    assert pi.calls[0] == (f'{PI}/api/start', {'batch_id': batch['id']})
    assert [url for url, _ in pi.calls[1:]] == [f'{PI}/api/status']


def test_pi_down_keeps_batch_pending(client, operator, pi):
    pi.down = True
    batch = new_batch(client, operator)
    response = set_status(client, operator, batch['id'], 'running')
    assert response.status_code == 503
    assert 'máy đếm' in response.json()['detail']
    detail = client.get(f'/api/batches/{batch["id"]}', headers=operator).json()
    assert detail['status'] == 'pending'
    assert detail['started_at'] is None


def test_pi_busy_keeps_batch_pending(client, operator, pi):
    pi.start_reply = (409, {'ok': False, 'error': 'Máy đang chạy mẻ 17'})
    batch = new_batch(client, operator)
    response = set_status(client, operator, batch['id'], 'running')
    assert response.status_code == 409
    assert 'Máy đang chạy mẻ 17' in response.json()['detail']
    assert client.get(f'/api/batches/{batch["id"]}', headers=operator).json()['status'] == 'pending'


@pytest.mark.parametrize('end', ['done', 'aborted'])
def test_stop_tells_pi(client, operator, pi, end):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    assert set_status(client, operator, batch['id'], end).status_code == 200
    assert pi.calls[-1] == (f'{PI}/api/stop', {'batch_id': batch['id']})


def test_stop_works_even_when_pi_down(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    pi.down = True
    response = set_status(client, operator, batch['id'], 'aborted')
    assert response.status_code == 200
    assert response.json()['status'] == 'aborted'


def test_invalid_transition_does_not_call_pi(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    set_status(client, operator, batch['id'], 'done')
    pi.calls.clear()
    assert set_status(client, operator, batch['id'], 'running').status_code == 409
    assert pi.calls == []


def test_same_status_again_does_not_restart_pi(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    set_status(client, operator, batch['id'], 'running')
    assert [url for url, _ in pi.calls].count(f'{PI}/api/start') == 1


def test_pause_rejected_when_machine_connected(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    response = set_status(client, operator, batch['id'], 'paused')
    assert response.status_code == 409
    assert 'tạm dừng' in response.json()['detail']
    assert client.get(f'/api/batches/{batch["id"]}', headers=operator).json()['status'] == 'running'


def test_pause_still_allowed_without_machine(client, operator):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    assert set_status(client, operator, batch['id'], 'paused').status_code == 200


def machine_headers(client):
    _, key = make_user(client, 'may-dem', Role.MACHINE)
    return {'X-API-Key': key}


def test_machine_finishes_running_batch(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    response = client.post(f'/api/batches/{batch["id"]}/finish', headers=machine_headers(client))
    assert response.status_code == 200
    assert response.json()['status'] == 'done'
    assert response.json()['finished_at'] is not None


def test_finish_keeps_operator_decision(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    set_status(client, operator, batch['id'], 'aborted')
    response = client.post(f'/api/batches/{batch["id"]}/finish', headers=machine_headers(client))
    assert response.status_code == 409
    assert client.get(f'/api/batches/{batch["id"]}', headers=operator).json()['status'] == 'aborted'


def test_finish_needs_machine_key(client, operator, pi):
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    assert client.post(f'/api/batches/{batch["id"]}/finish').status_code == 401


def test_status_without_machine(client, operator):
    assert client.get('/api/machine', headers=operator).json() == {'enabled': False, 'online': False}


def test_status_passes_pi_fields_but_not_server_info(client, operator, pi):
    body = client.get('/api/machine', headers=operator).json()
    assert body['enabled'] and body['online']
    assert body['phase'] == 'tray1' and body['batch_id'] == 7
    assert body['progress']['tmin'] == 60
    assert 'server' not in body


def test_status_waits_up_to_five_seconds_for_busy_pi(client, operator, pi):
    # Pi dang predict (3 model chiem het CPU) co the tra loi cham hon 2 s; khong duoc coi la mat ket noi.
    client.get('/api/machine', headers=operator)
    assert pi.last_get_timeout == 5.0


def test_status_when_pi_down(client, operator, pi):
    pi.down = True
    body = client.get('/api/machine', headers=operator).json()
    assert body['enabled'] and not body['online']



# --- Nut "Thu lai" anh khay ------------------------------------------------------


def batch_with_tray(client, headers, status_value='done'):
    batch = new_batch(client, headers)
    set_status(client, headers, batch['id'], 'running')
    client.put(f'/api/batches/{batch["id"]}/tray-results/1', json={'counts': []}, headers=headers)
    if status_value != 'running':
        set_status(client, headers, batch['id'], status_value)
    return batch


def retry(client, headers, batch_id, tray=1):
    return client.post('/api/machine/retry-image', json={'batch_id': batch_id, 'tray': tray}, headers=headers)


def test_retry_image_asks_pi(client, operator, pi):
    batch = batch_with_tray(client, operator)
    response = retry(client, operator, batch['id'])
    assert response.status_code == 200
    assert response.json()['message'] == 'đã gửi ảnh (117 KB)'
    assert pi.calls[-1] == (f'{PI}/api/retry_image', {'batch_id': batch['id'], 'tray': 1})


def test_retry_image_reports_pi_failure(client, operator, pi):
    batch = batch_with_tray(client, operator)
    pi.retry_reply = (502, {'ok': False, 'error': 'không kết nối được server'})
    response = retry(client, operator, batch['id'])
    assert response.status_code == 502
    assert response.json()['detail'] == 'không kết nối được server'


def test_retry_image_when_pi_lost_the_image(client, operator, pi):
    batch = batch_with_tray(client, operator)
    pi.retry_reply = (404, {'ok': False, 'error': 'Pi không còn ảnh khay 1 của mẻ 1'})
    assert retry(client, operator, batch['id']).status_code == 404


def test_retry_image_when_pi_down(client, operator, pi):
    batch = batch_with_tray(client, operator)
    pi.down = True
    assert retry(client, operator, batch['id']).status_code == 503


def test_retry_image_needs_counts_and_live_batch(client, operator, pi):
    batch = batch_with_tray(client, operator)
    pi.calls.clear()
    assert retry(client, operator, batch['id'], tray=2).status_code == 409   # khay 2 chua co so luong
    aborted = batch_with_tray(client, operator, 'aborted')
    assert retry(client, operator, aborted['id']).status_code == 409
    assert retry(client, operator, 999).status_code == 404
    assert [url for url, _ in pi.calls if url.endswith('/api/retry_image')] == []


def test_retry_image_validates_input_and_role(client, operator, pi):
    batch = batch_with_tray(client, operator)
    assert retry(client, operator, batch['id'], tray=3).status_code == 422
    _, key = make_user(client, 'may-dem-2', Role.MACHINE)
    assert retry(client, {'X-API-Key': key}, batch['id']).status_code == 403


def test_retry_image_without_machine(client, operator):
    batch = batch_with_tray(client, operator)
    assert retry(client, operator, batch['id']).status_code == 409
