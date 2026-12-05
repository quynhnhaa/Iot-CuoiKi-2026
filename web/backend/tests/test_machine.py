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

    def post(self, url, payload, timeout):  # noqa: ARG002
        self.calls.append((url, payload))
        if self.down:
            raise httpx.ConnectError('Pi tat')
        if url.endswith('/api/start'):
            return self.start_reply
        return 200, {'ok': True, 'stopped': True}

    def get(self, url, timeout):  # noqa: ARG002
        self.calls.append((url, None))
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
    assert pi.calls == [(f'{PI}/api/start', {'batch_id': batch['id']})]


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
    assert len(pi.calls) == 1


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


def test_status_when_pi_down(client, operator, pi):
    pi.down = True
    body = client.get('/api/machine', headers=operator).json()
    assert body['enabled'] and not body['online']
