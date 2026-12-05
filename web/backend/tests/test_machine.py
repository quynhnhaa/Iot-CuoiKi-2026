"""Kiểm thử gọi máy đếm (Pi) khi mẻ đổi trạng thái. Không cần Pi thật."""
import httpx
import pytest
from conftest import auth_headers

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


@pytest.mark.parametrize('end', ['paused', 'done', 'aborted'])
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
