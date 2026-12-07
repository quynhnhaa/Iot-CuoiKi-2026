"""Web chu dong bao Pi cap nhat model: khi xuat ban, khi me ket thuc, va nut "Cap nhat lai may"."""
from __future__ import annotations

import hashlib

import httpx
import pytest
from conftest import auth_headers, make_user

from app.config import get_settings
from app.models import Role
from app.services import machine, model_sync

PI = 'http://pi.example.test:5000'


class FakePi:
    def __init__(self) -> None:
        self.update_calls = 0
        self.update_replies: list[tuple[int, dict]] = []
        self.down = False

    def post(self, url, payload, timeout):  # noqa: ARG002
        if self.down:
            raise httpx.ConnectError('Pi tat')
        if url.endswith('/api/update_model'):
            self.update_calls += 1
            if self.update_replies:
                return self.update_replies.pop(0)
            return 202, {'ok': True, 'message': 'Đã bắt đầu cập nhật model'}
        return 200, {'ok': True, 'stopped': True}

    def get(self, url, timeout):  # noqa: ARG002
        return 200, {'running': False}


@pytest.fixture
def pi(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, 'machine_url', PI)
    fake = FakePi()
    old = machine.set_transport(fake)
    # Chay dong bo, khong ngu: kiem thu khong doi luong nen.
    monkeypatch.setattr(
        model_sync,
        'request_update_in_background',
        lambda: model_sync.request_update_with_retry(sleep=lambda _s: None),
    )
    yield fake
    machine.set_transport(old)


def _release(client, tmp_path, version: str, status: str = 'archived') -> int:
    """Ban da luu tru: rollback khong can bao cao danh gia, du de kiem thu luong xuat ban."""
    from app.models import ModelRelease

    data = f'goi-{version}'.encode()
    (tmp_path / f'{version}.tar.gz').write_bytes(data)
    session = client.session_factory()
    try:
        rel = ModelRelease(version=version, status=status, filename='f', stored_name=f'{version}.tar.gz',
                           sha256=hashlib.sha256(data).hexdigest(), size_bytes=len(data), manifest_json='{}')
        session.add(rel)
        session.commit()
        return rel.id
    finally:
        session.close()


def _device_on(client, version: str) -> None:
    from app.models import DeviceOtaStatus

    machine_id, _ = make_user(client, f'pi-{version}', 'machine')
    session = client.session_factory()
    try:
        session.add(DeviceOtaStatus(machine_user_id=machine_id, current_version=version, state='applied'))
        session.commit()
    finally:
        session.close()


@pytest.fixture
def setup(client, tmp_path, monkeypatch):
    monkeypatch.setattr(get_settings(), 'model_releases_dir', tmp_path)
    admin = auth_headers(client, 'sync-admin', Role.ADMIN)
    target = client.post('/api/targets', json={'code': 'SYNC', 'name': 'Vien'}, headers=admin).json()
    client.target_id = target['id']
    return admin


def _run_batch_to(client, headers, final: str) -> None:
    batch = client.post('/api/batches', json={'target_id': client.target_id}, headers=headers).json()
    assert client.patch(f'/api/batches/{batch["id"]}/status', json={'status': 'running'}, headers=headers).status_code == 200
    assert client.patch(f'/api/batches/{batch["id"]}/status', json={'status': final}, headers=headers).status_code == 200


def test_publish_tells_pi_to_update_immediately(client, tmp_path, setup, pi):
    rid = _release(client, tmp_path, '7.0.0')
    response = client.post(f'/api/model-releases/{rid}/publish', headers=setup)
    assert response.status_code == 200
    assert response.json()['pi_update']['state'] == 'started'
    assert pi.update_calls == 1


def test_pi_busy_at_publish_then_updates_when_batch_ends(client, tmp_path, setup, pi):
    _device_on(client, '6.0.0')
    rid = _release(client, tmp_path, '7.0.0')
    pi.update_replies = [(409, {'ok': False, 'error': 'Máy đang chạy mẻ 3'})]
    published = client.post(f'/api/model-releases/{rid}/publish', headers=setup).json()
    assert published['pi_update'] == {'state': 'busy', 'message': 'Máy đang chạy mẻ 3'}

    # Ngay luc ket thuc me Pi con ban 2 lan (dang dung dong co, gui ket qua) roi moi nhan.
    pi.update_replies = [(409, {'ok': False, 'error': 'ban'}), (409, {'ok': False, 'error': 'ban'})]
    _run_batch_to(client, setup, 'done')
    assert pi.update_calls == 1 + 3


def test_batch_end_does_not_call_pi_when_already_on_published_version(client, tmp_path, setup, pi):
    rid = _release(client, tmp_path, '7.0.0')
    client.post(f'/api/model-releases/{rid}/publish', headers=setup)
    _device_on(client, '7.0.0')
    calls = pi.update_calls
    _run_batch_to(client, setup, 'aborted')
    assert pi.update_calls == calls


def test_retry_gives_up_after_attempts_and_stops_on_offline(pi):
    pi.update_replies = [(409, {'ok': False, 'error': 'ban'})] * 10
    result = model_sync.request_update_with_retry(attempts=3, sleep=lambda _s: None)
    assert result['state'] == 'busy' and pi.update_calls == 3

    pi.down = True
    assert model_sync.request_update_with_retry(attempts=3, sleep=lambda _s: None)['state'] == 'offline'


def test_manual_update_button_and_publish_without_machine(client, tmp_path, setup, pi, monkeypatch):
    response = client.post('/api/machine/update-model', headers=setup)
    assert response.status_code == 200 and response.json()['state'] == 'started'
    op = auth_headers(client, 'sync-op', Role.OPERATOR)
    assert client.post('/api/machine/update-model', headers=op).status_code == 403

    monkeypatch.setattr(get_settings(), 'machine_url', '')
    rid = _release(client, tmp_path, '7.1.0')
    published = client.post(f'/api/model-releases/{rid}/publish', headers=setup).json()
    assert published['pi_update']['state'] == 'disabled'
