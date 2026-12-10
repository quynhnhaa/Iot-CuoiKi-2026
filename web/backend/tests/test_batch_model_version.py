"""Moi me ghi lai phien ban model Pi dung (Pi khoa model suot me nen doc 1 lan la du)."""
import httpx
import pytest

from app.config import get_settings
from app.services import machine
from tests.test_machine import PI, machine_headers, new_batch, set_status
from tests.test_machine import operator  # noqa: F401  (fixture)


class StatusPi:
    def __init__(self) -> None:
        self.model: dict | None = {'version': '2.1.5', 'loaded_version': '2.1.5', 'loaded': True}
        self.status_down = False
        self.status_calls = 0

    def post(self, url, payload, timeout):  # noqa: ARG002
        return 200, {'ok': True}

    def get(self, url, timeout):  # noqa: ARG002
        self.status_calls += 1
        if self.status_down:
            raise httpx.ConnectError('Pi khong tra loi')
        return 200, {'running': True, 'model': self.model}


@pytest.fixture
def pi():
    settings = get_settings()
    previous = settings.machine_url
    settings.machine_url = PI
    fake = StatusPi()
    old = machine.set_transport(fake)
    yield fake
    machine.set_transport(old)
    settings.machine_url = previous


def put_tray(client, batch_id, tray=1, headers=None):
    return client.put(f'/api/batches/{batch_id}/tray-results/{tray}',
                      json={'counts': [{'label': 'KEO-TRANG', 'count': 3}]},
                      headers=headers or machine_headers(client))


def detail(client, headers, batch_id):
    return client.get(f'/api/batches/{batch_id}', headers=headers).json()


def test_start_records_model_version(client, operator, pi):  # noqa: F811
    batch = new_batch(client, operator)
    response = set_status(client, operator, batch['id'], 'running')
    assert response.json()['model_version'] == '2.1.5'
    assert detail(client, operator, batch['id'])['model_version'] == '2.1.5'


def test_model_not_loaded_yet_uses_current_version(client, operator, pi):  # noqa: F811
    pi.model = {'version': '2.1.4', 'loaded_version': None, 'loaded': False}
    batch = new_batch(client, operator)
    assert set_status(client, operator, batch['id'], 'running').json()['model_version'] == '2.1.4'


def test_status_failure_does_not_block_start_and_first_tray_fills_it(client, operator, pi):  # noqa: F811
    pi.status_down = True
    batch = new_batch(client, operator)
    response = set_status(client, operator, batch['id'], 'running')
    assert response.status_code == 200
    assert response.json()['model_version'] is None
    pi.status_down = False
    assert put_tray(client, batch['id']).status_code == 200
    assert detail(client, operator, batch['id'])['model_version'] == '2.1.5'


def test_only_first_tray_asks_pi(client, operator, pi):  # noqa: F811
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    calls = pi.status_calls
    headers = machine_headers(client)
    put_tray(client, batch['id'], 1, headers)
    put_tray(client, batch['id'], 1, headers)  # Pi gui lai khay 1
    put_tray(client, batch['id'], 2, headers)
    assert pi.status_calls == calls + 1


def test_stale_loaded_model_at_start_then_confirmed_on_first_tray(client, operator, pi):  # noqa: F811
    # OTA ngoai chuong trinh vua doi current sang 2.1.5, Pi con giu 2.1.3 trong RAM: luc bat dau
    # phai ghi ban current (Pi se nap lai truoc khi predict), khong phai ban cu trong RAM.
    pi.model = {'version': '2.1.5', 'loaded_version': '2.1.3', 'loaded': True}
    batch = new_batch(client, operator)
    assert set_status(client, operator, batch['id'], 'running').json()['model_version'] == '2.1.5'
    pi.model = {'version': '2.1.5', 'loaded_version': '2.1.5', 'loaded': True}
    put_tray(client, batch['id'])
    assert detail(client, operator, batch['id'])['model_version'] == '2.1.5'


def test_broken_ota_model_falls_back_to_hand_copied_bundle(client, operator, pi):  # noqa: F811
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    # Ban OTA khong nap duoc -> Pi dung bundle chep tay (nap roi nhung khong co phien ban).
    pi.model = {'version': '2.1.5', 'loaded_version': None, 'loaded': True}
    put_tray(client, batch['id'])
    assert detail(client, operator, batch['id'])['model_version'] == 'fallback'


def test_first_tray_keeps_start_value_when_pi_unreachable(client, operator, pi):  # noqa: F811
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    pi.status_down = True
    assert put_tray(client, batch['id']).status_code == 200
    assert detail(client, operator, batch['id'])['model_version'] == '2.1.5'


def test_tray_saved_even_if_version_unknown(client, operator, pi):  # noqa: F811
    pi.status_down = True
    batch = new_batch(client, operator)
    set_status(client, operator, batch['id'], 'running')
    assert put_tray(client, batch['id']).status_code == 200
    assert detail(client, operator, batch['id'])['model_version'] is None


def test_no_machine_leaves_version_empty(client, operator):  # noqa: F811
    batch = new_batch(client, operator)
    assert set_status(client, operator, batch['id'], 'running').json()['model_version'] is None
