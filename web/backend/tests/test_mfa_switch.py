"""Cong tac WEB_MFA_ENABLED: tat thi dang nhap bang mat khau la vao luon."""
import pytest
from conftest import make_user

from app.config import get_settings
from app.models import Role

PASSWORD = 'mat-khau-rat-dai-123'


@pytest.fixture
def mfa_off():
    settings = get_settings()
    previous = settings.mfa_enabled
    settings.mfa_enabled = False
    yield
    settings.mfa_enabled = previous


def login(client, username):
    return client.post('/api/auth/login', json={'username': username, 'password': PASSWORD})


def test_default_is_on(client):
    make_user(client, 'van-hanh', Role.OPERATOR)
    body = login(client, 'van-hanh').json()
    assert body['stage'] == 'enrollment_required'
    assert 'access_token' not in body


def test_off_gives_access_token_directly(client, mfa_off):
    make_user(client, 'van-hanh', Role.OPERATOR)
    body = login(client, 'van-hanh').json()
    assert body['stage'] == 'authenticated'
    token = body['access_token']
    me = client.get('/api/auth/me', headers={'Authorization': f'Bearer {token}'})
    assert me.status_code == 200
    assert me.json()['username'] == 'van-hanh'


def test_off_still_checks_password(client, mfa_off):
    make_user(client, 'van-hanh', Role.OPERATOR)
    response = client.post('/api/auth/login', json={'username': 'van-hanh', 'password': 'sai-mat-khau-123'})
    assert response.status_code == 401


def test_token_from_off_mode_rejected_after_turning_on(client, mfa_off):
    make_user(client, 'van-hanh', Role.OPERATOR)
    token = login(client, 'van-hanh').json()['access_token']
    get_settings().mfa_enabled = True
    me = client.get('/api/auth/me', headers={'Authorization': f'Bearer {token}'})
    assert me.status_code == 401


def test_enrolled_user_token_from_off_mode_rejected_after_turning_on(client, mfa_off):
    """Lo hong da sua: nguoi DA ghi danh TOTP, dang nhap luc tat 2FA, bat lai -> token phai het dung."""
    from app.models import User

    make_user(client, 'van-hanh', Role.OPERATOR)
    session = client.session_factory()
    user = session.query(User).filter_by(username='van-hanh').one()
    user.totp_enabled = True
    user.totp_secret = 'JBSWY3DPEHPK3PXP'
    session.commit()
    session.close()
    token = login(client, 'van-hanh').json()['access_token']
    headers = {'Authorization': f'Bearer {token}'}
    assert client.get('/api/auth/me', headers=headers).status_code == 200
    get_settings().mfa_enabled = True
    response = client.get('/api/auth/me', headers=headers)
    assert response.status_code == 401
    assert 'đăng nhập lại' in response.json()['detail']


def test_two_factor_token_still_works_when_switched_off(client):
    """Token qua du hai lop van dung duoc khi chuyen sang tat 2FA."""
    from conftest import auth_headers

    headers = auth_headers(client, 'van-hanh', Role.OPERATOR)
    get_settings().mfa_enabled = False
    try:
        assert client.get('/api/auth/me', headers=headers).status_code == 200
    finally:
        get_settings().mfa_enabled = True


def test_off_mode_does_not_open_machine_password_login(client, mfa_off):
    """Tai khoan may van khong dang nhap bang mat khau duoc."""
    make_user(client, 'may-dem', Role.MACHINE)
    assert login(client, 'may-dem').status_code == 401


def test_off_mode_still_locks_after_failed_attempts(client, mfa_off):
    make_user(client, 'van-hanh', Role.OPERATOR)
    for _ in range(get_settings().max_failed_attempts):
        client.post('/api/auth/login', json={'username': 'van-hanh', 'password': 'sai-mat-khau-123'})
    assert login(client, 'van-hanh').status_code == 423
