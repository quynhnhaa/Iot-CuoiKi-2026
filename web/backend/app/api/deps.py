"""Xac dinh ai dang goi API va vai tro nao duoc phep.

Hai duong vao:
- `Authorization: Bearer <access token>` cho nguoi dung da qua hai lop
  (hoac chi qua mat khau khi WEB_MFA_ENABLED=false, che do chay thu).
- `X-API-Key: <key>` cho tai khoan may.
"""
from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.core.security import TokenError, api_keys_match, decode_token
from app.db import get_session
from app.models import Role, User

bearer_scheme = HTTPBearer(auto_error=False)

UNAUTHENTICATED = HTTPException(
    status.HTTP_401_UNAUTHORIZED,
    'Cần đăng nhập',
    headers={'WWW-Authenticate': 'Bearer'},
)


def _active_user_from_token(token: str, session: Session, *, expected_kind: str) -> User:
    try:
        payload = decode_token(token, expected_kind=expected_kind)
    except TokenError as error:
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, str(error), headers={'WWW-Authenticate': 'Bearer'}
        ) from error
    user = session.get(User, int(payload['sub']))
    if user is None or not user.is_active:
        raise UNAUTHENTICATED
    if payload.get('ver') != user.token_version:
        # Mat khau da doi hoac 2FA da bi tat sau khi token nay duoc phat.
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, 'Token đã bị thu hồi')
    if expected_kind == 'access' and payload.get('mfa') is False and get_settings().mfa_enabled:
        # Token cap luc tat 2FA (chi qua mat khau); 2FA da bat lai thi phai dang nhap lai du hai lop.
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED,
            'Đã bật xác thực hai lớp, cần đăng nhập lại',
            headers={'WWW-Authenticate': 'Bearer'},
        )
    return user


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    x_api_key: str | None = Header(default=None, alias='X-API-Key'),
    session: Session = Depends(get_session),
) -> User:
    if credentials is not None and credentials.credentials:
        user = _active_user_from_token(credentials.credentials, session, expected_kind='access')
        # Tat 2FA (chay thu) thi tai khoan chua ghi danh van vao duoc.
        if user.requires_totp and not user.totp_enabled and get_settings().mfa_enabled:
            raise HTTPException(status.HTTP_403_FORBIDDEN, 'Tài khoản chưa ghi danh xác thực hai lớp')
        return user

    if x_api_key:
        # So khop theo bam; chi tai khoan may co api_key_hash.
        for candidate in session.scalars(select(User).where(User.api_key_hash.is_not(None))):
            if candidate.is_active and api_keys_match(x_api_key, candidate.api_key_hash):
                return candidate
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, 'API key không hợp lệ')

    raise UNAUTHENTICATED


def get_mfa_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    session: Session = Depends(get_session),
) -> User:
    """Nguoi dung da qua lop mat khau, dang o buoc nhap ma."""
    if credentials is None or not credentials.credentials:
        raise UNAUTHENTICATED
    return _active_user_from_token(credentials.credentials, session, expected_kind='mfa')


def require_roles(*roles: Role):
    """Cho phep cac vai tro duoc liet ke; admin khong duoc mac dinh di qua het.

    Vi du `POST /events` chi mo cho `machine` va `operator`: admin quan tri tai
    khoan, khong phai nguoi ghi ket qua soi vien.
    """
    allowed = frozenset(roles)

    def guard(user: User = Depends(get_current_user)) -> User:
        if Role(user.role) not in allowed:
            raise HTTPException(
                status.HTTP_403_FORBIDDEN,
                f'Vai trò "{Role(user.role).value}" không được thực hiện việc này',
            )
        return user

    return guard


# Doc du lieu nghiep vu: moi tai khoan nguoi dang nhap duoc.
require_reader = require_roles(Role.ADMIN, Role.OPERATOR, Role.VIEWER)
# Van hanh me dem.
require_operator = require_roles(Role.ADMIN, Role.OPERATOR)
# Ghi ket qua soi vien: thiet bi, hoac nguoi van hanh khi nhap tay.
require_recorder = require_roles(Role.MACHINE, Role.OPERATOR)
# Chi danh cho thiet bi (Raspberry Pi) dung X-API-Key.
require_machine = require_roles(Role.MACHINE)
# Chi danh cho may GPU worker (train_worker.py) dung X-API-Key.
require_trainer = require_roles(Role.TRAINER)
# Quan tri tai khoan va mau chuan.
require_admin = require_roles(Role.ADMIN)
