"""Trạng thái và cấu hình máy đếm (Pi). Web hỏi hộ trình duyệt: trình duyệt
không gọi thẳng Pi được (khác mạng, khác origin)."""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.api.deps import require_admin, require_reader
from app.db import get_session
from app.models import Role, User
from app.services import machine
from app.services.notifications import notify

router = APIRouter(prefix='/machine', tags=['machine'])

SECTION_TITLES = {'hardware': 'phần cứng', 'process': 'chu trình tự động'}


class MachineConfigUpdate(BaseModel):
    # Giá trị do Pi kiểm tra từng khoá; ở đây chỉ chặn body quá lớn.
    values: dict[str, Any] = Field(default_factory=dict, max_length=64)
    reset: bool = False


@router.get('', dependencies=[Depends(require_reader)])
def machine_status() -> dict[str, Any]:
    return machine.status()


@router.get('/config', dependencies=[Depends(require_admin)])
def read_machine_config() -> dict[str, Any]:
    try:
        return machine.get_config()
    except machine.MachineError as error:
        raise HTTPException(error.status_code, error.message) from error


@router.put('/config/{section}')
def write_machine_config(
    section: str,
    payload: MachineConfigUpdate,
    admin: User = Depends(require_admin),
    session: Session = Depends(get_session),
):
    if section not in machine.CONFIG_SECTIONS:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f'Không có nhóm cấu hình "{section}"')
    body = {'reset': True} if payload.reset else {'values': payload.values}
    try:
        result = machine.save_config(section, body)
    except machine.MachineConfigRejected as error:
        # `detail` vẫn là một chuỗi như mọi lỗi khác; field_errors để tô đúng ô nhập.
        return JSONResponse(
            status_code=error.status_code,
            content={'detail': error.message, 'field_errors': error.field_errors},
        )
    except machine.MachineError as error:
        raise HTTPException(error.status_code, error.message) from error

    title = SECTION_TITLES[section]
    restart = (
        ' Cần chạy lại chương trình trên Pi để có hiệu lực.' if result['restart_required'] else ''
    )
    notify(
        session,
        kind='machine.config_updated',
        title='Cấu hình máy đếm đã thay đổi',
        message=(
            f'{admin.username} đã '
            + ('đưa cấu hình ' + title + ' về mặc định.' if payload.reset else 'lưu cấu hình ' + title + '.')
            + restart
        ),
        link='/machine-config',
        audience_role=Role.ADMIN,
        actor_id=admin.id,
    )
    session.commit()
    return result
