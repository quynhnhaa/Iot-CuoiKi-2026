"""Trạng thái và cấu hình máy đếm (Pi). Web hỏi hộ trình duyệt: trình duyệt
không gọi thẳng Pi được (khác mạng, khác origin)."""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.batches import get_batch_or_404
from app.api.deps import require_admin, require_operator, require_reader
from app.api.tray_results import IMAGE_ALLOWED_STATUSES
from app.db import get_session
from app.models import BatchStatus, Role, TrayResult, User
from app.services import machine, model_sync
from app.services.notifications import notify

router = APIRouter(prefix='/machine', tags=['machine'])

SECTION_TITLES = {'hardware': 'phần cứng', 'process': 'chu trình tự động', 'camera': 'camera'}


class MachineConfigUpdate(BaseModel):
    # Giá trị do Pi kiểm tra từng khoá; ở đây chỉ chặn body quá lớn.
    values: dict[str, Any] = Field(default_factory=dict, max_length=64)
    reset: bool = False


@router.get('', dependencies=[Depends(require_reader)])
def machine_status() -> dict[str, Any]:
    return machine.status()


class RetryImageRequest(BaseModel):
    batch_id: int = Field(gt=0)
    tray: int = Field(ge=1, le=2)


@router.post('/retry-image', dependencies=[Depends(require_operator)])
def retry_image(payload: RetryImageRequest, session: Session = Depends(get_session)) -> dict[str, Any]:
    """Nut "Thu lai" tren trang me: nho Pi gui lai anh chot khay bi loi.

    Pi lay anh trong ban du phong results/ va gui vao API anh cua khay
    (PUT /api/batches/{id}/tray-results/{khay}/image) nhu luc chay.
    """
    batch = get_batch_or_404(payload.batch_id, session)
    if BatchStatus(batch.status) not in IMAGE_ALLOWED_STATUSES:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Mẻ này không nhận ảnh (chỉ mẻ đang chạy hoặc đã xong)')
    has_result = session.scalar(
        select(TrayResult.id).where(
            TrayResult.batch_id == payload.batch_id, TrayResult.tray_number == payload.tray
        )
    )
    if has_result is None:
        raise HTTPException(status.HTTP_409_CONFLICT, 'Khay này chưa có số lượng; ảnh gửi sau số lượng')
    try:
        message = machine.retry_image(payload.batch_id, payload.tray)
    except machine.MachineError as error:
        raise HTTPException(error.status_code, error.message) from error
    return {'ok': True, 'message': message}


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


@router.post('/update-model', dependencies=[Depends(require_admin)])
def update_model() -> dict[str, Any]:
    """Nut "Cap nhat lai may": nho Pi tai ban dang phat hanh ngay (vd Pi tat may luc xuat ban)."""
    return model_sync.request_update_now_or_later()


@router.get('/camera-preview', dependencies=[Depends(require_operator)])
def camera_preview(overlay: bool = False) -> Response:
    """Anh camera hien tai: admin xem khi chinh nhom Camera, nguoi van hanh bam "Xem camera" o trang me.

    ?overlay=true: kem khung / nhan cua lan predict gan nhat (trang me).
    """
    try:
        content = machine.camera_preview(overlay)
    except machine.MachineError as error:
        raise HTTPException(error.status_code, error.message) from error
    return Response(content, media_type='image/jpeg', headers={'Cache-Control': 'no-store'})
