"""Trạng thái máy đếm (Pi) cho trang mẻ. Web hỏi hộ trình duyệt: trình duyệt
không gọi thẳng Pi được (khác mạng, khác origin)."""
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.batches import get_batch_or_404
from app.api.deps import require_operator, require_reader
from app.api.tray_results import IMAGE_ALLOWED_STATUSES
from app.db import get_session
from app.models import BatchStatus, TrayResult
from app.services import machine

router = APIRouter(prefix='/machine', tags=['machine'])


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
