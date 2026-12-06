"""Trạng thái máy đếm (Pi) cho trang mẻ. Web hỏi hộ trình duyệt: trình duyệt
không gọi thẳng Pi được (khác mạng, khác origin)."""
from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import require_reader
from app.services import machine

router = APIRouter(prefix='/machine', tags=['machine'])


@router.get('', dependencies=[Depends(require_reader)])
def machine_status() -> dict[str, Any]:
    return machine.status()
