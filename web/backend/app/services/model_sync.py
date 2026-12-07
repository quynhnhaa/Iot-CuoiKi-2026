"""Dua model dang phat hanh xuong may dem (Pi) dung luc: ngay khi xuat ban, hoac khi me vua ket thuc.

Pi khong tu hoi server dinh ky nua; web chu dong goi POST <pi>/api/update_model.
Pi dang chay me thi tu choi (409) -> khi me ket thuc web goi lai. Ngay luc me ket thuc
Pi co the con dang gui ket qua / dung dong co nen goi lai vai lan, cach nhau vai giay.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import DeviceOtaStatus, ModelRelease, ReleaseStatus
from app.services import machine

logger = logging.getLogger(__name__)

RETRY_ATTEMPTS = 6
RETRY_DELAY_SECONDS = 10.0


def needs_update(session: Session) -> bool:
    """Co ban dang phat hanh ma may chua chay (hoac chua biet may dang chay gi)."""
    published = session.scalar(
        select(ModelRelease.version).where(ModelRelease.status == ReleaseStatus.PUBLISHED)
    )
    if published is None:
        return False
    running = session.scalars(select(DeviceOtaStatus.current_version)).all()
    return not running or any(version != published for version in running)


def request_update() -> dict[str, Any]:
    """Goi Pi mot lan; tra ve ket qua cho giao dien."""
    return machine.update_model()


def request_update_with_retry(
    *,
    attempts: int = RETRY_ATTEMPTS,
    delay: float = RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Goi lai khi Pi con ban (vua xong me). Dung khi da bat dau, may tat hoac loi khac."""
    result: dict[str, Any] = {'state': 'busy'}
    for attempt in range(attempts):
        if attempt:
            sleep(delay)
        result = machine.update_model()
        if result['state'] != 'busy':
            break
    logger.info('Cap nhat model sau khi ket thuc me: %s', result)
    return result


def request_update_in_background() -> None:
    if not machine.is_enabled():
        return
    threading.Thread(target=request_update_with_retry, daemon=True, name='model-sync').start()
