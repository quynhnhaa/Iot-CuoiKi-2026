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
# Xuat ban luc Pi dang cap nhat ban khac / dang tat: thu lai lau hon (OTA tai + self-test mat vai phut).
PUBLISH_RETRY_ATTEMPTS = 40
PUBLISH_RETRY_DELAY_SECONDS = 15.0
RETRY_STATES = frozenset({'busy', 'offline'})

_lock = threading.Lock()
_worker: threading.Thread | None = None
_pending: tuple[int, float] | None = None


def needs_update(session: Session) -> bool:
    """Co ban dang phat hanh ma may chua chay (hoac chua biet may dang chay gi)."""
    published = session.scalar(
        select(ModelRelease.version).where(ModelRelease.status == ReleaseStatus.PUBLISHED)
    )
    if published is None:
        return False
    running = session.scalars(select(DeviceOtaStatus.current_version)).all()
    return not running or any(version != published for version in running)


def request_update_with_retry(
    *,
    attempts: int = RETRY_ATTEMPTS,
    delay: float = RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Goi lai khi Pi con ban hoac chua ket noi duoc. Dung khi da bat dau, bi tat (disabled) hoac loi khac."""
    result: dict[str, Any] = {'state': 'busy'}
    for attempt in range(attempts):
        if attempt:
            sleep(delay)
        result = machine.update_model()
        if result['state'] not in RETRY_STATES:
            break
    logger.info('Cap nhat model (thu lai): %s', result)
    return result


def _run_worker(attempts: int, delay: float, sleep: Callable[[float], None]) -> None:
    global _worker, _pending
    while True:
        result: dict[str, Any] = {}
        try:
            result = request_update_with_retry(attempts=attempts, delay=delay, sleep=sleep)
        except Exception:  # noqa: BLE001 - luong nen khong duoc chet lang
            logger.exception('Loi khi goi Pi cap nhat model')
        with _lock:
            # Da khoi dong duoc OTA: cac yeu cau den truoc do (vd me ket thuc) da duoc dap ung, vi OTA
            # hoi /latest luc chay nen lay dung ban dang phat hanh moi nhat. Bo luot chay them, khong
            # thi Pi chay OTA them 1 lan vo ich va tu choi bat dau me trong luc do.
            if result.get('state') == 'started':
                _pending = None
            if _pending is None:
                _worker = None
                return
            attempts, delay = _pending
            _pending = None


def request_update_in_background(
    *,
    attempts: int = RETRY_ATTEMPTS,
    delay: float = RETRY_DELAY_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Goi Pi o luong nen, chi 1 luong mot luc. Dang co luong chay thi ghi nhan de chay them 1 dot
    sau khi no xong (khong mo them luong). True neu vua mo luong moi."""
    global _worker, _pending
    if not machine.is_enabled():
        return False
    with _lock:
        if _worker is not None:
            if _pending is None or _pending[0] * _pending[1] < attempts * delay:
                _pending = (attempts, delay)
            return False
        _worker = threading.Thread(
            target=_run_worker, args=(attempts, delay, sleep), daemon=True, name='model-sync'
        )
        _worker.start()
        return True


def request_update_now_or_later() -> dict[str, Any]:
    """Xuat ban / quay lai / nut "Cap nhat lai may": goi Pi ngay; Pi ban hoac tat thi tu goi lai o nen."""
    result = machine.update_model()
    if result['state'] in RETRY_STATES:
        request_update_in_background(attempts=PUBLISH_RETRY_ATTEMPTS, delay=PUBLISH_RETRY_DELAY_SECONDS)
        result['retrying'] = True
    return result
