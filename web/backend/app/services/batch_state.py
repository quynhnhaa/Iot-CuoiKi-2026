"""Chuyen trang thai cua mot me dem.

Dat o day vi co hai duong vao: nguoi van hanh bam tren web, va lenh
start/pause/stop gui tu dashboard ThingsBoard. Hai duong phai di qua dung mot
bang chuyen trang thai, neu khong thi mot hom nao do chung se lech nhau.
"""
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.models import Batch, BatchStatus
from app.services import machine, model_sync

# Chuyen trang thai hop le; khong cho nhay tuy y tu bat ky dashboard nao.
#
# PAUSED di duoc sang DONE: tam dung chi co nghia la may ngung nhan vien, khong
# phai la me chua duoc phep ket thuc. Nguoi van hanh dung lai de xem khay, thay
# da du, thi phai ket thuc duoc ngay — bat ho chay tiep roi moi dung duoc, hoac
# huy ca me, la hai lua chon deu sai.
#
# DONE va ABORTED la hai cua cuoi: mot me da chot thi khong mo lai, vi so dem
# cua no co the da duoc ghi di noi khac.
ALLOWED_TRANSITIONS: dict[BatchStatus, set[BatchStatus]] = {
    BatchStatus.PENDING: {BatchStatus.RUNNING, BatchStatus.ABORTED},
    BatchStatus.RUNNING: {BatchStatus.PAUSED, BatchStatus.DONE, BatchStatus.ABORTED},
    BatchStatus.PAUSED: {BatchStatus.RUNNING, BatchStatus.DONE, BatchStatus.ABORTED},
    BatchStatus.DONE: set(),
    BatchStatus.ABORTED: set(),
}


class InvalidTransition(Exception):
    """Trang thai dich khong di duoc tu trang thai hien tai."""


def apply_status(batch: Batch, target: BatchStatus, session: Session) -> Batch:
    current = BatchStatus(batch.status)
    if target != current and target not in ALLOWED_TRANSITIONS[current]:
        raise InvalidTransition(
            f'Khong the chuyen trang thai {current.value} -> {target.value}'
        )
    changed = target != current

    # May dem chua tam dung giua chu trinh duoc: bam Bat dau lai se chay lai tu dau
    # va ghi de ket qua khay. Co may thi chi cho Ket thuc hoac Huy.
    if changed and target is BatchStatus.PAUSED and machine.is_enabled():
        raise InvalidTransition('Máy đếm chưa hỗ trợ tạm dừng; dùng Kết thúc hoặc Huỷ mẻ')

    # Bat dau: may phai nhan lenh truoc, khong thi giu nguyen trang thai
    # (machine.start raise MachineError, chua ghi gi vao DB).
    if changed and target is BatchStatus.RUNNING:
        machine.start(batch.id)
        # Pi da nhan lenh va khoa cap nhat model cho me: ghi phien ban tam (ban current sap nap).
        # Khay dau tien xac nhan lai bang ban Pi da nap that.
        batch.model_version = machine.running_model_version(loaded=False) or batch.model_version

    now = datetime.now(timezone.utc)
    if target is BatchStatus.RUNNING and batch.started_at is None:
        batch.started_at = now
    if target in (BatchStatus.DONE, BatchStatus.ABORTED):
        batch.finished_at = now
    batch.status = target
    session.commit()
    session.refresh(batch)

    # Dung / huy: luon doi trang thai, bao may sau; may loi khong chan nguoi van hanh.
    if changed and target in (BatchStatus.PAUSED, BatchStatus.DONE, BatchStatus.ABORTED):
        machine.stop(batch.id)
    # Me vua ket thuc: neu co model moi dang cho thi bao Pi cap nhat (Pi tu choi khi dang chay me).
    if changed and target in (BatchStatus.DONE, BatchStatus.ABORTED) and model_sync.needs_update(session):
        model_sync.request_update_in_background()
    return batch
