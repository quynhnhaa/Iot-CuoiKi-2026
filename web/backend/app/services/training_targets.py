"""Loai thuoc ma mot yeu cau train duoc dung.

Mot cho duy nhat quyet dinh: claim (danh sach gui worker), dataset.zip va kiem tra nhan
khi worker nop goi deu goi vao day, de ba noi luon cung mot tap loai thuoc.
"""
from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import Target, TargetImage, TrainingJob


def target_label(target: Target) -> str:
    """Nhan lop model hoc cho loai thuoc: giong train_pi4_recognizer.read_dataset."""
    return (target.recognition_label or '').strip() or (target.code or '').strip()


def encode_target_ids(ids: list[int]) -> str:
    return json.dumps(sorted(set(ids)))


def parse_target_selection(job: TrainingJob) -> tuple[list[int] | None, bool]:
    """(danh sach id, doc_hong). None = moi loai co anh.

    Gia tri hong (sua tay): tra [] de khong train nham ca kho, va bao doc_hong=True de
    giao dien noi dung su that thay vi "loai da bi xoa".
    """
    if job.target_ids_json is None:
        return None, False
    try:
        raw = json.loads(job.target_ids_json)
    except ValueError:
        return [], True
    if not isinstance(raw, list) or any(not isinstance(i, int) or isinstance(i, bool) for i in raw):
        return [], True
    return sorted(set(raw)), False


def job_target_ids(job: TrainingJob) -> list[int] | None:
    return parse_target_selection(job)[0]


def image_counts(session: Session, cutoff: datetime | None = None) -> dict[int, int]:
    """So anh mau moi loai, chi tinh anh tao truoc cutoff (moc worker nhan job) neu co."""
    stmt = select(TargetImage.target_id, func.count(TargetImage.id))
    if cutoff is not None:
        stmt = stmt.where(TargetImage.created_at <= cutoff)
    return {int(k): int(v) for k, v in session.execute(stmt.group_by(TargetImage.target_id)).all()}


def job_targets(session: Session, job: TrainingJob) -> list[tuple[Target, int]]:
    """(loai thuoc, so anh) se dua vao dataset cua job: loai duoc chon, con ton tai, co anh."""
    counts = image_counts(session, job.started_at)
    selected = job_target_ids(job)
    stmt = select(Target).order_by(Target.id)
    if selected is not None:
        stmt = stmt.where(Target.id.in_(selected))
    return [(t, counts[t.id]) for t in session.scalars(stmt).all() if counts.get(t.id, 0) > 0]
