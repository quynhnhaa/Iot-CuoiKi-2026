"""Kiem tra mot so phien ban model da tung duoc dung hay chua.

OTA tren Pi va model_sync.needs_update chi so SO PHIEN BAN (khong so noi dung goi): neu Pi dang chay
v1.1.0 cu ma admin xoa goi roi xuat ban mot goi v1.1.0 khac, Pi coi nhu da o ban moi nhat va giu model
cu. Vi vay khong cho dung lai mot so phien ban da tung ton tai, ke ca khi goi da bi xoa.
"""
from __future__ import annotations

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.models import DeviceOtaStatus, ModelRelease, TrainingJob, TrainingJobStatus


def version_reuse_reason(session: Session, version: str) -> str | None:
    """Ly do khong dung duoc so phien ban nay (de bao loi 409), hoac None neu dung duoc."""
    if session.scalar(select(ModelRelease.id).where(ModelRelease.version == version)) is not None:
        return f'Phiên bản model "{version}" đã tồn tại trong danh sách phát hành'
    active = session.scalar(
        select(TrainingJob.id).where(
            TrainingJob.target_version == version,
            TrainingJob.status.in_((TrainingJobStatus.PENDING, TrainingJobStatus.RUNNING)),
        )
    )
    if active is not None:
        return f'Đang có yêu cầu train chưa hoàn tất cho phiên bản "{version}"'
    done = session.scalar(
        select(TrainingJob.id).where(
            TrainingJob.target_version == version, TrainingJob.status == TrainingJobStatus.DONE
        )
    )
    if done is not None:
        # Job train xong da tao goi cho so nay (goi co the da bi xoa): dung lai se lam Pi bo qua ban moi.
        return (
            f'Phiên bản "{version}" đã từng được train (yêu cầu #{done}), kể cả khi gói đã bị xoá. '
            'Hãy dùng số phiên bản mới (vd tăng số cuối) để Raspberry Pi nhận ra bản mới.'
        )
    on_device = session.scalar(
        select(DeviceOtaStatus.id).where(
            or_(DeviceOtaStatus.current_version == version, DeviceOtaStatus.target_version == version)
        )
    )
    if on_device is not None:
        return (
            f'Raspberry Pi đã từng nhận phiên bản "{version}". '
            'Hãy dùng số phiên bản mới để máy nhận ra bản mới.'
        )
    return None
