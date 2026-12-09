"""Bang luu yeu cau train model AI giua Web Server va May GPU Worker."""
from datetime import datetime
from enum import Enum

from sqlalchemy import ForeignKey, Index, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utcnow


class TrainingJobStatus(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    DONE = 'done'
    FAILED = 'failed'
    CANCELLED = 'cancelled'


class TrainingRecognizer(str, Enum):
    """Model nhan dien co the train va chay bang NCNN tren goi Pi 4 (model/deploy/pi4_ncnn)."""

    DINOV2_SMALL = 'dinov2_small'
    CONVNEXT_FEMTO = 'convnext_femto'
    CONVNEXT_NANO = 'convnext_nano'


DEFAULT_TRAINING_RECOGNIZER = TrainingRecognizer.DINOV2_SMALL


class TrainingJob(Base):
    __tablename__ = 'training_jobs'
    __table_args__ = (
        Index(
            'uq_training_jobs_active_version',
            'target_version',
            unique=True,
            sqlite_where=text("status IN ('pending', 'running')"),
            postgresql_where=text("status IN ('pending', 'running')"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    target_version: Mapped[str] = mapped_column(String(64))
    status: Mapped[TrainingJobStatus] = mapped_column(String(16), default=TrainingJobStatus.PENDING)
    note: Mapped[str | None] = mapped_column(Text, default=None)
    recognizer: Mapped[str] = mapped_column(
        String(32),
        default=DEFAULT_TRAINING_RECOGNIZER.value,
        server_default=DEFAULT_TRAINING_RECOGNIZER.value,
    )
    requested_by: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    worker_user_id: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    release_id: Mapped[int | None] = mapped_column(ForeignKey('model_releases.id'), default=None)
    log: Mapped[str | None] = mapped_column(Text, default=None)
    # JSON danh sach id loai thuoc duoc chon de train. NULL = moi loai co anh (job cu,
    # hoac client khong gui target_ids). Doc qua app.services.training_targets.
    target_ids_json: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(default=None)
    last_seen_at: Mapped[datetime | None] = mapped_column(default=None)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)
