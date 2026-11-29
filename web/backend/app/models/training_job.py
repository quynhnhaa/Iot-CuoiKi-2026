"""Bang luu yeu cau train model AI giua Web Server va May GPU Worker."""
from datetime import datetime
from enum import Enum

from sqlalchemy import ForeignKey, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utcnow


class TrainingJobStatus(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    DONE = 'done'
    FAILED = 'failed'


class TrainingJob(Base):
    __tablename__ = 'training_jobs'

    id: Mapped[int] = mapped_column(primary_key=True)
    target_version: Mapped[str] = mapped_column(String(64))
    status: Mapped[TrainingJobStatus] = mapped_column(String(16), default=TrainingJobStatus.PENDING)
    note: Mapped[str | None] = mapped_column(Text, default=None)
    requested_by: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    worker_user_id: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    release_id: Mapped[int | None] = mapped_column(ForeignKey('model_releases.id'), default=None)
    log: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(default=None)
    finished_at: Mapped[datetime | None] = mapped_column(default=None)
