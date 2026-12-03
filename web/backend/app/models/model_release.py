"""Bang quan ly phien ban model AI (OTA) va trang thai cap nhat cua Raspberry Pi."""
from datetime import datetime
from enum import Enum

from sqlalchemy import ForeignKey, Index, Integer, String, Text, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, utcnow


class ReleaseStatus(str, Enum):
    DRAFT = 'draft'
    PUBLISHED = 'published'
    ARCHIVED = 'archived'


class DeviceOtaState(str, Enum):
    IDLE = 'idle'
    DOWNLOADING = 'downloading'
    VERIFYING = 'verifying'
    APPLIED = 'applied'
    ROLLED_BACK = 'rolled_back'
    FAILED = 'failed'


class ModelRelease(Base):
    __tablename__ = 'model_releases'
    __table_args__ = (
        Index(
            'uq_model_releases_single_published',
            'status',
            unique=True,
            sqlite_where=text("status = 'published'"),
            postgresql_where=text("status = 'published'"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    status: Mapped[ReleaseStatus] = mapped_column(String(16), default=ReleaseStatus.DRAFT)
    filename: Mapped[str] = mapped_column(String(255))
    stored_name: Mapped[str] = mapped_column(String(128), unique=True)
    sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(Integer)
    manifest_json: Mapped[str] = mapped_column(Text)
    changelog: Mapped[str | None] = mapped_column(Text, default=None)
    uploaded_by: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    published_by: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    published_at: Mapped[datetime | None] = mapped_column(default=None)


class DeviceOtaStatus(Base):
    __tablename__ = 'device_ota_status'

    id: Mapped[int] = mapped_column(primary_key=True)
    machine_user_id: Mapped[int] = mapped_column(ForeignKey('users.id'), unique=True)
    current_version: Mapped[str | None] = mapped_column(String(64), default=None)
    target_version: Mapped[str | None] = mapped_column(String(64), default=None)
    state: Mapped[DeviceOtaState] = mapped_column(String(32), default=DeviceOtaState.IDLE)
    last_error: Mapped[str | None] = mapped_column(Text, default=None)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    machine_user: Mapped['User'] = relationship()  # noqa: F821
