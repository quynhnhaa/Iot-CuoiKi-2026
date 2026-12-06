"""Thong bao trong ung dung.

Mot thong bao hoac gui cho dung mot nguoi (`recipient_user_id`), hoac phat
chung (`recipient_user_id` trong). Thong bao phat chung co the gioi han theo
vai tro (`audience_role`), vi du chi admin moi can biet mot job train hong.

Trang thai "da doc" nam o bang rieng: mot thong bao phat chung co nhieu nguoi
doc, nen khong the la mot cot tren chinh thong bao.
"""
from datetime import datetime
from enum import Enum

from sqlalchemy import ForeignKey, Index, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, utcnow


class NotificationLevel(str, Enum):
    INFO = 'info'
    SUCCESS = 'success'
    WARNING = 'warning'
    ERROR = 'error'


class Notification(Base):
    __tablename__ = 'notifications'
    __table_args__ = (Index('ix_notifications_recipient', 'recipient_user_id', 'id'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    # Ten su kien dang 'training.requested'; giao dien khong phu thuoc vao no.
    kind: Mapped[str] = mapped_column(String(48))
    level: Mapped[NotificationLevel] = mapped_column(String(16), default=NotificationLevel.INFO)
    title: Mapped[str] = mapped_column(String(200))
    message: Mapped[str] = mapped_column(Text)
    # Duong dan trong giao dien, vi du '/model-releases'.
    link: Mapped[str | None] = mapped_column(String(255), default=None)

    recipient_user_id: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    audience_role: Mapped[str | None] = mapped_column(String(16), default=None)
    # Ai gay ra su kien; giao dien dung de khong hien toast cho chinh nguoi do.
    actor_user_id: Mapped[int | None] = mapped_column(ForeignKey('users.id'), default=None)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class NotificationRead(Base):
    __tablename__ = 'notification_reads'

    notification_id: Mapped[int] = mapped_column(
        ForeignKey('notifications.id', ondelete='CASCADE'), primary_key=True
    )
    user_id: Mapped[int] = mapped_column(ForeignKey('users.id'), primary_key=True)
    read_at: Mapped[datetime] = mapped_column(default=utcnow)
