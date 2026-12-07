from datetime import datetime

from pydantic import BaseModel

from app.models.notification import NotificationLevel


class NotificationItem(BaseModel):
    id: int
    kind: str
    level: NotificationLevel
    title: str
    message: str
    link: str | None
    created_at: datetime
    is_read: bool
    # Chinh nguoi dang xem gay ra su kien nay.
    is_own: bool


class NotificationList(BaseModel):
    items: list[NotificationItem]
    unread_count: int
