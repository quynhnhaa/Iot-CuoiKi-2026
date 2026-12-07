"""Tao va doc thong bao trong ung dung.

`notify` chi them ban ghi vao session, KHONG commit: thong bao duoc ghi cung
giao dich voi su kien sinh ra no. Su kien bi rollback thi thong bao cung mat,
nen khong bao gio co thong bao ve mot viec da khong xay ra.
"""
from sqlalchemy import and_, exists, func, or_, select
from sqlalchemy.orm import Session
from sqlalchemy.sql import ColumnElement

from app.models import Notification, NotificationLevel, NotificationRead, Role, User

TITLE_MAX = 200
MESSAGE_MAX = 2000


def notify(
    session: Session,
    *,
    kind: str,
    title: str,
    message: str,
    level: NotificationLevel = NotificationLevel.INFO,
    link: str | None = None,
    recipient_id: int | None = None,
    audience_role: Role | None = None,
    actor_id: int | None = None,
) -> Notification:
    """Them mot thong bao vao session.

    - `recipient_id`: gui rieng cho mot nguoi.
    - khong co `recipient_id`: phat chung; `audience_role` gioi han theo vai tro,
      de trong la moi tai khoan nguoi dung.
    """
    notification = Notification(
        kind=kind,
        level=level,
        title=title[:TITLE_MAX],
        message=message[:MESSAGE_MAX],
        link=link,
        recipient_user_id=recipient_id,
        audience_role=None if recipient_id is not None or audience_role is None else audience_role.value,
        actor_user_id=actor_id,
    )
    session.add(notification)
    return notification


def visible_to(user: User) -> ColumnElement[bool]:
    """Dieu kien loc cac thong bao ma `user` duoc thay.

    Thong bao phat chung co truoc khi tai khoan duoc tao thi khong hien: nguoi
    moi vao khong can mot hang thong bao cu ve nhung viec ho khong chung kien.
    """
    broadcast = and_(
        Notification.recipient_user_id.is_(None),
        or_(Notification.audience_role.is_(None), Notification.audience_role == Role(user.role).value),
        Notification.created_at >= user.created_at,
    )
    return or_(Notification.recipient_user_id == user.id, broadcast)


def _is_read_by(user: User) -> ColumnElement[bool]:
    return exists().where(
        NotificationRead.notification_id == Notification.id,
        NotificationRead.user_id == user.id,
    )


def list_for(
    session: Session, user: User, *, after_id: int | None, limit: int
) -> list[tuple[Notification, bool]]:
    """Thong bao moi nhat truoc, kem co da doc hay chua."""
    statement = select(Notification, _is_read_by(user)).where(visible_to(user))
    if after_id is not None:
        statement = statement.where(Notification.id > after_id)
    rows = session.execute(statement.order_by(Notification.id.desc()).limit(limit)).all()
    return [(row[0], bool(row[1])) for row in rows]


def unread_count(session: Session, user: User) -> int:
    return session.scalar(
        select(func.count(Notification.id)).where(visible_to(user), ~_is_read_by(user))
    ) or 0


def mark_read(session: Session, user: User, notification_id: int) -> bool:
    """Tra ve False neu thong bao khong ton tai hoac khong danh cho nguoi nay."""
    found = session.scalar(
        select(Notification.id).where(Notification.id == notification_id, visible_to(user))
    )
    if found is None:
        return False
    if session.get(NotificationRead, (notification_id, user.id)) is None:
        session.add(NotificationRead(notification_id=notification_id, user_id=user.id))
        session.commit()
    return True


def mark_all_read(session: Session, user: User) -> int:
    unread_ids = session.scalars(
        select(Notification.id).where(visible_to(user), ~_is_read_by(user))
    ).all()
    session.add_all(
        NotificationRead(notification_id=notification_id, user_id=user.id)
        for notification_id in unread_ids
    )
    session.commit()
    return len(unread_ids)
