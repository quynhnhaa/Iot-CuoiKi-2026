"""Thong bao trong ung dung cua nguoi dang dang nhap.

Giao dien hoi dinh ky `GET /notifications?after_id=<id moi nhat da co>` de lay
phan moi; khong co kenh day (websocket) nen backend khong giu ket noi nao.
"""
from datetime import timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from app.api.deps import require_reader
from app.db import get_session
from app.models import User
from app.schemas.notification import NotificationItem, NotificationList
from app.services import notifications as service

router = APIRouter(prefix='/notifications', tags=['notifications'])


@router.get('', response_model=NotificationList)
def list_notifications(
    after_id: int | None = Query(default=None, ge=0),
    limit: int = Query(default=30, ge=1, le=100),
    user: User = Depends(require_reader),
    session: Session = Depends(get_session),
) -> NotificationList:
    rows = service.list_for(session, user, after_id=after_id, limit=limit)
    return NotificationList(
        items=[
            NotificationItem(
                id=item.id,
                kind=item.kind,
                level=item.level,
                title=item.title,
                message=item.message,
                link=item.link,
                # SQLite tra ve moc khong co mui gio; gan UTC de trinh duyet khong
                # doc nham thanh gio dia phuong.
                created_at=(
                    item.created_at.replace(tzinfo=timezone.utc)
                    if item.created_at.tzinfo is None
                    else item.created_at
                ),
                is_read=is_read,
                is_own=item.actor_user_id == user.id,
            )
            for item, is_read in rows
        ],
        unread_count=service.unread_count(session, user),
    )


@router.post('/read-all', status_code=status.HTTP_204_NO_CONTENT)
def mark_all_read(
    user: User = Depends(require_reader),
    session: Session = Depends(get_session),
) -> Response:
    service.mark_all_read(session, user)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post('/{notification_id}/read', status_code=status.HTTP_204_NO_CONTENT)
def mark_read(
    notification_id: int,
    user: User = Depends(require_reader),
    session: Session = Depends(get_session),
) -> Response:
    if not service.mark_read(session, user, notification_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, 'Không tìm thấy thông báo')
    return Response(status_code=status.HTTP_204_NO_CONTENT)
