"""Snapshot ket qua AI cua mot khay trong me dem."""
from datetime import datetime

from sqlalchemy import ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, utcnow


class TrayResult(Base):
    """Moi khay chi giu ket qua AI moi nhat.

    ``counts_json`` la mang ``[{"label": "...", "count": n}]`` do AI gui.
    ``correct`` / ``wrong`` / ``broken``: ket luan so voi mau cua me, backend tinh
    luc nhan ket qua (app/services/tray_verdict.py) va luu lai de trang me, thong ke,
    CSV dung chung mot con so.
    """

    __tablename__ = 'tray_results'
    __table_args__ = (UniqueConstraint('batch_id', 'tray_number', name='uq_tray_result_batch_tray'),)

    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey('batches.id'))
    tray_number: Mapped[int] = mapped_column(Integer)
    counts_json: Mapped[str] = mapped_column(Text)
    image_path: Mapped[str | None] = mapped_column(String(512), default=None)
    # Mang tung vien may gui kem (nhan, do tin cay, loi, bbox ti le 0-1); NULL = may khong gui.
    objects_json: Mapped[str | None] = mapped_column(Text, default=None)
    correct: Mapped[int] = mapped_column(Integer, default=0, server_default='0')
    wrong: Mapped[int] = mapped_column(Integer, default=0, server_default='0')
    broken: Mapped[int] = mapped_column(Integer, default=0, server_default='0')
    created_at: Mapped[datetime] = mapped_column(default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(default=utcnow, onupdate=utcnow)

    batch: Mapped['Batch'] = relationship(back_populates='tray_results')  # noqa: F821
