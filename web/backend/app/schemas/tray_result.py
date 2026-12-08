from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class TrayCount(BaseModel):
    """Mot nhan AI va so vien cua nhan do trong mot khay."""

    label: str = Field(min_length=1, max_length=128)
    count: int = Field(gt=0)


class TrayObject(BaseModel):
    """Mot vien may da nhan ra trong khay (muc "Tung vien").

    ``bbox`` = [x, y, rong, cao] theo ti le 0-1 cua anh chot khay, de giao dien cat vien tu anh.
    """

    id: int = Field(ge=1)
    label: str | None = Field(default=None, max_length=128)
    confidence: float | None = Field(default=None, ge=0, le=1)
    defect: str | None = Field(default=None, max_length=32)
    p_defect: float | None = Field(default=None, ge=0, le=1)
    bbox: list[float] | None = Field(default=None, min_length=4, max_length=4)

    @field_validator('bbox')
    @classmethod
    def _bbox_in_image(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return value
        x, y, w, h = value
        if min(value) < 0 or w <= 0 or h <= 0 or x + w > 1.0001 or y + h > 1.0001:
            raise ValueError('bbox phai nam trong anh (ti le 0-1)')
        return value


class TrayResultIn(BaseModel):
    """Snapshot day du cua mot khay; gui lai se thay the snapshot cu."""

    # Rong = may da dem va khay khong co vien nao (khac voi chua gui ket qua).
    counts: list[TrayCount] = Field(max_length=100)
    image_path: str | None = Field(default=None, max_length=512)
    # None = may cu khong gui tung vien (giao dien chi hien so luong).
    objects: list[TrayObject] | None = Field(default=None, max_length=500)


class TrayResultRead(TrayResultIn):
    tray_number: int
    created_at: datetime
    updated_at: datetime
