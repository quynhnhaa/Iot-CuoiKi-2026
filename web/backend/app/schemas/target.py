from datetime import datetime

from pydantic import BaseModel, ConfigDict, model_validator


CODE_MAX, NAME_MAX, LABEL_MAX = 64, 255, 64


def clean_target_fields(code: str, name: str, recognition_label: str | None, note: str | None) -> dict:
    """Bo khoang trang dau/cuoi; Ma va Ten bat buoc; o tuy chon de trong thanh None.

    Dung chung cho POST /targets (JSON) va /targets/with-images (form). Loi -> ValueError
    voi cau tieng Viet de hien thang cho nguoi dung.
    """
    code, name = (code or '').strip(), (name or '').strip()
    label = (recognition_label or '').strip() or None
    note = (note or '').strip() or None
    if not code:
        raise ValueError('Mã mẫu chuẩn là bắt buộc')
    if not name:
        raise ValueError('Tên mẫu chuẩn là bắt buộc')
    if len(code) > CODE_MAX:
        raise ValueError(f'Mã tối đa {CODE_MAX} ký tự')
    if len(name) > NAME_MAX:
        raise ValueError(f'Tên tối đa {NAME_MAX} ký tự')
    if label and len(label) > LABEL_MAX:
        raise ValueError(f'Nhãn AI tối đa {LABEL_MAX} ký tự')
    return {'code': code, 'name': name, 'recognition_label': label, 'note': note}


class TargetBase(BaseModel):
    code: str
    name: str
    recognition_label: str | None = None
    note: str | None = None


class TargetCreate(TargetBase):
    @model_validator(mode='after')
    def _clean(self) -> 'TargetCreate':
        cleaned = clean_target_fields(self.code, self.name, self.recognition_label, self.note)
        for key, value in cleaned.items():
            object.__setattr__(self, key, value)
        return self


class TargetRead(TargetBase):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    image_count: int
    cover_image_id: int | None = None


class TargetImageRead(BaseModel):
    """Anh mau cua mot loai thuoc. Khong tra ten luu tru tren dia."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    original_name: str
    created_at: datetime
