from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.models.batch import BatchStatus


class BatchCreate(BaseModel):
    target_id: int
    # De trong = dem mo. Co so thi day chi la dich de nhin, khong phai mot
    # cai cua: cham den so do me van nhan tiep su kien.
    requested_count: int | None = Field(default=None, gt=0)
    operator: str | None = None
    note: str | None = None


class BatchTotals(BaseModel):
    """Tong ca me tu ket qua khay: dung thuoc / sai thuoc / vien be (backend da tinh va luu)."""

    correct: int
    wrong: int
    broken: int
    total: int


class BatchRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    target_id: int
    requested_count: int | None
    status: BatchStatus
    operator: str | None
    note: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    model_version: str | None = None


class BatchDetail(BatchRead):
    totals: BatchTotals


class BatchStatusUpdate(BaseModel):
    status: BatchStatus
