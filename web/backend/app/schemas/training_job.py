from datetime import datetime

from pydantic import BaseModel, Field

from app.models.training_job import DEFAULT_TRAINING_RECOGNIZER, TrainingJobStatus, TrainingRecognizer

MAX_TRAINING_TARGETS = 500


class TrainingJobCreate(BaseModel):
    target_version: str = Field(..., min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=1000)
    recognizer: TrainingRecognizer = DEFAULT_TRAINING_RECOGNIZER
    # Loai thuoc duoc train. Bo trong (None) = moi loai co anh mau, nhu truoc khi co popup chon.
    target_ids: list[int] | None = Field(default=None, max_length=MAX_TRAINING_TARGETS)


class TrainingJobTarget(BaseModel):
    """Mot loai thuoc cua job: label la nhan lop model se hoc (recognition_label, trong thi ma)."""

    id: int
    code: str
    label: str


class TrainingJobFail(BaseModel):
    log: str = Field(..., min_length=1, max_length=4000)


class TrainingJobReleaseSummary(BaseModel):
    """Tom tat goi model ma job tao ra, de bang lich su train hien ket qua ngay."""

    id: int
    version: str
    status: str
    gate_status: str
    publishable: bool
    # So canh bao cua Quality Gate (khong tinh canh bao pham vi do an luon co).
    warning_count: int
    accuracy: float | None = None
    macro_f1: float | None = None
    min_per_class_f1: float | None = None
    min_per_class_label: str | None = None
    sample_count: int | None = None


class TrainingJobRead(BaseModel):
    id: int
    target_version: str
    status: TrainingJobStatus
    note: str | None
    recognizer: TrainingRecognizer
    # None = job lay moi loai co anh (job cu); loai da bi xoa sau do khong hien.
    targets: list[TrainingJobTarget] | None = None
    # Loai da chon nhung khong con trong CSDL (khong hien trong targets).
    missing_target_count: int = 0
    # Danh sach luu trong job khong doc duoc: job khong lay loai nao.
    targets_unreadable: bool = False
    release_id: int | None
    release: TrainingJobReleaseSummary | None = None
    log: str | None
    log_truncated: bool = False
    created_at: datetime
    started_at: datetime | None
    last_seen_at: datetime | None = None
    finished_at: datetime | None


class TrainingDatasetTarget(BaseModel):
    id: int
    code: str
    name: str
    recognition_label: str | None
    image_count: int


class TrainingJobStatusRead(BaseModel):
    id: int
    status: TrainingJobStatus


class TrainingJobClaimRead(BaseModel):
    id: int
    target_version: str
    note: str | None
    recognizer: TrainingRecognizer
    dataset_url: str
    status_url: str
    complete_url: str
    fail_url: str
    targets: list[TrainingDatasetTarget]
