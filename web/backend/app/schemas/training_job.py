from datetime import datetime

from pydantic import BaseModel, Field

from app.models.training_job import DEFAULT_TRAINING_RECOGNIZER, TrainingJobStatus, TrainingRecognizer


class TrainingJobCreate(BaseModel):
    target_version: str = Field(..., min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=1000)
    recognizer: TrainingRecognizer = DEFAULT_TRAINING_RECOGNIZER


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
