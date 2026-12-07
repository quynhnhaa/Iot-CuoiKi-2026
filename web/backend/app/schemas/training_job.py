from datetime import datetime

from pydantic import BaseModel, Field

from app.models.training_job import TrainingJobStatus


class TrainingJobCreate(BaseModel):
    target_version: str = Field(..., min_length=1, max_length=64)
    note: str | None = Field(default=None, max_length=1000)


class TrainingJobFail(BaseModel):
    log: str = Field(..., min_length=1, max_length=4000)


class TrainingJobRead(BaseModel):
    id: int
    target_version: str
    status: TrainingJobStatus
    note: str | None
    release_id: int | None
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
    dataset_url: str
    status_url: str
    complete_url: str
    fail_url: str
    targets: list[TrainingDatasetTarget]
