from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.models.model_release import DeviceOtaState, ReleaseStatus


class ModelReleaseRead(BaseModel):
    id: int
    version: str
    status: ReleaseStatus
    filename: str
    sha256: str
    size_bytes: int
    changelog: str | None
    manifest: dict[str, Any]
    uploaded_by_username: str | None = None
    published_by_username: str | None = None
    created_at: datetime
    published_at: datetime | None


class DeviceLatestModelRead(BaseModel):
    version: str
    sha256: str
    size_bytes: int
    download_url: str
    manifest: dict[str, Any]
    published_at: datetime | None


class DeviceOtaReport(BaseModel):
    current_version: str | None = Field(default=None, max_length=64)
    target_version: str | None = Field(default=None, max_length=64)
    state: DeviceOtaState
    last_error: str | None = Field(default=None, max_length=2000)


class DeviceOtaStatusRead(BaseModel):
    machine_user_id: int
    machine_username: str
    current_version: str | None
    target_version: str | None
    state: DeviceOtaState
    last_error: str | None
    updated_at: datetime | None
