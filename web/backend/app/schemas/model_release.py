from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.models.model_release import DeviceOtaState, ReleaseStatus

QualityGateStatus = Literal['passed', 'failed', 'demo']


class QualityGateMetrics(BaseModel):
    accuracy: float | None = None
    macro_f1: float | None = None
    min_per_class_f1: float | None = None
    min_per_class_label: str | None = None
    per_class_f1: dict[str, float] = Field(default_factory=dict)
    per_class_support: dict[str, int] = Field(default_factory=dict)
    recognizer: str | None = None
    evaluated_classes: list[str] = Field(default_factory=list)
    sample_count: int | None = None
    dataset_id: str | None = None
    dataset_fingerprint: str | None = None
    verifier_status: str = 'not_included'
    unknown_false_accept_rate: float | None = None
    fixed_components_compatible: bool | None = None


class QualityGateDelta(BaseModel):
    baseline_version: str
    accuracy: float
    macro_f1: float
    min_per_class_f1: float | None = None


class QualityGateResult(BaseModel):
    status: QualityGateStatus
    bundle_kind: Literal['production', 'demo']
    deployment_scope: str = 'academic_experiment_only'
    publishable: bool
    is_rollback: bool = False
    comparison_comparable: bool | None = None
    metrics: QualityGateMetrics = Field(default_factory=QualityGateMetrics)
    delta: QualityGateDelta | None = None
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    # Lop thuoc ban dang chay co ma ban nay khong co; khac rong thi xuat ban can xac nhan.
    dropped_targets: list[str] = Field(default_factory=list)


class ModelReleaseRead(BaseModel):
    id: int
    version: str
    status: ReleaseStatus
    filename: str
    sha256: str
    size_bytes: int
    changelog: str | None
    manifest: dict[str, Any]
    quality_gate: QualityGateResult
    uploaded_by_username: str | None = None
    published_by_username: str | None = None
    created_at: datetime
    published_at: datetime | None
    # Ket qua goi Pi cap nhat ngay sau khi xuat ban (chi co trong response cua publish).
    pi_update: dict[str, Any] | None = None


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
