"""Telemetry ingestion, validation, and data-quality schemas (Contract v1.1.0)."""

import math
import uuid
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.common import SyntheticScenario, TelemetrySource

MAX_CLOCK_SKEW_SECONDS = 300


def _validate_finite(value: float | None) -> float | None:
    if value is not None and not math.isfinite(value):
        raise ValueError("Metric value must be finite (no NaN or Infinity).")
    return value


class DriftMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_psi: float | None = Field(default=None, ge=0.0)
    prediction_drift_js: float | None = Field(default=None, ge=0.0, le=1.0)
    covariate_shift_score: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        return _validate_finite(v)


class PerformanceMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    latency_p95_ms: float | None = Field(default=None, ge=0.0)
    error_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    avg_confidence: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        return _validate_finite(v)


class FairnessMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    demographic_parity_diff: float | None = Field(default=None, ge=0.0, le=1.0)
    equalized_odds_diff: float | None = Field(default=None, ge=0.0, le=1.0)
    disparate_impact_ratio: float | None = Field(default=None, ge=0.0, le=2.0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        return _validate_finite(v)


class SecurityMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_injection_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    adversarial_evasion_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    data_exfiltration_attempt_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    unauthorized_access_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        return _validate_finite(v)


class OperationalHealthMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    availability_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    cpu_saturation_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    memory_saturation_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    dependency_timeout_rate: float | None = Field(default=None, ge=0.0, le=1.0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, v: float | None) -> float | None:
        return _validate_finite(v)


class TelemetryMetricsPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drift: DriftMetrics | None = None
    performance: PerformanceMetrics | None = None
    fairness: FairnessMetrics | None = None
    security: SecurityMetrics | None = None
    operational_health: OperationalHealthMetrics | None = None

    @model_validator(mode="after")
    def require_at_least_one_dimension(self) -> "TelemetryMetricsPayload":
        if not any(
            [self.drift, self.performance, self.fairness, self.security, self.operational_health]
        ):
            raise ValueError("At least one monitoring dimension must be provided.")
        return self


class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str | None = Field(default=None, min_length=1, max_length=64)
    model_version: str | None = Field(default=None, min_length=1, max_length=64)


class SourceInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_type: TelemetrySource = TelemetrySource.LIVE
    collector_id: str = Field(default="rest-api", min_length=1, max_length=64)
    channel: str = Field(default="http", min_length=1, max_length=32)


class TelemetryContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    environment: str | None = Field(default=None, max_length=32)
    region: str | None = Field(default=None, max_length=32)
    deployment_id: str | None = Field(default=None, max_length=64)
    tags: dict[str, str] = Field(default_factory=dict)


class TelemetryIngestItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: uuid.UUID | None = None
    system_id: uuid.UUID
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    schema_version: str = Field(
        default="1.1.0", min_length=5, max_length=16, pattern=r"^\d+\.\d+\.\d+$"
    )
    source: TelemetrySource = TelemetrySource.LIVE
    model_info: ModelInfo | None = None
    source_info: SourceInfo | None = None
    context: TelemetryContext | None = None
    metrics: TelemetryMetricsPayload

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_and_no_future_skew(cls, value: datetime) -> datetime:
        utc_ts = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        if utc_ts > datetime.now(UTC) + timedelta(seconds=MAX_CLOCK_SKEW_SECONDS):
            raise ValueError(
                f"Telemetry timestamp cannot be more than {MAX_CLOCK_SKEW_SECONDS}s in the future."
            )
        return utc_ts


class TelemetryIngestBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[TelemetryIngestItem] = Field(..., min_length=1, max_length=500)


class TelemetryQualityReport(BaseModel):
    event_id: uuid.UUID
    client_event_id: uuid.UUID | None = None
    data_quality_score: float
    is_duplicate: bool = False
    missing_fields: list[str]
    quality_flags: dict[str, float | int | bool]


class TelemetryIngestResponse(BaseModel):
    batch_id: uuid.UUID
    ingested_count: int
    duplicate_count: int = 0
    has_inconsistent_timestamps: bool = False
    avg_quality_score: float
    events: list[TelemetryQualityReport]


class SyntheticGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_id: uuid.UUID
    scenario: SyntheticScenario = SyntheticScenario.NORMAL
    count: int = Field(default=10, ge=1, le=200)
    seed: int = Field(default=42, ge=0)
    evaluate_after_ingest: bool = True
