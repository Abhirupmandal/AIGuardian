"""Telemetry ingestion, validation, and data-quality schemas."""

import math
import uuid
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.schemas.common import SyntheticScenario, TelemetrySource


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


class TelemetryIngestItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_id: uuid.UUID
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    schema_version: str = Field(default="1.0.0", min_length=1, max_length=16)
    source: TelemetrySource = TelemetrySource.LIVE
    metrics: TelemetryMetricsPayload

    @field_validator("timestamp")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class TelemetryIngestBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    events: list[TelemetryIngestItem] = Field(..., min_length=1, max_length=500)


class TelemetryQualityReport(BaseModel):
    event_id: uuid.UUID
    data_quality_score: float
    missing_fields: list[str]
    quality_flags: dict[str, float | int | bool]


class TelemetryIngestResponse(BaseModel):
    batch_id: uuid.UUID
    ingested_count: int
    avg_quality_score: float
    events: list[TelemetryQualityReport]


class SyntheticGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_id: uuid.UUID
    scenario: SyntheticScenario = SyntheticScenario.NORMAL
    count: int = Field(default=10, ge=1, le=200)
    seed: int = Field(default=42, ge=0)
    evaluate_after_ingest: bool = True
