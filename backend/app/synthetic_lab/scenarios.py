"""Scenario configuration and ground-truth label schemas for synthetic data generation."""

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.common import DimensionName, RiskLevel


class IncidentCategory(StrEnum):
    """All ten required synthetic telemetry & incident taxonomy categories."""

    NORMAL_OPERATION = "normal_operation"
    GRADUAL_DATA_DRIFT = "gradual_data_drift"
    SUDDEN_DATA_DRIFT = "sudden_data_drift"
    MODEL_PERFORMANCE_DEGRADATION = "model_performance_degradation"
    FAIRNESS_VIOLATION = "fairness_violation"
    SECURITY_ANOMALY = "security_anomaly"
    OPERATIONAL_DEGRADATION = "operational_degradation"
    COMBINED_MULTI_DIMENSIONAL = "combined_multi_dimensional"
    RECOVERY_PERIOD = "recovery_period"
    MISSING_NOISY_DELAYED = "missing_noisy_delayed"


class RecoverySpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recovery_type: Literal["none", "step", "exponential"] = "exponential"
    half_life_seconds: float = Field(default=300.0, gt=0.0)
    recovery_completion_threshold: float = Field(default=0.10, gt=0.0, lt=1.0)


class QualityPerturbationSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dropout_rate: float = Field(default=0.0, ge=0.0, le=0.95)
    noise_std: float = Field(default=0.0, ge=0.0, le=0.5)
    max_delay_seconds: int = Field(default=0, ge=0, le=86400)


class ScenarioConfig(BaseModel):
    """Reproducible configuration for a chronological synthetic telemetry sequence."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str = Field(..., min_length=2, max_length=64)
    category: IncidentCategory
    seed: int = Field(..., ge=0)
    system_id: uuid.UUID
    start_time: datetime
    end_time: datetime
    step_seconds: int = Field(default=60, ge=1, le=3600)
    precursor_seconds: int = Field(default=0, ge=0, le=3600)
    incident_start: datetime | None = None
    incident_end: datetime | None = None
    affected_dimensions: list[DimensionName] = Field(default_factory=list)
    severity: RiskLevel = RiskLevel.LOW
    expected_monitoring_behavior: str = Field(..., min_length=3)
    recovery_characteristics: RecoverySpec = Field(default_factory=RecoverySpec)
    quality_perturbation: QualityPerturbationSpec | None = None

    @model_validator(mode="after")
    def validate_temporal_bounds(self) -> "ScenarioConfig":
        for attr in ("start_time", "end_time", "incident_start", "incident_end"):
            val = getattr(self, attr)
            if val is not None and val.tzinfo is None:
                setattr(self, attr, val.replace(tzinfo=UTC))

        if self.end_time <= self.start_time:
            raise ValueError("end_time must be strictly after start_time.")

        if self.incident_start is not None and self.incident_end is not None:
            if self.incident_end < self.incident_start:
                raise ValueError("incident_end must be >= incident_start.")
            if self.incident_start < self.start_time or self.incident_end > self.end_time:
                raise ValueError("Incident interval must fall within [start_time, end_time].")
            if self.precursor_seconds > 0:
                from datetime import timedelta

                if (
                    self.incident_start - timedelta(seconds=self.precursor_seconds)
                    < self.start_time
                ):
                    raise ValueError("incident_start - precursor_seconds must be >= start_time.")
            if self.precursor_seconds > 0:
                from datetime import timedelta

                pre_start = self.incident_start - timedelta(seconds=self.precursor_seconds)
                if pre_start < self.start_time:
                    raise ValueError(
                        "incident_start - precursor_seconds must be >= start_time."
                    )
        return self


class GroundTruthLabel(BaseModel):
    """Ground-truth label emitted alongside each telemetry event (never inside raw_metrics)."""

    event_index: int
    event_id: uuid.UUID
    timestamp: datetime
    scenario_id: str
    source_scenario_ids: list[str]
    system_id: uuid.UUID
    incident_id: str | None = None
    is_system_incident: bool
    is_telemetry_quality_event: bool
    incident_phase: Literal["normal", "onset", "active", "recovery", "quality_degraded"]
    incident_category: IncidentCategory
    affected_dimensions: list[DimensionName]
    severity: RiskLevel
