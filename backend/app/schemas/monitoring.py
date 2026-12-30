"""Schemas for Tier 1 Open Source Telemetry & Risk Normalization endpoints."""

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.engines.normalization import AssessmentStatus
from app.schemas.common import DimensionName, RiskLevel


class DriftAssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reference_data: list[dict[str, Any]] = Field(..., min_length=1)
    current_data: list[dict[str, Any]] = Field(..., min_length=1)
    features: list[str] | None = None
    normalization_strategy: Literal["hybrid", "drifted_share", "distance"] = "hybrid"


class PerformanceAssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_data: list[dict[str, Any]] = Field(..., min_length=1)
    reference_data: list[dict[str, Any]] | None = None
    metric_name: Literal["roc_auc", "accuracy", "f1", "log_loss", "brier_score", "error_rate"] = (
        "roc_auc"
    )
    baseline_value: float | None = None
    max_drop_tolerance: float | None = Field(default=None, gt=0.0, le=1.0)


class FairnessAssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data: list[dict[str, Any]] = Field(..., min_length=1)
    sensitive_feature_col: str = Field(default="sensitive_attribute", min_length=1)
    y_pred_col: str = Field(default="y_pred", min_length=1)
    y_true_col: str = Field(default="y_true", min_length=1)
    metric_name: Literal["demographic_parity_difference", "equalized_odds_difference"] = (
        "demographic_parity_difference"
    )
    max_tolerance: float | None = Field(default=None, gt=0.0, le=1.0)


class SecurityAssessmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    current_data: list[dict[str, Any]] = Field(..., min_length=1)
    reference_data: list[dict[str, Any]] | None = None
    features: list[str] | None = None
    algorithm: Literal["ecod", "iforest"] = "ecod"
    contamination: float | None = Field(default=None, gt=0.0, lt=0.5)
    score_threshold: float | None = None


class Tier1MonitorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drift: DriftAssessmentInput | None = None
    performance: PerformanceAssessmentInput | None = None
    fairness: FairnessAssessmentInput | None = None
    security: SecurityAssessmentInput | None = None
    include_operational: bool = True
    persist_snapshot: bool = True
    run_in_background: bool = False


class DimensionAssessmentResponse(BaseModel):
    dimension: DimensionName
    risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    metric_name: str
    metric_value: float | None = None
    baseline_value: float | None = None
    status: AssessmentStatus
    timestamp: datetime
    evidence: dict[str, Any] = Field(default_factory=dict)
    findings: list[str] = Field(default_factory=list)


class Tier1MonitorResponse(BaseModel):
    system_id: uuid.UUID
    status: Literal["completed", "scheduled"]
    overall_risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    risk_level: RiskLevel | None = None
    snapshot_id: uuid.UUID | None = None
    assessments: dict[DimensionName, DimensionAssessmentResponse] = Field(default_factory=dict)


class OperationalHealthResponse(BaseModel):
    assessment: DimensionAssessmentResponse
