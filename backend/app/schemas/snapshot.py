"""Metric Snapshot response and evaluation request schemas (Contract v1.3.0)."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import DimensionName, EngineStatus, RiskLevel


class DimensionScoreSummary(BaseModel):
    risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    severity: RiskLevel
    status: EngineStatus
    indicator_coverage: float = Field(..., ge=0.0, le=1.0)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    engine_version: str


class EvaluateSnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_minutes: int = Field(default=60, ge=1, le=10080)


class MetricSnapshotResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    system_id: uuid.UUID
    schema_version: str
    calculation_version: str
    snapshot_timestamp: datetime
    window_start: datetime
    window_end: datetime
    sample_count: int
    overall_risk_score: float | None
    risk_level: RiskLevel
    data_quality_score: float
    has_degraded_dimensions: bool
    missing_dimensions: list[str]
    dimension_weights: dict[str, float]
    dimension_scores: dict[DimensionName, DimensionScoreSummary]
    dimension_details: dict[str, Any]
    measurement_availability: dict[str, Any]
    normalization_metadata: dict[str, Any]
    data_quality_summary: dict[str, Any]
    source_event_ids: list[str]
    engine_versions: dict[str, str]


class SnapshotHistoryResponse(BaseModel):
    system_id: uuid.UUID
    total: int
    items: list[MetricSnapshotResponse]
