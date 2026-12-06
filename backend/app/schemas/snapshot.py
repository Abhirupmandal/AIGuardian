"""Metric Snapshot response and evaluation request schemas."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import DimensionName, EngineStatus, RiskLevel


class DimensionScoreSummary(BaseModel):
    risk_score: float | None = Field(default=None, ge=0.0, le=1.0)
    severity: RiskLevel
    status: EngineStatus
    confidence: float = Field(..., ge=0.0, le=1.0)
    engine_version: str


class EvaluateSnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_minutes: int = Field(default=60, ge=1, le=10080)


class MetricSnapshotResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    system_id: uuid.UUID
    snapshot_timestamp: datetime
    window_start: datetime
    window_end: datetime
    sample_count: int
    overall_risk_score: float | None
    risk_level: RiskLevel
    has_degraded_dimensions: bool
    dimension_scores: dict[DimensionName, DimensionScoreSummary]
    dimension_details: dict[str, Any]
    data_quality_summary: dict[str, Any]
    engine_versions: dict[str, str]


class SnapshotHistoryResponse(BaseModel):
    system_id: uuid.UUID
    total: int
    items: list[MetricSnapshotResponse]
