"""Strict Pydantic v2 contracts for GlobalExplanation and LocalExplanation."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class FeatureAttribution(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_name: str
    bucket: str
    temporal_window: str | None = None
    raw_value: float | None = None
    transformed_value: float | None = None
    is_missing: bool
    contribution: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class ModelAttributionSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_space: Literal["risk_score", "log_odds", "probability", "raw_margin"]
    base_value: float
    raw_model_output: float
    predicted_score: float = Field(..., ge=0.0, le=1.0)
    top_features: list[FeatureAttribution]
    bucket_signed_contributions: dict[str, float]
    bucket_abs_contributions: dict[str, float]


class MonitoringContextSection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    primary_dimension: str | None = None
    secondary_dimension: str | None = None
    active_dimension_scores: dict[str, float | None]
    elevated_temporal_indicators: list[str]


class DataReliabilitySection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_quality_score: float = Field(..., ge=0.0, le=1.0)
    missing_dimensions: list[str]
    has_degraded_dimensions: bool
    missing_feature_count: int = Field(..., ge=0)


class LocalExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "2.4.1"
    explainer_version: str
    model_family: str
    ablation_id: str
    timestamp: datetime
    alert_threshold: float
    is_alert: bool
    model_attribution: ModelAttributionSection
    monitoring_context: MonitoringContextSection
    data_reliability: DataReliabilitySection
    summary_text: str
    attribution_disclaimer: str = (
        "Feature attributions reflect statistical model association, not causal root cause."
    )


class GlobalFeatureImportance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature_name: str
    bucket: str
    temporal_window: str | None = None
    mean_abs_contribution: float = Field(..., ge=0.0)
    signed_mean_contribution: float
    importance_share: float = Field(..., ge=0.0, le=1.0)
    coefficient_abs: float | None = Field(default=None, ge=0.0)


class GlobalExplanation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = "2.4.1"
    explainer_version: str
    model_family: str
    ablation_id: str
    output_space: Literal["risk_score", "log_odds", "probability", "raw_margin"]
    evaluation_split: str
    sample_count: int = Field(..., ge=1)
    top_features: list[GlobalFeatureImportance]
    bucket_abs_contributions: dict[str, float]
    bucket_signed_contributions: dict[str, float]
    window_abs_contributions: dict[str, float]
