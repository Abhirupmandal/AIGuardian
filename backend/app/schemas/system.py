"""AI System registration and configuration schemas."""

import math
import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.common import DimensionName

WEIGHT_KEYS = tuple(f"weight_{d.value}" for d in DimensionName)


POSITIVE_THRESHOLD_KEYS = (
    "drift_psi_critical",
    "drift_psi_outlier_upper",
    "performance_latency_outlier_upper_ms",
    "security_injection_critical",
)


class SystemCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: str = Field(..., min_length=2, max_length=128)
    model_version: str = Field(..., min_length=1, max_length=64)
    environment: Literal["dev", "staging", "prod"] = "prod"
    risk_tier: Literal["low", "medium", "high", "critical"] = "high"
    baseline_config: dict[str, float] = Field(default_factory=dict)
    thresholds_config: dict[str, float] = Field(default_factory=dict)

    @field_validator("baseline_config", "thresholds_config")
    @classmethod
    def validate_finite_values(cls, mapping: dict[str, float]) -> dict[str, float]:
        for key, val in mapping.items():
            if not math.isfinite(val):
                raise ValueError(f"Configuration value for '{key}' must be finite.")
        return mapping

    @field_validator("thresholds_config")
    @classmethod
    def validate_dimension_weights(cls, mapping: dict[str, float]) -> dict[str, float]:
        for tkey in POSITIVE_THRESHOLD_KEYS:
            if tkey in mapping and mapping[tkey] <= 0.0:
                raise ValueError(f"Threshold '{tkey}' must be strictly positive (> 0.0).")

        provided_weights = {k: mapping[k] for k in WEIGHT_KEYS if k in mapping}
        if not provided_weights:
            return mapping

        for key, weight in provided_weights.items():
            if weight < 0.0 or weight > 1.0:
                raise ValueError(f"Dimension weight '{key}' must be between 0.0 and 1.0.")

        total = sum(provided_weights.values())
        if total <= 0.0:
            raise ValueError("Configured dimension weights must sum to a positive value.")
        if len(provided_weights) == len(WEIGHT_KEYS) and abs(total - 1.0) > 0.01:
            raise ValueError(f"All five dimension weights must sum to 1.0 (got {total:.4f}).")
        return mapping


class SystemResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    slug: str
    name: str
    model_version: str
    environment: str
    risk_tier: str
    baseline_config: dict[str, float]
    thresholds_config: dict[str, float]
    is_active: bool
    created_at: datetime
    updated_at: datetime
