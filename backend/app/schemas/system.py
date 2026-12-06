"""AI System registration and configuration schemas."""

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SystemCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(..., min_length=2, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")
    name: str = Field(..., min_length=2, max_length=128)
    model_version: str = Field(..., min_length=1, max_length=64)
    environment: Literal["dev", "staging", "prod"] = "prod"
    risk_tier: Literal["low", "medium", "high", "critical"] = "high"
    baseline_config: dict[str, float] = Field(default_factory=dict)
    thresholds_config: dict[str, float] = Field(default_factory=dict)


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
