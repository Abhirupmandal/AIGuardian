"""Configuration schemas for temporal feature extraction."""

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import DimensionName

DEFAULT_WINDOWS_SECONDS: tuple[int, ...] = (300, 900, 1800)


class DimensionWindowConfig(BaseModel):
    """Per-dimension lookback window configuration in elapsed seconds."""

    model_config = ConfigDict(extra="forbid")

    windows_seconds: tuple[int, ...] = Field(default=DEFAULT_WINDOWS_SECONDS)


class FeatureConfig(BaseModel):
    """Configuration for deterministic temporal feature extraction."""

    model_config = ConfigDict(extra="forbid")

    windows_seconds: tuple[int, ...] = Field(default=DEFAULT_WINDOWS_SECONDS)
    per_dimension_windows: dict[DimensionName, DimensionWindowConfig] = Field(default_factory=dict)
    rel_change_min_denom: float = Field(default=0.01, gt=0.0)
    rel_change_clip: float = Field(default=5.0, gt=0.0)
    slope_deadzone: float = Field(default=1e-4, ge=0.0)
    volatility_floor: float = Field(default=0.01, gt=0.0)
    simultaneous_rising_delta: float = Field(default=0.02, ge=0.0)

    def windows_for(self, dimension: DimensionName) -> tuple[int, ...]:
        if dimension in self.per_dimension_windows:
            return self.per_dimension_windows[dimension].windows_seconds
        return self.windows_seconds
