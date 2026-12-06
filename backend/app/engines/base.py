"""Shared engine contracts, context, normalization helpers, and registry."""

from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, Protocol

from app.schemas.common import DimensionName, EngineStatus, RiskLevel


def clamp01(value: float) -> float:
    """Clamp a numeric value to [0.0, 1.0]."""
    return max(0.0, min(1.0, value))


def score_to_severity(score: float | None) -> RiskLevel:
    """Map a normalized [0.0, 1.0] risk score to a discrete RiskLevel."""
    if score is None:
        return RiskLevel.UNKNOWN
    if score < 0.25:
        return RiskLevel.LOW
    if score < 0.50:
        return RiskLevel.MEDIUM
    if score < 0.75:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


def extract_metric_values(
    events: list[dict[str, Any]],
    dimension: DimensionName,
    field_name: str,
) -> list[float]:
    """Extract non-null float values for a dimension sub-metric across raw_metrics payloads."""
    values: list[float] = []
    for raw in events:
        dim_block = raw.get(dimension.value)
        if isinstance(dim_block, dict):
            val = dim_block.get(field_name)
            if val is not None:
                values.append(float(val))
    return values


def mean_or_none(values: list[float]) -> float | None:
    """Return arithmetic mean or None if empty."""
    return round(fmean(values), 6) if values else None


def build_availability(
    available_names: list[str],
    expected_names: tuple[str, ...],
) -> dict[str, Any]:
    """Build standardized measurement availability metadata."""
    missing = [name for name in expected_names if name not in available_names]
    ratio = round(len(available_names) / len(expected_names), 4) if expected_names else 0.0
    return {
        "available_indicators": len(available_names),
        "expected_indicators": len(expected_names),
        "availability_ratio": ratio,
        "missing_indicators": missing,
    }


@dataclass(frozen=True)
class EngineContext:
    """Immutable evaluation context passed to each independent monitoring engine."""

    system_id: str
    baseline_config: dict[str, float]
    thresholds_config: dict[str, float]
    raw_events: list[dict[str, Any]]
    artifact_refs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DimensionEvaluation:
    """Normalized risk output produced by a single monitoring engine."""

    dimension: DimensionName
    risk_score: float | None
    severity: RiskLevel
    status: EngineStatus
    indicator_coverage: float
    confidence: float | None
    engine_version: str
    indicators: dict[str, float | None]
    findings: list[str]
    measurement_availability: dict[str, Any] = field(default_factory=dict)
    outliers_clipped: int = 0
    normalization_metadata: dict[str, Any] = field(default_factory=dict)


def insufficient_data_evaluation(
    dimension: DimensionName,
    engine_version: str,
    reason: str,
    expected_names: tuple[str, ...] = (),
) -> DimensionEvaluation:
    """Standardized degraded/insufficient-data response when metrics are absent."""
    return DimensionEvaluation(
        dimension=dimension,
        risk_score=None,
        severity=RiskLevel.UNKNOWN,
        status=EngineStatus.INSUFFICIENT_DATA,
        indicator_coverage=0.0,
        confidence=None,
        engine_version=engine_version,
        indicators={},
        findings=[reason],
        measurement_availability=build_availability([], expected_names),
        outliers_clipped=0,
        normalization_metadata={},
    )


class MonitoringEngine(Protocol):
    """Protocol implemented by every independent monitoring engine."""

    dimension: DimensionName
    version: str

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation: ...


class EngineRegistry:
    """Registry holding independent monitoring engines keyed by DimensionName."""

    def __init__(self) -> None:
        self._engines: dict[DimensionName, MonitoringEngine] = {}

    def register(self, engine: MonitoringEngine) -> None:
        self._engines[engine.dimension] = engine

    def all_engines(self) -> list[MonitoringEngine]:
        return list(self._engines.values())


def build_default_registry() -> EngineRegistry:
    """Instantiate registry with the five primary AI Guardian monitoring engines."""
    from app.engines.drift import DriftEngine
    from app.engines.fairness import FairnessEngine
    from app.engines.operational_health import OperationalHealthEngine
    from app.engines.performance import PerformanceEngine
    from app.engines.security import SecurityEngine

    registry = EngineRegistry()
    registry.register(DriftEngine())
    registry.register(PerformanceEngine())
    registry.register(FairnessEngine())
    registry.register(SecurityEngine())
    registry.register(OperationalHealthEngine())
    return registry
