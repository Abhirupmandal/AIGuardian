"""Formal normalization rules, outlier clipping, and reusable risk normalization layer."""

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from app.schemas.common import DimensionName, EngineStatus, RiskLevel


class AssessmentStatus(StrEnum):
    """Explicit assessment execution status for Tier 1 monitoring."""

    COMPLETED = "completed"
    INSUFFICIENT_DATA = "insufficient_data"
    UNAVAILABLE = "unavailable"
    FAILED = "failed"


@dataclass(frozen=True)
class NormalizationRule:
    """Documents input range, unit, transformation formula, and outlier bounds."""

    indicator: str
    unit: str
    input_range: str
    formula: str
    outlier_upper_bound: float | None = None


def validate_finite(value: float, name: str = "value") -> float:
    """Ensure a numeric value is finite (not NaN or Inf)."""
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return float(value)


def validate_and_clip_score(score: float) -> float:
    """Validate finiteness and clip a normalized risk score to [0.0, 1.0]."""
    finite = validate_finite(score, "risk_score")
    return round(max(0.0, min(1.0, finite)), 6)


def normalize_higher_is_better(
    baseline: float,
    current: float,
    max_drop_tolerance: float,
) -> float:
    """Normalize drop for higher-is-better metrics (e.g. ROC-AUC, accuracy).

    risk = clip((baseline - current) / max_drop_tolerance, 0, 1)
    """
    b = validate_finite(baseline, "baseline")
    c = validate_finite(current, "current")
    tol = validate_finite(max_drop_tolerance, "max_drop_tolerance")
    if tol <= 0.0:
        raise ValueError(f"max_drop_tolerance must be > 0, got {tol}.")
    return validate_and_clip_score((b - c) / tol)


def normalize_lower_is_better(
    baseline: float,
    current: float,
    max_increase_tolerance: float,
) -> float:
    """Normalize degradation for lower-is-better metrics (e.g. log_loss, error_rate).

    risk = clip((current - baseline) / max_increase_tolerance, 0, 1)
    """
    b = validate_finite(baseline, "baseline")
    c = validate_finite(current, "current")
    tol = validate_finite(max_increase_tolerance, "max_increase_tolerance")
    if tol <= 0.0:
        raise ValueError(f"max_increase_tolerance must be > 0, got {tol}.")
    return validate_and_clip_score((c - b) / tol)


def normalize_metric_aware(
    baseline: float,
    current: float,
    tolerance: float,
    higher_is_better: bool = True,
) -> float:
    """Metric-aware normalization supporting both higher-is-better and lower-is-better metrics."""
    if higher_is_better:
        return normalize_higher_is_better(baseline, current, tolerance)
    return normalize_lower_is_better(baseline, current, tolerance)


def normalize_magnitude(value: float, max_tolerance: float) -> float:
    """Normalize absolute magnitude (e.g. demographic parity difference) to [0.0, 1.0]."""
    v = validate_finite(value, "value")
    tol = validate_finite(max_tolerance, "max_tolerance")
    if tol <= 0.0:
        raise ValueError(f"max_tolerance must be > 0, got {tol}.")
    return validate_and_clip_score(abs(v) / tol)


def normalize_proportion(numerator: int | float, denominator: int | float) -> float:
    """Normalize a ratio (e.g. drifted_cols/total_cols or anomalous/total) to [0.0, 1.0]."""
    num = validate_finite(float(numerator), "numerator")
    den = validate_finite(float(denominator), "denominator")
    if den <= 0.0:
        raise ValueError(f"denominator must be > 0, got {den}.")
    if num < 0.0:
        raise ValueError(f"numerator must be >= 0, got {num}.")
    return validate_and_clip_score(num / den)


def normalize_operational_risk(
    error_rate: float,
    p95_ms: float,
    sla_ms: float,
    cpu_ratio: float | None = None,
    ram_ratio: float | None = None,
    include_resource_policy: bool = False,
    cpu_threshold: float = 0.85,
    ram_threshold: float = 0.85,
    resource_weight: float = 0.20,
) -> float:
    """Compute operational risk: 0.5 * error_rate + 0.5 * clip(p95_ms / sla_ms, 0, 1).

    CPU and RAM utilization are incorporated only when include_resource_policy=True.
    """
    err = validate_and_clip_score(validate_finite(error_rate, "error_rate"))
    p95 = validate_finite(p95_ms, "p95_ms")
    sla = validate_finite(sla_ms, "sla_ms")
    if p95 < 0.0:
        raise ValueError(f"p95_ms must be >= 0, got {p95}.")
    if sla <= 0.0:
        raise ValueError(f"sla_ms must be > 0, got {sla}.")

    base_risk = 0.5 * err + 0.5 * validate_and_clip_score(p95 / sla)

    if not include_resource_policy:
        return validate_and_clip_score(base_risk)

    w = validate_and_clip_score(validate_finite(resource_weight, "resource_weight"))
    resource_risks: list[float] = []
    if cpu_ratio is not None:
        cpu = validate_and_clip_score(validate_finite(cpu_ratio, "cpu_ratio"))
        denom = max(1.0 - cpu_threshold, 1e-6)
        resource_risks.append(validate_and_clip_score((cpu - cpu_threshold) / denom))
    if ram_ratio is not None:
        ram = validate_and_clip_score(validate_finite(ram_ratio, "ram_ratio"))
        denom = max(1.0 - ram_threshold, 1e-6)
        resource_risks.append(validate_and_clip_score((ram - ram_threshold) / denom))

    if not resource_risks:
        return validate_and_clip_score(base_risk)

    resource_component = sum(resource_risks) / len(resource_risks)
    combined = (1.0 - w) * base_risk + w * resource_component
    return validate_and_clip_score(combined)


def assessment_status_to_engine_status(
    status: AssessmentStatus,
    indicator_coverage: float = 1.0,
) -> EngineStatus:
    """Map Tier 1 AssessmentStatus to existing EngineStatus contract."""
    if status == AssessmentStatus.COMPLETED:
        return EngineStatus.OK if indicator_coverage >= 1.0 else EngineStatus.DEGRADED
    return EngineStatus.INSUFFICIENT_DATA


def _score_to_risk_level(score: float | None) -> RiskLevel:
    if score is None:
        return RiskLevel.UNKNOWN
    if score < 0.25:
        return RiskLevel.LOW
    if score < 0.50:
        return RiskLevel.MEDIUM
    if score < 0.75:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


@dataclass(frozen=True)
class StructuredRiskAssessment:
    """Common structured risk assessment produced by Tier 1 monitoring components."""

    dimension: DimensionName
    risk_score: float | None
    metric_name: str
    metric_value: float | None
    baseline_value: float | None
    status: AssessmentStatus
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))
    evidence: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    normalization_metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status == AssessmentStatus.COMPLETED:
            if self.risk_score is None:
                raise ValueError("COMPLETED assessment must have a non-null risk_score.")
            object.__setattr__(self, "risk_score", validate_and_clip_score(self.risk_score))
        else:
            object.__setattr__(self, "risk_score", None)

    def to_dimension_evaluation(
        self,
        engine_version: str,
        indicators: dict[str, float | None] | None = None,
        indicator_coverage: float = 1.0,
        measurement_availability: dict[str, Any] | None = None,
    ) -> Any:
        """Convert to DimensionEvaluation for SnapshotService compatibility."""
        from app.engines.base import DimensionEvaluation

        cov = indicator_coverage if self.status == AssessmentStatus.COMPLETED else 0.0
        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=round(self.risk_score, 4) if self.risk_score is not None else None,
            severity=_score_to_risk_level(self.risk_score),
            status=assessment_status_to_engine_status(self.status, cov),
            indicator_coverage=cov,
            confidence=None,
            engine_version=engine_version,
            indicators=indicators or {self.metric_name: self.metric_value},
            findings=list(self.findings),
            measurement_availability=measurement_availability or {},
            outliers_clipped=0,
            normalization_metadata={
                **self.normalization_metadata,
                "assessment_status": self.status.value,
                "metric_name": self.metric_name,
                "metric_value": self.metric_value,
                "baseline_value": self.baseline_value,
                "timestamp": self.timestamp.isoformat(),
                "evidence": self.evidence,
            },
        )


def clip_outliers(
    values: list[float],
    lower: float | None = None,
    upper: float | None = None,
) -> tuple[list[float], int]:
    """Winsorize extreme values to [lower, upper] and return (clipped_values, clipped_count)."""
    if not values:
        return [], 0

    clipped: list[float] = []
    count = 0
    for v in values:
        new_v = v
        if lower is not None and new_v < lower:
            new_v = lower
        if upper is not None and new_v > upper:
            new_v = upper
        if new_v != v:
            count += 1
        clipped.append(new_v)
    return clipped, count
