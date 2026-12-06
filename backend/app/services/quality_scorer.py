"""Telemetry data-quality assessment and missing-field tracking."""

from dataclasses import dataclass
from datetime import UTC, datetime

from app.schemas.telemetry import TelemetryIngestItem

EXPECTED_DIMENSION_FIELDS: dict[str, tuple[str, ...]] = {
    "drift": ("feature_psi", "prediction_drift_js", "covariate_shift_score"),
    "performance": ("accuracy", "latency_p95_ms", "error_rate", "avg_confidence"),
    "fairness": ("demographic_parity_diff", "equalized_odds_diff", "disparate_impact_ratio"),
    "security": (
        "prompt_injection_rate",
        "adversarial_evasion_rate",
        "data_exfiltration_attempt_rate",
        "unauthorized_access_rate",
    ),
    "operational_health": (
        "availability_ratio",
        "cpu_saturation_ratio",
        "memory_saturation_ratio",
        "dependency_timeout_rate",
    ),
}


@dataclass(frozen=True)
class QualityAssessment:
    """Computed data-quality indicators for a single telemetry event."""

    data_quality_score: float
    missing_fields: list[str]
    quality_flags: dict[str, float | int | bool]


def assess_telemetry_quality(
    item: TelemetryIngestItem, reference_now: datetime | None = None
) -> QualityAssessment:
    """Compute completeness, freshness, and validity indicators without mutating raw metrics."""
    now = reference_now or datetime.now(UTC)
    metrics_dict = item.metrics.model_dump(mode="python")

    total_expected = 0
    present_count = 0
    missing_fields: list[str] = []

    for dim_name, fields in EXPECTED_DIMENSION_FIELDS.items():
        dim_payload = metrics_dict.get(dim_name)
        for field_name in fields:
            total_expected += 1
            if dim_payload is None or dim_payload.get(field_name) is None:
                missing_fields.append(f"{dim_name}.{field_name}")
            else:
                present_count += 1

    completeness_ratio = present_count / total_expected if total_expected else 0.0
    validity_ratio = 1.0  # Pydantic already rejected out-of-range / non-finite values

    age_seconds = max(0.0, (now - item.timestamp).total_seconds())
    # Full freshness within 1 hour; linear decay down to 0.0 at 24 hours
    freshness_score = max(0.0, min(1.0, 1.0 - max(0.0, age_seconds - 3600.0) / 82800.0))

    overall = round(0.60 * completeness_ratio + 0.25 * validity_ratio + 0.15 * freshness_score, 4)
    flags: dict[str, float | int | bool] = {
        "completeness_ratio": round(completeness_ratio, 4),
        "validity_ratio": validity_ratio,
        "freshness_score": round(freshness_score, 4),
        "age_seconds": round(age_seconds, 2),
        "missing_count": len(missing_fields),
        "is_stale": age_seconds > 3600.0,
    }
    return QualityAssessment(
        data_quality_score=overall,
        missing_fields=missing_fields,
        quality_flags=flags,
    )
