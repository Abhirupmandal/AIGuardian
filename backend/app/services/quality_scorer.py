"""Telemetry data-quality assessment, duplicate hashing, and timestamp consistency."""

import hashlib
import json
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


def compute_payload_hash(item: TelemetryIngestItem) -> str:
    """Compute deterministic SHA-256 hash over system_id, timestamp, and metrics."""
    canonical = json.dumps(
        {
            "system_id": str(item.system_id),
            "timestamp": item.timestamp.astimezone(UTC).isoformat(),
            "metrics": item.metrics.model_dump(mode="json"),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def detect_inconsistent_batch_timestamps(items: list[TelemetryIngestItem]) -> bool:
    """Detect out-of-order timestamps or >24h spread within a single ingestion batch."""
    if len(items) < 2:
        return False
    timestamps = [item.timestamp for item in items]
    is_non_monotonic = any(timestamps[i] < timestamps[i - 1] for i in range(1, len(timestamps)))
    spread_seconds = (max(timestamps) - min(timestamps)).total_seconds()
    return is_non_monotonic or spread_seconds > 86400.0


def assess_telemetry_quality(
    item: TelemetryIngestItem,
    reference_now: datetime | None = None,
    is_duplicate: bool = False,
    has_inconsistent_timestamp: bool = False,
) -> QualityAssessment:
    """Compute completeness, dimension coverage, freshness, and reliability flags."""
    now = reference_now or datetime.now(UTC)
    metrics_dict = item.metrics.model_dump(mode="python")

    total_expected = 0
    present_count = 0
    covered_dimensions = 0
    missing_fields: list[str] = []

    for dim_name, fields in EXPECTED_DIMENSION_FIELDS.items():
        dim_payload = metrics_dict.get(dim_name)
        dim_has_any = False
        for field_name in fields:
            total_expected += 1
            if dim_payload is None or dim_payload.get(field_name) is None:
                missing_fields.append(f"{dim_name}.{field_name}")
            else:
                present_count += 1
                dim_has_any = True
        if dim_has_any:
            covered_dimensions += 1

    completeness_ratio = present_count / total_expected if total_expected else 0.0
    dimension_coverage_ratio = covered_dimensions / len(EXPECTED_DIMENSION_FIELDS)
    validity_ratio = 1.0  # Pydantic already rejected out-of-range / non-finite values

    age_seconds = max(0.0, (now - item.timestamp).total_seconds())
    freshness_score = max(0.0, min(1.0, 1.0 - max(0.0, age_seconds - 3600.0) / 82800.0))

    raw_score = (
        0.50 * completeness_ratio
        + 0.15 * dimension_coverage_ratio
        + 0.20 * validity_ratio
        + 0.15 * freshness_score
    )
    if is_duplicate:
        raw_score *= 0.50
    if has_inconsistent_timestamp:
        raw_score *= 0.85

    overall = round(max(0.0, min(1.0, raw_score)), 4)
    flags: dict[str, float | int | bool] = {
        "completeness_ratio": round(completeness_ratio, 4),
        "dimension_coverage_ratio": round(dimension_coverage_ratio, 4),
        "covered_dimensions": covered_dimensions,
        "validity_ratio": validity_ratio,
        "freshness_score": round(freshness_score, 4),
        "age_seconds": round(age_seconds, 2),
        "missing_count": len(missing_fields),
        "is_stale": age_seconds > 3600.0,
        "is_duplicate": is_duplicate,
        "has_inconsistent_timestamp": has_inconsistent_timestamp,
        "low_quality_warning": overall < 0.60 or is_duplicate,
    }
    return QualityAssessment(
        data_quality_score=overall,
        missing_fields=missing_fields,
        quality_flags=flags,
    )
