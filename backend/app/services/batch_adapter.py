"""Batch adapter for converting flat CSV/JSON records into TelemetryIngestItem."""

import uuid
from datetime import datetime
from typing import Any

from app.schemas.common import TelemetrySource
from app.schemas.telemetry import (
    DriftMetrics,
    FairnessMetrics,
    OperationalHealthMetrics,
    PerformanceMetrics,
    SecurityMetrics,
    SourceInfo,
    TelemetryIngestItem,
    TelemetryMetricsPayload,
)


def _opt_float(row: dict[str, Any], key: str) -> float | None:
    val = row.get(key)
    if val is None or val == "":
        return None
    return float(val)


def parse_flat_record(
    system_id: uuid.UUID,
    row: dict[str, Any],
    source_type: TelemetrySource = TelemetrySource.CSV_BATCH,
) -> TelemetryIngestItem:
    """Map a flat CSV/JSON dictionary into a validated TelemetryIngestItem."""
    drift = DriftMetrics(
        feature_psi=_opt_float(row, "drift.feature_psi"),
        prediction_drift_js=_opt_float(row, "drift.prediction_drift_js"),
        covariate_shift_score=_opt_float(row, "drift.covariate_shift_score"),
    )
    performance = PerformanceMetrics(
        accuracy=_opt_float(row, "performance.accuracy"),
        latency_p95_ms=_opt_float(row, "performance.latency_p95_ms"),
        error_rate=_opt_float(row, "performance.error_rate"),
        avg_confidence=_opt_float(row, "performance.avg_confidence"),
    )
    fairness = FairnessMetrics(
        demographic_parity_diff=_opt_float(row, "fairness.demographic_parity_diff"),
        equalized_odds_diff=_opt_float(row, "fairness.equalized_odds_diff"),
        disparate_impact_ratio=_opt_float(row, "fairness.disparate_impact_ratio"),
    )
    security = SecurityMetrics(
        prompt_injection_rate=_opt_float(row, "security.prompt_injection_rate"),
        adversarial_evasion_rate=_opt_float(row, "security.adversarial_evasion_rate"),
        data_exfiltration_attempt_rate=_opt_float(
            row, "security.data_exfiltration_attempt_rate"
        ),
        unauthorized_access_rate=_opt_float(row, "security.unauthorized_access_rate"),
    )
    operational_health = OperationalHealthMetrics(
        availability_ratio=_opt_float(row, "operational_health.availability_ratio"),
        cpu_saturation_ratio=_opt_float(row, "operational_health.cpu_saturation_ratio"),
        memory_saturation_ratio=_opt_float(row, "operational_health.memory_saturation_ratio"),
        dependency_timeout_rate=_opt_float(row, "operational_health.dependency_timeout_rate"),
    )

    payload = TelemetryMetricsPayload(
        drift=drift if any(drift.model_dump().values()) else None,
        performance=performance if any(performance.model_dump().values()) else None,
        fairness=fairness if any(fairness.model_dump().values()) else None,
        security=security if any(security.model_dump().values()) else None,
        operational_health=(
            operational_health if any(operational_health.model_dump().values()) else None
        ),
    )

    ts_raw = row.get("timestamp")
    ts = datetime.fromisoformat(str(ts_raw)) if ts_raw else datetime.now()

    return TelemetryIngestItem(
        system_id=system_id,
        timestamp=ts,
        source=source_type,
        source_info=SourceInfo(
            source_type=source_type, collector_id="batch-adapter", channel="file"
        ),
        metrics=payload,
    )
