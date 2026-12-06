"""Seeded synthetic telemetry generator for testing and scenario simulation."""

import random
import uuid
from datetime import UTC, datetime, timedelta

from app.schemas.common import SyntheticScenario, TelemetrySource
from app.schemas.telemetry import (
    DriftMetrics,
    FairnessMetrics,
    OperationalHealthMetrics,
    PerformanceMetrics,
    SecurityMetrics,
    TelemetryIngestItem,
    TelemetryMetricsPayload,
)


def generate_synthetic_events(
    system_id: uuid.UUID,
    scenario: SyntheticScenario,
    count: int,
    seed: int = 42,
    end_time: datetime | None = None,
) -> list[TelemetryIngestItem]:
    """Generate deterministic synthetic telemetry events for a given risk scenario."""
    rng = random.Random(seed)
    anchor = end_time or datetime.now(UTC)
    events: list[TelemetryIngestItem] = []

    for idx in range(count):
        ts = anchor - timedelta(minutes=(count - 1 - idx))
        events.append(
            TelemetryIngestItem(
                system_id=system_id,
                timestamp=ts,
                schema_version="1.0.0",
                source=TelemetrySource.SYNTHETIC,
                metrics=_build_scenario_metrics(rng, scenario),
            )
        )
    return events


def _build_scenario_metrics(
    rng: random.Random, scenario: SyntheticScenario
) -> TelemetryMetricsPayload:
    drift = DriftMetrics(
        feature_psi=round(rng.uniform(0.02, 0.09), 4),
        prediction_drift_js=round(rng.uniform(0.01, 0.06), 4),
        covariate_shift_score=round(rng.uniform(0.02, 0.08), 4),
    )
    performance = PerformanceMetrics(
        accuracy=round(rng.uniform(0.90, 0.96), 4),
        latency_p95_ms=round(rng.uniform(95.0, 160.0), 2),
        error_rate=round(rng.uniform(0.001, 0.01), 4),
        avg_confidence=round(rng.uniform(0.84, 0.93), 4),
    )
    fairness = FairnessMetrics(
        demographic_parity_diff=round(rng.uniform(0.01, 0.05), 4),
        equalized_odds_diff=round(rng.uniform(0.01, 0.05), 4),
        disparate_impact_ratio=round(rng.uniform(0.90, 1.05), 4),
    )
    security = SecurityMetrics(
        prompt_injection_rate=round(rng.uniform(0.001, 0.005), 4),
        adversarial_evasion_rate=round(rng.uniform(0.001, 0.005), 4),
        data_exfiltration_attempt_rate=0.0,
        unauthorized_access_rate=round(rng.uniform(0.0, 0.002), 4),
    )
    operational_health = OperationalHealthMetrics(
        availability_ratio=round(rng.uniform(0.996, 1.0), 4),
        cpu_saturation_ratio=round(rng.uniform(0.30, 0.55), 4),
        memory_saturation_ratio=round(rng.uniform(0.35, 0.60), 4),
        dependency_timeout_rate=round(rng.uniform(0.001, 0.008), 4),
    )

    if scenario == SyntheticScenario.DATA_DRIFT:
        drift = DriftMetrics(
            feature_psi=round(rng.uniform(0.28, 0.55), 4),
            prediction_drift_js=round(rng.uniform(0.22, 0.48), 4),
            covariate_shift_score=round(rng.uniform(0.35, 0.65), 4),
        )
    elif scenario == SyntheticScenario.PERFORMANCE_DEGRADATION:
        performance = PerformanceMetrics(
            accuracy=round(rng.uniform(0.62, 0.74), 4),
            latency_p95_ms=round(rng.uniform(620.0, 1150.0), 2),
            error_rate=round(rng.uniform(0.06, 0.14), 4),
            avg_confidence=round(rng.uniform(0.55, 0.68), 4),
        )
    elif scenario == SyntheticScenario.FAIRNESS_SKEW:
        fairness = FairnessMetrics(
            demographic_parity_diff=round(rng.uniform(0.18, 0.34), 4),
            equalized_odds_diff=round(rng.uniform(0.16, 0.30), 4),
            disparate_impact_ratio=round(rng.uniform(0.52, 0.68), 4),
        )
    elif scenario == SyntheticScenario.SECURITY_INCIDENT:
        security = SecurityMetrics(
            prompt_injection_rate=round(rng.uniform(0.04, 0.09), 4),
            adversarial_evasion_rate=round(rng.uniform(0.04, 0.08), 4),
            data_exfiltration_attempt_rate=round(rng.uniform(0.015, 0.03), 4),
            unauthorized_access_rate=round(rng.uniform(0.03, 0.07), 4),
        )
    elif scenario == SyntheticScenario.OPERATIONAL_DEGRADATION:
        operational_health = OperationalHealthMetrics(
            availability_ratio=round(rng.uniform(0.93, 0.965), 4),
            cpu_saturation_ratio=round(rng.uniform(0.88, 0.98), 4),
            memory_saturation_ratio=round(rng.uniform(0.86, 0.96), 4),
            dependency_timeout_rate=round(rng.uniform(0.06, 0.12), 4),
        )
    elif scenario == SyntheticScenario.DEGRADED_QUALITY:
        return TelemetryMetricsPayload(
            drift=DriftMetrics(feature_psi=round(rng.uniform(0.05, 0.15), 4)),
            performance=PerformanceMetrics(latency_p95_ms=round(rng.uniform(120.0, 220.0), 2)),
            fairness=None,
            security=None,
            operational_health=None,
        )

    return TelemetryMetricsPayload(
        drift=drift,
        performance=performance,
        fairness=fairness,
        security=security,
        operational_health=operational_health,
    )
