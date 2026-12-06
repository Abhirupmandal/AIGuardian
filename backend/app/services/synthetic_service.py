"""Seeded synthetic telemetry generator for testing and scenario simulation."""

import random
import uuid
from datetime import UTC, datetime, timedelta

from app.schemas.common import SyntheticScenario, TelemetrySource
from app.schemas.telemetry import (
    DriftMetrics,
    FairnessMetrics,
    GovernanceMetrics,
    PerformanceMetrics,
    SafetyMetrics,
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
    # Baseline healthy values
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
    safety = SafetyMetrics(
        toxicity_rate=round(rng.uniform(0.001, 0.008), 4),
        hallucination_rate=round(rng.uniform(0.005, 0.02), 4),
        guardrail_trigger_rate=round(rng.uniform(0.002, 0.015), 4),
        ood_anomaly_rate=round(rng.uniform(0.005, 0.02), 4),
    )
    governance = GovernanceMetrics(
        explanation_coverage=round(rng.uniform(0.94, 1.0), 4),
        pii_leak_rate=0.0,
        audit_log_completeness=1.0,
        policy_violation_count=0,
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
    elif scenario == SyntheticScenario.SAFETY_INCIDENT:
        safety = SafetyMetrics(
            toxicity_rate=round(rng.uniform(0.08, 0.18), 4),
            hallucination_rate=round(rng.uniform(0.15, 0.30), 4),
            guardrail_trigger_rate=round(rng.uniform(0.12, 0.25), 4),
            ood_anomaly_rate=round(rng.uniform(0.10, 0.22), 4),
        )
    elif scenario == SyntheticScenario.DEGRADED_QUALITY:
        return TelemetryMetricsPayload(
            drift=DriftMetrics(feature_psi=round(rng.uniform(0.05, 0.15), 4)),
            performance=PerformanceMetrics(latency_p95_ms=round(rng.uniform(120.0, 220.0), 2)),
            fairness=None,
            safety=None,
            governance=None,
        )

    return TelemetryMetricsPayload(
        drift=drift,
        performance=performance,
        fairness=fairness,
        safety=safety,
        governance=governance,
    )
