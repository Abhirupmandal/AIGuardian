"""Unit and integrity tests for Phase 2.3.1 precursor scenarios and predictive benchmark."""

import uuid
from datetime import UTC, datetime, timedelta
from statistics import fmean

import pytest

from app.models_ml.evaluator import build_early_prediction_targets, evaluate_predictions
from app.schemas.common import DimensionName, RiskLevel
from app.synthetic_lab import IncidentCategory, ScenarioConfig
from app.synthetic_lab.benchmarks import (
    build_96h_multiseed_benchmark,
    build_96h_predictive_multiseed_benchmark,
)
from app.synthetic_lab.profiles import generate_scenario_sequence


@pytest.mark.parametrize("precursor_seconds", [300, 600, 900])
def test_precursor_signal_appears_before_onset_with_clean_labels(precursor_seconds: int) -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    inc_start = base + timedelta(minutes=30)
    inc_end = base + timedelta(minutes=45)
    cfg = ScenarioConfig(
        scenario_id=f"pre-{precursor_seconds}",
        category=IncidentCategory.GRADUAL_DATA_DRIFT,
        seed=42,
        system_id=uuid.UUID("33333333-3333-3333-3333-333333333333"),
        start_time=base,
        end_time=base + timedelta(minutes=59),
        precursor_seconds=precursor_seconds,
        incident_start=inc_start,
        incident_end=inc_end,
        affected_dimensions=[DimensionName.DRIFT],
        severity=RiskLevel.HIGH,
        expected_monitoring_behavior="Precursor ramp before onset",
    )
    events, labels = generate_scenario_sequence(cfg)

    pre_start = inc_start - timedelta(seconds=precursor_seconds)
    baseline_psi = [
        ev.metrics.drift.feature_psi
        for ev in events
        if ev.timestamp < pre_start
        and ev.metrics.drift
        and ev.metrics.drift.feature_psi is not None
    ]
    precursor_psi = [
        ev.metrics.drift.feature_psi
        for ev in events
        if pre_start <= ev.timestamp < inc_start
        and ev.metrics.drift
        and ev.metrics.drift.feature_psi is not None
    ]
    precursor_labels = [lb for lb in labels if pre_start <= lb.timestamp < inc_start]

    assert fmean(precursor_psi) > fmean(baseline_psi) + 0.03
    assert precursor_psi[-1] > fmean(baseline_psi) + 0.08
    # Before incident_start, ground-truth is_system_incident must be False (incident hasn't started)
    assert all(not lb.is_system_incident and lb.incident_id is None for lb in precursor_labels)


def test_sudden_onset_has_no_precursor_before_incident_start() -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    inc_start = base + timedelta(minutes=30)
    cfg = ScenarioConfig(
        scenario_id="sudden-0",
        category=IncidentCategory.SUDDEN_DATA_DRIFT,
        seed=42,
        system_id=uuid.UUID("33333333-3333-3333-3333-333333333333"),
        start_time=base,
        end_time=base + timedelta(minutes=59),
        precursor_seconds=0,
        incident_start=inc_start,
        incident_end=base + timedelta(minutes=45),
        affected_dimensions=[DimensionName.DRIFT],
        severity=RiskLevel.CRITICAL,
        expected_monitoring_behavior="Sudden step onset",
    )
    events, _ = generate_scenario_sequence(cfg)
    pre_window = [
        ev.metrics.drift.feature_psi
        for ev in events
        if ev.timestamp < inc_start
        and ev.metrics.drift
        and ev.metrics.drift.feature_psi is not None
    ]
    assert max(pre_window) < 0.10


def test_v3_predictive_benchmark_integrity_and_v2_preservation() -> None:
    # Verify v2 SHA-256 is completely unchanged
    v2 = build_96h_multiseed_benchmark(seeds=(101,))
    assert v2[101].manifest.splits["train"].sha256_events.startswith("fe429adf2634")  # type: ignore[union-attr]

    v3_a = build_96h_predictive_multiseed_benchmark(seeds=(101, 202, 303))
    v3_b = build_96h_predictive_multiseed_benchmark(seeds=(101, 202, 303))

    for seed in (101, 202, 303):
        ds = v3_a[seed]
        ds2 = v3_b[seed]
        assert (
            ds.manifest.splits["train"].sha256_events == ds2.manifest.splits["train"].sha256_events
        )
        assert ds.manifest.splits["val"].sha256_events == ds2.manifest.splits["val"].sha256_events
        assert ds.manifest.splits["test"].sha256_events == ds2.manifest.splits["test"].sha256_events

        tr_ids = set(ds.manifest.splits["train"].distinct_incident_ids)
        va_ids = set(ds.manifest.splits["val"].distinct_incident_ids)
        te_ids = set(ds.manifest.splits["test"].distinct_incident_ids)
        assert len(tr_ids) == 14
        assert len(va_ids) == 6
        assert len(te_ids) == 6
        assert tr_ids.isdisjoint(va_ids) and va_ids.isdisjoint(te_ids) and tr_ids.isdisjoint(te_ids)
        assert ds.manifest.splits["val"].quality_events > 0
        assert ds.manifest.splits["test"].quality_events > 0


def test_separate_early_prediction_and_post_onset_detection_metrics() -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("33333333-3333-3333-3333-333333333333")
    from app.synthetic_lab.scenarios import GroundTruthLabel

    timestamps = [base + timedelta(minutes=i) for i in range(40)]
    labels = []
    for i, ts in enumerate(timestamps):
        if 10 <= i <= 14:
            labels.append(
                GroundTruthLabel(
                    event_index=i,
                    event_id=uuid.uuid4(),
                    timestamp=ts,
                    scenario_id="s1",
                    source_scenario_ids=["s1"],
                    system_id=sys_id,
                    incident_id="inc-early",
                    is_system_incident=True,
                    is_telemetry_quality_event=False,
                    incident_phase="active",
                    incident_category=IncidentCategory.GRADUAL_DATA_DRIFT,
                    affected_dimensions=[DimensionName.DRIFT],
                    severity=RiskLevel.HIGH,
                )
            )
        elif 28 <= i <= 32:
            labels.append(
                GroundTruthLabel(
                    event_index=i,
                    event_id=uuid.uuid4(),
                    timestamp=ts,
                    scenario_id="s2",
                    source_scenario_ids=["s2"],
                    system_id=sys_id,
                    incident_id="inc-late",
                    is_system_incident=True,
                    is_telemetry_quality_event=False,
                    incident_phase="active",
                    incident_category=IncidentCategory.SUDDEN_DATA_DRIFT,
                    affected_dimensions=[DimensionName.DRIFT],
                    severity=RiskLevel.CRITICAL,
                )
            )
        else:
            labels.append(
                GroundTruthLabel(
                    event_index=i,
                    event_id=uuid.uuid4(),
                    timestamp=ts,
                    scenario_id="s0",
                    source_scenario_ids=["s0"],
                    system_id=sys_id,
                    incident_id=None,
                    is_system_incident=False,
                    is_telemetry_quality_event=False,
                    incident_phase="normal",
                    incident_category=IncidentCategory.NORMAL_OPERATION,
                    affected_dimensions=[],
                    severity=RiskLevel.LOW,
                )
            )

    y_true = build_early_prediction_targets(labels, horizon_seconds=300)
    # Alert 1 fires at min 7 (180s BEFORE inc-early onset at min 10)
    # Alert 2 fires at min 30 (120s AFTER inc-late onset at min 28)
    scores = [0.0] * 40
    for i in (7, 8, 9, 10, 30, 31):
        scores[i] = 0.9

    m = evaluate_predictions(timestamps, y_true, scores, labels, threshold=0.5)
    assert m.tp == 2
    assert m.early_prediction_count == 1
    assert m.post_onset_detection_count == 1
    assert m.early_median_lead_time_seconds == 180.0
    assert m.post_onset_median_delay_seconds == 120.0
