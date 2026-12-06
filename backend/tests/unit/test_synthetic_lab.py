"""Unit, anti-leakage, and integrity regression tests for Milestone 1.4.3 synthetic_lab."""

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.engines.base import EngineContext, build_default_registry
from app.schemas.common import DimensionName, RiskLevel
from app.synthetic_lab import (
    DatasetBuilder,
    IncidentCategory,
    QualityPerturbationSpec,
    RecoverySpec,
    ScenarioConfig,
    SplitConfig,
)
from app.synthetic_lab.profiles import generate_scenario_sequence


def _make_scenario(
    category: IncidentCategory,
    affected: list[DimensionName],
    severity: RiskLevel = RiskLevel.HIGH,
    seed: int = 101,
    hours: float = 0.5,
) -> ScenarioConfig:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    end = base + timedelta(hours=hours)
    inc_start = base + timedelta(minutes=10)
    inc_end = base + timedelta(minutes=15)
    return ScenarioConfig(
        scenario_id=f"sc-{category.value}",
        category=category,
        seed=seed,
        system_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        start_time=base,
        end_time=end,
        step_seconds=60,
        incident_start=inc_start,
        incident_end=inc_end,
        affected_dimensions=affected,
        severity=severity,
        expected_monitoring_behavior=f"Expect {category.value} behavior.",
        recovery_characteristics=RecoverySpec(
            recovery_type="exponential",
            half_life_seconds=180.0,
            recovery_completion_threshold=0.10,
        ),
    )


@pytest.mark.parametrize(
    ("category", "affected"),
    [
        (IncidentCategory.NORMAL_OPERATION, []),
        (IncidentCategory.GRADUAL_DATA_DRIFT, [DimensionName.DRIFT]),
        (IncidentCategory.SUDDEN_DATA_DRIFT, [DimensionName.DRIFT]),
        (IncidentCategory.MODEL_PERFORMANCE_DEGRADATION, [DimensionName.PERFORMANCE]),
        (IncidentCategory.FAIRNESS_VIOLATION, [DimensionName.FAIRNESS]),
        (IncidentCategory.SECURITY_ANOMALY, [DimensionName.SECURITY]),
        (IncidentCategory.OPERATIONAL_DEGRADATION, [DimensionName.OPERATIONAL_HEALTH]),
        (
            IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
            [DimensionName.DRIFT, DimensionName.PERFORMANCE, DimensionName.OPERATIONAL_HEALTH],
        ),
        (IncidentCategory.RECOVERY_PERIOD, [DimensionName.DRIFT]),
        (IncidentCategory.MISSING_NOISY_DELAYED, []),
    ],
)
def test_all_ten_categories_and_separated_quality_labels(
    category: IncidentCategory, affected: list[DimensionName]
) -> None:
    cfg = _make_scenario(category, affected, hours=1.0)
    events, labels = generate_scenario_sequence(cfg)

    assert len(events) == 61
    assert len(labels) == 61
    assert all(events[i].timestamp > events[i - 1].timestamp for i in range(1, len(events)))

    for ev in events:
        dumped = ev.metrics.model_dump()
        assert "is_system_incident" not in dumped
        assert "incident_id" not in dumped

    if category == IncidentCategory.NORMAL_OPERATION:
        assert all(not lb.is_system_incident and not lb.is_telemetry_quality_event for lb in labels)
    elif category == IncidentCategory.MISSING_NOISY_DELAYED:
        assert all(not lb.is_system_incident for lb in labels)
        assert any(
            lb.is_telemetry_quality_event and lb.incident_phase == "quality_degraded"
            for lb in labels
        )
    else:
        assert any(lb.is_system_incident and lb.incident_id is not None for lb in labels)
        assert any(
            lb.incident_phase == "recovery" and lb.is_system_incident and lb.incident_id is not None
            for lb in labels
        )
        # Eventually completes recovery and returns to normal
        assert labels[-1].incident_phase == "normal"
        assert labels[-1].is_system_incident is False
        assert labels[-1].incident_id is None


def test_sudden_drift_triggers_drift_engine_and_recovers() -> None:
    cfg = _make_scenario(
        IncidentCategory.SUDDEN_DATA_DRIFT,
        [DimensionName.DRIFT],
        severity=RiskLevel.CRITICAL,
        hours=1.0,
    )
    events, labels = generate_scenario_sequence(cfg)
    drift_engine = next(
        e for e in build_default_registry().all_engines() if e.dimension == DimensionName.DRIFT
    )

    normal_raw = [
        ev.metrics.model_dump(mode="json")
        for ev, lb in zip(events, labels, strict=True)
        if lb.incident_phase == "normal"
    ]
    active_raw = [
        ev.metrics.model_dump(mode="json")
        for ev, lb in zip(events, labels, strict=True)
        if lb.incident_phase == "active"
    ]
    normal_eval = drift_engine.evaluate(
        EngineContext(
            system_id=str(cfg.system_id),
            baseline_config={},
            thresholds_config={},
            raw_events=normal_raw,
        )
    )
    active_eval = drift_engine.evaluate(
        EngineContext(
            system_id=str(cfg.system_id),
            baseline_config={},
            thresholds_config={},
            raw_events=active_raw,
        )
    )
    assert normal_eval.risk_score is not None and normal_eval.risk_score < 0.25
    assert active_eval.risk_score is not None and active_eval.risk_score >= 0.75


def test_overlap_rejection_composition_and_contradiction_guard() -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("11111111-1111-1111-1111-111111111111")

    sc_drift = ScenarioConfig(
        scenario_id="sc-drift",
        category=IncidentCategory.SUDDEN_DATA_DRIFT,
        seed=1,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(hours=10),
        incident_start=base + timedelta(hours=2),
        incident_end=base + timedelta(hours=2, minutes=20),
        affected_dimensions=[DimensionName.DRIFT],
        severity=RiskLevel.HIGH,
        expected_monitoring_behavior="Drift",
    )
    sc_sec = ScenarioConfig(
        scenario_id="sc-sec",
        category=IncidentCategory.SECURITY_ANOMALY,
        seed=2,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(hours=10),
        incident_start=base + timedelta(hours=2),
        incident_end=base + timedelta(hours=2, minutes=20),
        affected_dimensions=[DimensionName.SECURITY],
        severity=RiskLevel.CRITICAL,
        expected_monitoring_behavior="Security",
    )
    sc_norm = ScenarioConfig(
        scenario_id="sc-norm",
        category=IncidentCategory.NORMAL_OPERATION,
        seed=3,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(hours=10),
        expected_monitoring_behavior="Normal",
    )

    builder = DatasetBuilder()
    split_cfg = SplitConfig(
        lookback_window_seconds=600, prediction_horizon_seconds=300, evaluation_window_seconds=300
    )

    # Default rejects same-system overlap
    with pytest.raises(ValueError, match="Overlapping scenarios"):
        builder.build([sc_drift, sc_sec], split_config=split_cfg, allow_scenario_composition=False)

    # Explicit composition merges combined incidents deterministically
    composed = builder.build(
        [sc_drift, sc_sec], split_config=split_cfg, allow_scenario_composition=True
    )
    inc_labels = [lb for lb in composed.train_labels if lb.is_system_incident]
    assert inc_labels
    assert set(inc_labels[0].source_scenario_ids) == {"sc-drift", "sc-sec"}
    assert set(inc_labels[0].affected_dimensions) == {DimensionName.DRIFT, DimensionName.SECURITY}
    assert inc_labels[0].severity == RiskLevel.CRITICAL

    # Contradictory normal + active incident overlap rejected even when composition is enabled
    with pytest.raises(ValueError, match="Contradictory overlapping labels"):
        builder.build([sc_drift, sc_norm], split_config=split_cfg, allow_scenario_composition=True)


def test_short_dataset_extreme_purge_gap_and_straddling_incident_isolation() -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("11111111-1111-1111-1111-111111111111")

    short_cfg = ScenarioConfig(
        scenario_id="sc-short",
        category=IncidentCategory.NORMAL_OPERATION,
        seed=10,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(minutes=20),
        expected_monitoring_behavior="Short sequence",
    )
    builder = DatasetBuilder()
    with pytest.raises(ValueError, match="purge gap"):
        builder.build([short_cfg], split_config=SplitConfig())

    # Extreme purge gap on 10h dataset
    long_cfg = ScenarioConfig(
        scenario_id="sc-straddle",
        category=IncidentCategory.SUDDEN_DATA_DRIFT,
        seed=20,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(hours=10),
        # Deliberately straddles the 70% (7h) train/val boundary
        incident_start=base + timedelta(hours=6, minutes=45),
        incident_end=base + timedelta(hours=7, minutes=45),
        affected_dimensions=[DimensionName.DRIFT],
        severity=RiskLevel.HIGH,
        expected_monitoring_behavior="Straddling incident",
    )
    with pytest.raises(ValueError, match="purge gap"):
        builder.build(
            [long_cfg],
            split_config=SplitConfig(
                lookback_window_seconds=7200,
                prediction_horizon_seconds=3600,
                evaluation_window_seconds=3600,
            ),
        )

    # Valid split config isolates straddling incident so it cannot leak across train and val
    ds = builder.build(
        [long_cfg],
        split_config=SplitConfig(
            lookback_window_seconds=600,
            prediction_horizon_seconds=300,
            evaluation_window_seconds=300,
        ),
    )
    train_ids = set(ds.manifest.splits["train"].distinct_incident_ids)
    val_ids = set(ds.manifest.splits["val"].distinct_incident_ids)
    test_ids = set(ds.manifest.splits["test"].distinct_incident_ids)
    assert train_ids.isdisjoint(val_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids.isdisjoint(test_ids)


def test_reproducibility_and_jsonl_export(tmp_path: Path) -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
    cfg = ScenarioConfig(
        scenario_id="sc-repro",
        category=IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
        seed=777,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(hours=10),
        incident_start=base + timedelta(hours=2),
        incident_end=base + timedelta(hours=3),
        affected_dimensions=[DimensionName.DRIFT, DimensionName.PERFORMANCE],
        severity=RiskLevel.HIGH,
        expected_monitoring_behavior="Multi-dimensional incident",
        quality_perturbation=QualityPerturbationSpec(dropout_rate=0.05, noise_std=0.01),
    )
    split_cfg = SplitConfig(
        lookback_window_seconds=600, prediction_horizon_seconds=300, evaluation_window_seconds=300
    )
    builder = DatasetBuilder()
    d1 = builder.build([cfg], split_config=split_cfg)
    d2 = builder.build([cfg], split_config=split_cfg)

    assert d1.manifest.splits["train"].sha256_events == d2.manifest.splits["train"].sha256_events
    assert d1.manifest.splits["val"].sha256_labels == d2.manifest.splits["val"].sha256_labels
    assert d1.manifest.derived_purge_gap_seconds == 1200

    manifest_path = builder.export_jsonl(d1, tmp_path / "ds")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["derived_purge_gap_seconds"] == 1200
    assert (tmp_path / "ds" / "train_events.jsonl").exists()
    assert (tmp_path / "ds" / "test_labels.jsonl").exists()
