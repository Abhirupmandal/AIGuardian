"""Unit and anti-leakage verification tests for Milestone 1.4.2 synthetic_lab."""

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
)
from app.synthetic_lab.profiles import generate_scenario_sequence


def _make_scenario(
    category: IncidentCategory,
    affected: list[DimensionName],
    severity: RiskLevel = RiskLevel.HIGH,
    seed: int = 101,
) -> ScenarioConfig:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    return ScenarioConfig(
        scenario_id=f"sc-{category.value}",
        category=category,
        seed=seed,
        system_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        start_time=base,
        end_time=base + timedelta(minutes=29),
        step_seconds=60,
        incident_start=base + timedelta(minutes=10),
        incident_end=base + timedelta(minutes=20),
        affected_dimensions=affected,
        severity=severity,
        expected_monitoring_behavior=f"Expect {category.value} risk elevation.",
        recovery_characteristics=RecoverySpec(recovery_type="exponential", half_life_seconds=180.0),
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
        (IncidentCategory.MISSING_NOISY_DELAYED, [DimensionName.DRIFT]),
    ],
)
def test_all_ten_incident_categories_generate_valid_chronological_sequences(
    category: IncidentCategory, affected: list[DimensionName]
) -> None:
    cfg = _make_scenario(category, affected)
    events, labels = generate_scenario_sequence(cfg)

    assert len(events) == 30
    assert len(labels) == 30
    assert all(events[i].timestamp > events[i - 1].timestamp for i in range(1, len(events)))

    # Ground-truth labels must never leak into TelemetryIngestItem.metrics
    for ev in events:
        dumped = ev.metrics.model_dump()
        assert "is_incident" not in dumped
        assert "true_severity" not in dumped

    if category == IncidentCategory.NORMAL_OPERATION:
        assert all(not lb.is_incident for lb in labels)
    else:
        assert any(lb.is_incident for lb in labels)
        assert any(lb.phase == "recovery" for lb in labels)


def test_sudden_drift_triggers_drift_engine_and_recovers() -> None:
    cfg = _make_scenario(
        IncidentCategory.SUDDEN_DATA_DRIFT, [DimensionName.DRIFT], severity=RiskLevel.CRITICAL
    )
    events, labels = generate_scenario_sequence(cfg)
    registry = build_default_registry()
    drift_engine = next(e for e in registry.all_engines() if e.dimension == DimensionName.DRIFT)

    normal_raw = [
        ev.metrics.model_dump(mode="json")
        for ev, lb in zip(events, labels, strict=True)
        if lb.phase == "normal"
    ]
    active_raw = [
        ev.metrics.model_dump(mode="json")
        for ev, lb in zip(events, labels, strict=True)
        if lb.phase == "active"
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


def test_dataset_builder_determinism_and_purge_gap_anti_leakage(tmp_path: Path) -> None:
    base = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    sys_id = uuid.UUID("11111111-1111-1111-1111-111111111111")
    cfg = ScenarioConfig(
        scenario_id="sc-long-run",
        category=IncidentCategory.COMBINED_MULTI_DIMENSIONAL,
        seed=777,
        system_id=sys_id,
        start_time=base,
        end_time=base + timedelta(hours=10),
        step_seconds=60,
        incident_start=base + timedelta(hours=2),
        incident_end=base + timedelta(hours=3),
        affected_dimensions=[DimensionName.DRIFT, DimensionName.PERFORMANCE],
        severity=RiskLevel.HIGH,
        expected_monitoring_behavior="Multi-dimensional drift + performance spike.",
        quality_perturbation=QualityPerturbationSpec(dropout_rate=0.05, noise_std=0.01),
    )

    builder = DatasetBuilder()
    d1 = builder.build([cfg], purge_gap_seconds=1800)
    d2 = builder.build([cfg], purge_gap_seconds=1800)

    assert d1.manifest.splits["train"].sha256_events == d2.manifest.splits["train"].sha256_events
    assert d1.manifest.splits["val"].sha256_events == d2.manifest.splits["val"].sha256_events
    assert d1.manifest.splits["test"].sha256_events == d2.manifest.splits["test"].sha256_events

    # Anti-leakage: strict temporal ordering and >= 1800s purge gap between splits
    assert d1.train_events and d1.val_events and d1.test_events
    assert (d1.val_events[0].timestamp - d1.train_events[-1].timestamp).total_seconds() >= 1800
    assert (d1.test_events[0].timestamp - d1.val_events[-1].timestamp).total_seconds() >= 1800

    manifest_path = builder.export_jsonl(d1, tmp_path / "ds")
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded["purge_gap_seconds"] == 1800
    assert (tmp_path / "ds" / "train_events.jsonl").exists()
    assert (tmp_path / "ds" / "test_labels.jsonl").exists()
