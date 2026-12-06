"""Unit tests for Phase 2.3 predictive risk modelling, ablations, matching, and serialization."""

import math
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from app.features import FeatureExtractor
from app.models_ml import (
    AblationId,
    LogisticRiskPredictor,
    RandomForestRiskPredictor,
    RuleBaselinePredictor,
    XGBoostRiskPredictor,
    build_early_prediction_targets,
    coalesce_alert_episodes,
    evaluate_predictions,
    load_model_artifact,
    select_ablation_features,
)
from app.models_ml.runner import run_single_experiment
from app.schemas.common import DimensionName, EngineStatus, RiskLevel
from app.schemas.snapshot import DimensionScoreSummary, MetricSnapshotResponse
from app.synthetic_lab import GroundTruthLabel, IncidentCategory


def _snap(ts: datetime, drift: float | None) -> MetricSnapshotResponse:
    dim_scores: dict[DimensionName, DimensionScoreSummary] = {}
    for d in DimensionName:
        val = drift if d == DimensionName.DRIFT else 0.05
        dim_scores[d] = DimensionScoreSummary(
            risk_score=val,
            severity=RiskLevel.LOW,
            status=EngineStatus.OK if val is not None else EngineStatus.INSUFFICIENT_DATA,
            indicator_coverage=1.0 if val is not None else 0.0,
            confidence=None,
            engine_version="1.1.0",
        )
    return MetricSnapshotResponse(
        id=uuid.uuid4(),
        system_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        schema_version="1.3.0",
        calculation_version="1.3.0",
        snapshot_timestamp=ts,
        window_start=ts - timedelta(minutes=10),
        window_end=ts,
        sample_count=10,
        overall_risk_score=drift if drift is not None else 0.05,
        risk_level=RiskLevel.LOW,
        data_quality_score=0.95,
        has_degraded_dimensions=drift is None,
        missing_dimensions=["drift"] if drift is None else [],
        dimension_weights={d.value: 0.20 for d in DimensionName},
        dimension_scores=dim_scores,
        dimension_details={},
        measurement_availability={},
        normalization_metadata={},
        data_quality_summary={},
        source_event_ids=[],
        engine_versions={},
    )


def _lbl(
    ts: datetime, idx: int, inc: bool, phase: str = "normal", inc_id: str | None = None
) -> GroundTruthLabel:
    return GroundTruthLabel(
        event_index=idx,
        event_id=uuid.uuid4(),
        timestamp=ts,
        scenario_id="sc-test",
        source_scenario_ids=["sc-test"],
        system_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        incident_id=inc_id,
        is_system_incident=inc,
        is_telemetry_quality_event=False,
        incident_phase=phase,  # type: ignore[arg-type]
        incident_category=IncidentCategory.SUDDEN_DATA_DRIFT
        if inc
        else IncidentCategory.NORMAL_OPERATION,
        affected_dimensions=[DimensionName.DRIFT] if inc else [],
        severity=RiskLevel.HIGH if inc else RiskLevel.LOW,
    )


def test_ablation_feature_counts_and_non_cumulative_separation() -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    snaps = [_snap(t0 + timedelta(minutes=i), 0.1 + 0.02 * i) for i in range(5)]
    mat = FeatureExtractor().extract(snaps)

    mat_a = select_ablation_features(mat, AblationId.A)
    mat_b = select_ablation_features(mat, AblationId.B)
    mat_c = select_ablation_features(mat, AblationId.C)
    mat_d = select_ablation_features(mat, AblationId.D)

    assert len(mat_a.feature_names) == 6
    assert len(mat_b.feature_names) == 66
    assert len(mat_c.feature_names) == 61
    assert len(mat_d.feature_names) == 146

    # B and C must be separate (B has rolling stats, C has slopes/roc, not vice versa)
    assert any("__mean_" in n for n in mat_b.feature_names)
    assert not any("__slope_" in n for n in mat_b.feature_names)
    assert any("__slope_" in n for n in mat_c.feature_names)
    assert not any("__mean_" in n for n in mat_c.feature_names)


def test_missing_value_compatibility_across_four_models() -> None:
    X_nan = [[0.1, float("nan")], [0.8, 0.7], [0.2, 0.1], [0.9, 0.9]]
    y = [0, 1, 0, 1]

    # Native NaN models succeed
    rule = RuleBaselinePredictor().fit(X_nan, y, seed=42)
    xgb = XGBoostRiskPredictor(n_estimators=10).fit(X_nan, y, seed=42)
    assert len(rule.predict_scores(X_nan)) == 4
    assert all(0.0 <= s <= 1.0 for s in xgb.predict_scores(X_nan))

    # Non-native NaN models reject raw NaNs
    with pytest.raises(ValueError, match="without NaNs"):
        LogisticRiskPredictor().fit(X_nan, y, seed=42)
    with pytest.raises(ValueError, match="without NaNs"):
        RandomForestRiskPredictor(n_estimators=10).fit(X_nan, y, seed=42)


def test_alert_episode_one_to_one_matching_and_lead_time() -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    timestamps = [t0 + timedelta(minutes=i) for i in range(20)]
    # Single incident from minute 10..15
    labels = [
        _lbl(
            ts,
            i,
            inc=(10 <= i <= 15),
            phase="active" if 10 <= i <= 15 else "normal",
            inc_id="inc-1" if 10 <= i <= 15 else None,
        )
        for i, ts in enumerate(timestamps)
    ]
    y_true = build_early_prediction_targets(labels, horizon_seconds=300)
    # Alert fires at minute 7 (3 minutes = 180s BEFORE onset!) and stays high through minute 15
    scores = [0.1] * 7 + [0.9] * 9 + [0.1] * 4

    episodes = coalesce_alert_episodes(timestamps, scores, threshold=0.5, coalesce_gap_seconds=600)
    assert len(episodes) == 1

    metrics = evaluate_predictions(timestamps, y_true, scores, labels, threshold=0.5)
    # Multiple consecutive alerts during 1 incident must count as exactly 1 TP, not 9 TPs
    assert metrics.tp == 1
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.early_prediction_count == 1
    assert metrics.median_lead_time_seconds == 180.0


def test_experiment_runner_test_isolation_reproducibility_and_serialization(tmp_path: Path) -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    extractor = FeatureExtractor()

    def _make_split(offset_h: int, n: int):
        snaps = [
            _snap(
                t0 + timedelta(hours=offset_h, minutes=i),
                0.85 if 12 <= i <= 18 else (None if i == 2 else 0.05),
            )
            for i in range(n)
        ]
        lbls = [
            _lbl(
                snaps[i].snapshot_timestamp,
                i,
                inc=(12 <= i <= 18),
                phase="active" if 12 <= i <= 18 else "normal",
                inc_id=f"inc-{offset_h}" if 12 <= i <= 18 else None,
            )
            for i in range(n)
        ]
        return extractor.extract(snaps), build_early_prediction_targets(lbls, 300), lbls

    tr_m, y_tr, _ = _make_split(0, 25)
    va_m, y_va, va_l = _make_split(2, 25)
    te_m_1, y_te_1, te_l_1 = _make_split(4, 25)
    # Mutate test split dramatically -> val selection & hyperparameters MUST remain identical
    te_m_2, y_te_2, te_l_2 = _make_split(4, 30)

    for family in ("rule_baseline", "logistic_regression", "random_forest", "xgboost"):
        art_dir = tmp_path / family
        r1 = run_single_experiment(
            family,
            AblationId.D,
            42,
            tr_m,
            va_m,
            te_m_1,
            y_tr,
            y_va,
            y_te_1,
            va_l,
            te_l_1,
            artifact_dir=art_dir,
        )
        r2 = run_single_experiment(
            family, AblationId.D, 42, tr_m, va_m, te_m_2, y_tr, y_va, y_te_2, va_l, te_l_2
        )
        assert r1.best_hyperparameters == r2.best_hyperparameters
        assert r1.selected_threshold == r2.selected_threshold
        assert r1.val_metrics == r2.val_metrics

        loaded_pred, loaded_meta = load_model_artifact(art_dir)
        assert loaded_meta.model_family == family
        assert loaded_meta.seed == 42
        assert not math.isnan(
            loaded_pred.predict_scores([[0.1] * len(loaded_meta.feature_names)])[0]
        )
