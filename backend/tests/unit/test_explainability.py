"""Comprehensive unit tests for Phase 2.4 explainability, fidelity, stability, and perturbations."""

import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.explainability import (
    ATTRIBUTION_BUCKETS,
    GlobalExplanation,
    LocalExplanation,
    build_explainer,
    classify_feature_bucket,
    compute_cross_seed_stability,
    measure_latency_ms,
    verify_local_fidelity,
)
from app.features import FeatureExtractor, ImputedScaledAdapter, NativeNaNAdapter
from app.models_ml import (
    LogisticRiskPredictor,
    RandomForestRiskPredictor,
    RuleBaselinePredictor,
    XGBoostRiskPredictor,
    build_early_prediction_targets,
)
from app.schemas.common import DimensionName, EngineStatus, RiskLevel
from app.schemas.snapshot import DimensionScoreSummary, MetricSnapshotResponse
from app.synthetic_lab import GroundTruthLabel, IncidentCategory


def _snap(ts: datetime, drift: float | None, perf: float = 0.05) -> MetricSnapshotResponse:
    dim_scores: dict[DimensionName, DimensionScoreSummary] = {}
    for d in DimensionName:
        val = (
            drift
            if d == DimensionName.DRIFT
            else (perf if d == DimensionName.PERFORMANCE else 0.05)
        )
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
        data_quality_score=0.95 if drift is not None else 0.55,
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


def _lbl(ts: datetime, idx: int, inc: bool) -> GroundTruthLabel:
    return GroundTruthLabel(
        event_index=idx,
        event_id=uuid.uuid4(),
        timestamp=ts,
        scenario_id="sc-exp",
        source_scenario_ids=["sc-exp"],
        system_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        incident_id="inc-1" if inc else None,
        is_system_incident=inc,
        is_telemetry_quality_event=False,
        incident_phase="active" if inc else "normal",
        incident_category=IncidentCategory.GRADUAL_DATA_DRIFT
        if inc
        else IncidentCategory.NORMAL_OPERATION,
        affected_dimensions=[DimensionName.DRIFT] if inc else [],
        severity=RiskLevel.HIGH if inc else RiskLevel.LOW,
    )


def _build_fixture_data():
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    snaps = [
        _snap(
            t0 + timedelta(minutes=i),
            None if i == 3 else (0.85 if 12 <= i <= 18 else 0.05 + 0.01 * (i % 4)),
            perf=0.60 if 13 <= i <= 18 else 0.05,
        )
        for i in range(25)
    ]
    labels = [_lbl(snaps[i].snapshot_timestamp, i, inc=(12 <= i <= 18)) for i in range(25)]
    y = build_early_prediction_targets(labels, horizon_seconds=300)
    mat = FeatureExtractor().extract(snaps)
    return snaps, mat, y


def test_disjoint_eight_bucket_taxonomy() -> None:
    assert classify_feature_bucket("drift__mean_900s") == "drift"
    assert classify_feature_bucket("drift__mean_900s__is_missing") == "data_reliability"
    assert classify_feature_bucket("drift__coverage_latest") == "data_reliability"
    assert classify_feature_bucket("quality__score_latest") == "data_reliability"
    assert classify_feature_bucket("cross__max_dim_score") == "cross_dimensional"
    assert classify_feature_bucket("overall__score_latest") == "overall_composite"


@pytest.mark.parametrize(
    ("family", "use_imputed"),
    [
        ("rule_baseline", False),
        ("logistic_regression", True),
        ("random_forest", True),
        ("xgboost", False),
    ],
)
def test_all_four_models_local_global_fidelity_and_determinism(
    family: str, use_imputed: bool
) -> None:
    snaps, raw_mat, y = _build_fixture_data()
    if use_imputed:
        adapter = ImputedScaledAdapter(scale_unbounded=(family == "logistic_regression"))
        proc_mat = adapter.fit_transform(raw_mat)
    else:
        proc_mat = NativeNaNAdapter().fit_transform(raw_mat)

    if family == "rule_baseline":
        pred = RuleBaselinePredictor().fit(proc_mat.rows, y, seed=42)
    elif family == "logistic_regression":
        pred = LogisticRiskPredictor(C=1.0).fit(proc_mat.rows, y, seed=42)
    elif family == "random_forest":
        pred = RandomForestRiskPredictor(n_estimators=20, max_depth=4).fit(
            proc_mat.rows, y, seed=42
        )
    else:
        pred = XGBoostRiskPredictor(n_estimators=20, max_depth=3).fit(proc_mat.rows, y, seed=42)

    explainer = build_explainer(
        pred,
        train_background_rows=proc_mat.rows if family == "random_forest" else None,
        seed=42,
    )

    # Global explanation + JSON serialization
    glob, glob_ms = measure_latency_ms(
        lambda: explainer.explain_global(
            proc_mat.feature_names,
            proc_mat.rows,
            ablation_id="D",
            evaluation_split="train",
            top_k=10,
        )
    )
    assert glob.sample_count == len(proc_mat.rows)
    assert len(glob.top_features) == 10
    assert set(glob.bucket_abs_contributions.keys()) == set(ATTRIBUTION_BUCKETS)
    assert glob_ms >= 0.0
    GlobalExplanation.model_validate_json(glob.model_dump_json())

    # Local explanation at active incident row (idx=14) and missing-drift row (idx=3)
    for idx in (14, 3):
        loc1, loc_ms = measure_latency_ms(
            lambda i=idx: explainer.explain_local(
                proc_mat.feature_names,
                raw_mat.rows[i],
                proc_mat.rows[i],
                snaps[i],
                ablation_id="D",
                alert_threshold=0.50,
                top_k=10,
            )
        )
        loc2 = explainer.explain_local(
            proc_mat.feature_names,
            raw_mat.rows[idx],
            proc_mat.rows[idx],
            snaps[idx],
            ablation_id="D",
            alert_threshold=0.50,
            top_k=10,
        )
        assert loc1.model_dump() == loc2.model_dump()
        assert loc_ms >= 0.0
        LocalExplanation.model_validate_json(loc1.model_dump_json())

        # Verify zero double-counting across 8 disjoint buckets
        bucket_sum = sum(loc1.model_attribution.bucket_signed_contributions.values())
        assert bucket_sum == pytest.approx(
            loc1.model_attribution.raw_model_output - loc1.model_attribution.base_value,
            abs=1e-5,
        )

        # Verify output-space link fidelity against predict_scores()
        ok, err = verify_local_fidelity(loc1, pred, proc_mat.rows[idx])
        assert ok, f"Fidelity error {err} for {family}"

        # Missing row idx=3 must honestly represent missingness without claiming causality
        if idx == 3:
            assert "drift" in loc1.data_reliability.missing_dimensions
            assert loc1.data_reliability.missing_feature_count > 0
            assert "not causal" in loc1.attribution_disclaimer.lower()


def test_domain_valid_perturbation_and_cross_seed_stability() -> None:
    _, raw_mat, y = _build_fixture_data()
    adapter = ImputedScaledAdapter(scale_unbounded=True)
    proc_mat = adapter.fit_transform(raw_mat)

    # Rule baseline monotonic check when all current-state risk scores rise 0.05 -> 0.90
    rule = RuleBaselinePredictor().fit(raw_mat.rows, y, seed=42)
    low_row = [0.05] * 6 + [0.0] * (len(raw_mat.feature_names) - 6)
    high_row = [0.90] * 6 + [0.0] * (len(raw_mat.feature_names) - 6)
    assert rule.predict_scores([high_row])[0] > rule.predict_scores([low_row])[0]

    # Logistic regression perturbation sensitivity on top attributed feature
    lr_1 = LogisticRiskPredictor(C=1.0).fit(proc_mat.rows, y, seed=101)
    lr_2 = LogisticRiskPredictor(C=1.0).fit(proc_mat.rows, y, seed=202)
    exp_1 = build_explainer(lr_1).explain_global(proc_mat.feature_names, proc_mat.rows, "D", "val")
    exp_2 = build_explainer(lr_2).explain_global(proc_mat.feature_names, proc_mat.rows, "D", "val")
    stability = compute_cross_seed_stability([exp_1, exp_2], top_k=10)
    assert stability["mean_jaccard_at_k"] == 1.0
    assert stability["mean_spearman_rho"] == pytest.approx(1.0)

    # Perturbing top-attributed feature changes prediction
    top_feat = exp_1.top_features[0].feature_name
    top_idx = proc_mat.feature_names.index(top_feat)
    base_row = list(proc_mat.rows[0])
    pert_row = list(base_row)
    pert_row[top_idx] = base_row[top_idx] + 3.0
    assert not math.isclose(
        lr_1.predict_scores([base_row])[0],
        lr_1.predict_scores([pert_row])[0],
        abs_tol=1e-6,
    )
