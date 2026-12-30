"""Unit and edge-case tests for Tier 1 Open Source Monitoring & Risk Normalization."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from app.engines.normalization import (
    AssessmentStatus,
    StructuredRiskAssessment,
    normalize_higher_is_better,
    normalize_lower_is_better,
    normalize_magnitude,
    normalize_metric_aware,
    normalize_operational_risk,
    normalize_proportion,
    validate_and_clip_score,
)
from app.monitoring.drift_monitor import DriftMonitor
from app.monitoring.fairness_monitor import FairnessMonitor
from app.monitoring.operational_monitor import OperationalMonitor, OperationalTelemetryCollector
from app.monitoring.performance_monitor import PerformanceMonitor
from app.monitoring.security_monitor import SecurityAnomalyMonitor
from app.schemas.common import DimensionName


def test_normalization_functions_and_edge_cases() -> None:
    assert validate_and_clip_score(-0.5) == 0.0
    assert validate_and_clip_score(1.8) == 1.0
    assert validate_and_clip_score(0.42) == 0.42

    with pytest.raises(ValueError):
        validate_and_clip_score(math.nan)
    with pytest.raises(ValueError):
        validate_and_clip_score(math.inf)

    # Higher-is-better (e.g. ROC-AUC)
    assert normalize_higher_is_better(0.90, 0.70, 0.20) == 1.0
    assert normalize_higher_is_better(0.90, 0.85, 0.20) == 0.25
    assert normalize_higher_is_better(0.90, 0.95, 0.20) == 0.0

    # Lower-is-better (e.g. log_loss / error_rate)
    assert normalize_lower_is_better(0.10, 0.30, 0.20) == 1.0
    assert normalize_lower_is_better(0.10, 0.15, 0.20) == 0.25
    assert normalize_lower_is_better(0.10, 0.05, 0.20) == 0.0

    assert normalize_metric_aware(0.90, 0.80, 0.20, higher_is_better=True) == 0.5
    assert normalize_metric_aware(0.10, 0.20, 0.20, higher_is_better=False) == 0.5

    assert normalize_magnitude(-0.15, 0.30) == 0.5
    assert normalize_proportion(5, 20) == 0.25

    with pytest.raises(ValueError):
        normalize_proportion(1, 0)

    # Operational risk formula
    op_risk = normalize_operational_risk(error_rate=0.10, p95_ms=125.0, sla_ms=250.0)
    assert op_risk == pytest.approx(0.5 * 0.10 + 0.5 * 0.50, abs=1e-6)

    op_with_res = normalize_operational_risk(
        error_rate=0.0,
        p95_ms=0.0,
        sla_ms=250.0,
        cpu_ratio=1.0,
        ram_ratio=1.0,
        include_resource_policy=True,
        cpu_threshold=0.80,
        ram_threshold=0.80,
        resource_weight=0.20,
    )
    assert op_with_res == pytest.approx(0.20, abs=1e-6)

    # Non-completed StructuredRiskAssessment never exposes a 0.0 risk score
    failed = StructuredRiskAssessment(
        dimension=DimensionName.DRIFT,
        risk_score=0.5,
        metric_name="test",
        metric_value=None,
        baseline_value=0.0,
        status=AssessmentStatus.FAILED,
        findings=["boom"],
    )
    assert failed.risk_score is None


def test_drift_monitor_evidently_and_scipy() -> None:
    rng = np.random.default_rng(42)
    ref = pd.DataFrame(
        {
            "age": rng.normal(35.0, 5.0, size=60),
            "income": rng.normal(50000.0, 5000.0, size=60),
            "segment": rng.choice(["A", "B"], size=60, p=[0.5, 0.5]),
        }
    )
    cur_drifted = pd.DataFrame(
        {
            "age": rng.normal(60.0, 5.0, size=60),
            "income": rng.normal(95000.0, 5000.0, size=60),
            "segment": rng.choice(["A", "B"], size=60, p=[0.95, 0.05]),
        }
    )

    monitor = DriftMonitor(min_samples=10)
    res = monitor.evaluate(ref, cur_drifted)
    assert res.status == AssessmentStatus.COMPLETED
    assert res.risk_score is not None and 0.3 <= res.risk_score <= 1.0
    assert res.evidence["drifted_columns_count"] >= 2

    # Custom ks_alpha propagation into Evidently and metadata
    strict_monitor = DriftMonitor(ks_alpha=0.01, min_samples=10)
    strict_res = strict_monitor.evaluate(ref, cur_drifted)
    assert strict_res.status == AssessmentStatus.COMPLETED
    assert strict_res.normalization_metadata["ks_alpha"] == 0.01
    assert strict_res.evidence["evidently"]["columns"]["age"]["threshold"] == 0.01

    # Edge cases
    assert (
        monitor.evaluate(pd.DataFrame(), cur_drifted).status == AssessmentStatus.INSUFFICIENT_DATA
    )
    assert (
        monitor.evaluate(ref.iloc[:3], cur_drifted.iloc[:3]).status
        == AssessmentStatus.INSUFFICIENT_DATA
    )
    assert (
        monitor.evaluate(pd.DataFrame({"x": [1.0] * 15}), pd.DataFrame({"y": [1.0] * 15})).status
        == AssessmentStatus.INSUFFICIENT_DATA
    )


def test_performance_monitor_sklearn_and_nannyml_cbpe() -> None:
    rng = np.random.default_rng(7)
    n = 80
    probs_ref = np.clip(rng.beta(2, 2, size=n), 0.05, 0.95)
    y_ref = (probs_ref > 0.5).astype(int)
    ref_df = pd.DataFrame({"y_true": y_ref, "y_pred": y_ref, "y_pred_proba": probs_ref})

    # Labeled current data (Scikit-learn path)
    cur_labeled = pd.DataFrame(
        {
            "y_true": y_ref,
            "y_pred": np.zeros(n, dtype=int),
            "y_pred_proba": np.full(n, 0.5),
        }
    )
    monitor = PerformanceMonitor(min_samples=20, max_drop_tolerance=0.25)
    res_sklearn = monitor.evaluate(
        current_data=cur_labeled,
        reference_data=ref_df,
        metric_name="accuracy",
        baseline_value=0.95,
    )
    assert res_sklearn.status == AssessmentStatus.COMPLETED
    assert res_sklearn.evidence["mode"] == "sklearn_ground_truth"
    assert res_sklearn.risk_score is not None and 0.0 <= res_sklearn.risk_score <= 1.0

    # Lower-is-better metric (log_loss)
    res_logloss = monitor.evaluate(
        current_data=cur_labeled,
        metric_name="log_loss",
        baseline_value=0.20,
    )
    assert res_logloss.status == AssessmentStatus.COMPLETED
    assert res_logloss.risk_score is not None and res_logloss.risk_score > 0.0

    # Unlabeled current data (NannyML CBPE path)
    cur_unlabeled = pd.DataFrame(
        {
            "y_pred_proba": np.clip(rng.uniform(0.35, 0.65, size=n), 0.05, 0.95),
            "y_pred": rng.integers(0, 2, size=n),
        }
    )
    res_cbpe = monitor.evaluate(
        current_data=cur_unlabeled,
        reference_data=ref_df,
        metric_name="roc_auc",
        baseline_value=0.95,
    )
    assert res_cbpe.status == AssessmentStatus.COMPLETED
    assert res_cbpe.evidence["mode"] == "nannyml_cbpe"
    assert res_cbpe.risk_score is not None and 0.0 <= res_cbpe.risk_score <= 1.0

    # Valid probability array when y_pred is omitted
    cur_proba_only = pd.DataFrame({"y_true": y_ref, "y_pred_proba": probs_ref})
    res_proba_acc = monitor.evaluate(
        current_data=cur_proba_only,
        metric_name="accuracy",
        baseline_value=0.95,
    )
    assert res_proba_acc.status == AssessmentStatus.COMPLETED
    assert res_proba_acc.risk_score is not None

    # Missing probability array for roc_auc -> INSUFFICIENT_DATA
    cur_no_proba = pd.DataFrame({"y_true": y_ref, "y_pred": y_ref})
    res_no_proba = monitor.evaluate(
        current_data=cur_no_proba,
        metric_name="roc_auc",
        baseline_value=0.95,
    )
    assert res_no_proba.status == AssessmentStatus.INSUFFICIENT_DATA
    assert res_no_proba.risk_score is None

    # Invalid probability data (> 1.0 or NaN) -> FAILED
    cur_bad_proba = pd.DataFrame({"y_true": y_ref, "y_pred_proba": np.full(n, 1.5)})
    res_bad_proba = monitor.evaluate(
        current_data=cur_bad_proba,
        metric_name="roc_auc",
        baseline_value=0.95,
    )
    assert res_bad_proba.status == AssessmentStatus.FAILED
    assert res_bad_proba.risk_score is None

    # Edge cases
    assert (
        monitor.evaluate(cur_unlabeled.iloc[:5], ref_df).status
        == AssessmentStatus.INSUFFICIENT_DATA
    )
    assert monitor.evaluate(cur_unlabeled, None).status == AssessmentStatus.INSUFFICIENT_DATA
    assert (
        monitor.evaluate(cur_labeled, metric_name="unknown_metric").status
        == AssessmentStatus.FAILED
    )


def test_fairness_monitor_fairlearn_and_missing_inputs() -> None:
    df_skewed = pd.DataFrame(
        {
            "sensitive_attribute": ["group_a"] * 25 + ["group_b"] * 25,
            "y_pred": [1] * 22 + [0] * 3 + [1] * 3 + [0] * 22,
            "y_true": [1] * 15 + [0] * 10 + [1] * 15 + [0] * 10,
        }
    )
    monitor = FairnessMonitor(min_samples=20, max_dp_diff_tolerance=0.25)

    dp_res = monitor.evaluate(df_skewed, metric_name="demographic_parity_difference")
    assert dp_res.status == AssessmentStatus.COMPLETED
    assert dp_res.risk_score == 1.0

    eo_res = monitor.evaluate(df_skewed, metric_name="equalized_odds_difference")
    assert eo_res.status == AssessmentStatus.COMPLETED
    assert eo_res.risk_score is not None and 0.0 < eo_res.risk_score <= 1.0

    # Missing sensitive attribute
    no_sens = df_skewed.drop(columns=["sensitive_attribute"])
    assert monitor.evaluate(no_sens).status == AssessmentStatus.INSUFFICIENT_DATA

    # Equalized odds without y_true
    no_y_true = df_skewed.drop(columns=["y_true"])
    assert (
        monitor.evaluate(no_y_true, metric_name="equalized_odds_difference").status
        == AssessmentStatus.INSUFFICIENT_DATA
    )

    # Single demographic group
    single_grp = df_skewed.copy()
    single_grp["sensitive_attribute"] = "group_a"
    assert monitor.evaluate(single_grp).status == AssessmentStatus.INSUFFICIENT_DATA


@pytest.mark.parametrize("algorithm", ["ecod", "iforest"])
def test_security_anomaly_monitor_pyod(algorithm: str) -> None:
    rng = np.random.default_rng(123)
    ref = pd.DataFrame(
        {
            "req_rate": rng.normal(10.0, 1.0, size=50),
            "payload_kb": rng.normal(2.0, 0.3, size=50),
        }
    )
    cur = pd.DataFrame(
        {
            "req_rate": np.concatenate([rng.normal(10.0, 1.0, size=18), [500.0, 600.0]]),
            "payload_kb": np.concatenate([rng.normal(2.0, 0.3, size=18), [150.0, 200.0]]),
        }
    )

    monitor = SecurityAnomalyMonitor(algorithm=algorithm, contamination=0.05, min_samples=10)
    monitor.fit(ref, cache_key=f"sys-{algorithm}")
    res = monitor.evaluate(cur, cache_key=f"sys-{algorithm}")
    assert res.status == AssessmentStatus.COMPLETED
    assert res.risk_score is not None and 0.0 < res.risk_score <= 1.0
    assert res.evidence["anomalous_requests"] >= 2
    assert res.evidence["total_monitored_requests"] == 20

    # Insufficient samples
    assert monitor.evaluate(cur.iloc[:3]).status == AssessmentStatus.INSUFFICIENT_DATA


def test_security_monitor_bounded_lru_cache_and_multi_system() -> None:
    rng = np.random.default_rng(77)
    ref = pd.DataFrame({"req_rate": rng.normal(10.0, 1.0, size=25)})
    cur = pd.DataFrame({"req_rate": rng.normal(10.0, 1.0, size=15)})

    monitor = SecurityAnomalyMonitor(algorithm="ecod", min_samples=10, max_cached_models=2)
    monitor.fit(ref, cache_key="sys-1")
    monitor.fit(ref, cache_key="sys-2")
    assert len(monitor._fitted_models) == 2

    # Access sys-1 so sys-2 becomes LRU
    res1 = monitor.evaluate(cur, cache_key="sys-1")
    assert res1.status == AssessmentStatus.COMPLETED

    # Insert sys-3 -> sys-2 should be evicted, sys-1 and sys-3 retained
    monitor.fit(ref, cache_key="sys-3")
    keys = [k[0] for k in monitor._fitted_models]
    assert keys == ["sys-1", "sys-3"]
    assert len(monitor._fitted_models) == 2


def test_operational_monitor_psutil_and_collector() -> None:
    collector = OperationalTelemetryCollector()
    for _ in range(18):
        collector.record(status_code=200, latency_ms=50.0)
    for _ in range(2):
        collector.record(status_code=500, latency_ms=300.0)

    monitor = OperationalMonitor(sla_ms=250.0, collector=collector)
    res = monitor.evaluate()
    assert res.status == AssessmentStatus.COMPLETED
    assert res.risk_score is not None and 0.0 < res.risk_score <= 1.0
    assert "cpu_percent" in res.evidence
    assert "ram_percent" in res.evidence
    assert res.evidence["error_rate"] == pytest.approx(0.10, abs=1e-6)

    # Invalid SLA -> FAILED
    bad_res = monitor.evaluate(sla_ms=0.0)
    assert bad_res.status == AssessmentStatus.FAILED
    assert bad_res.risk_score is None
