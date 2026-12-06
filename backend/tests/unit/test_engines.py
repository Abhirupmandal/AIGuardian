"""Unit tests for the five primary monitoring engines and separated policy layer."""

from app.engines.base import EngineContext, build_default_registry
from app.engines.drift import DriftEngine
from app.engines.fairness import FairnessEngine
from app.engines.operational_health import OperationalHealthEngine
from app.engines.performance import PerformanceEngine
from app.engines.security import SecurityEngine
from app.governance.policy import evaluate_snapshot_policy
from app.schemas.common import DimensionName, EngineStatus, RiskLevel


def _ctx(events: list[dict]) -> EngineContext:
    return EngineContext(
        system_id="00000000-0000-0000-0000-000000000001",
        baseline_config={"baseline_accuracy": 0.92, "latency_sla_ms": 200.0},
        thresholds_config={"drift_psi_critical": 0.50},
        raw_events=events,
    )


def test_registry_registers_five_primary_engines() -> None:
    registry = build_default_registry()
    dims = {e.dimension for e in registry.all_engines()}
    assert dims == {
        DimensionName.DRIFT,
        DimensionName.PERFORMANCE,
        DimensionName.FAIRNESS,
        DimensionName.SECURITY,
        DimensionName.OPERATIONAL_HEALTH,
    }


def test_drift_engine_normal_high_and_configurable_outlier_clipping() -> None:
    engine = DriftEngine()
    low = engine.evaluate(
        _ctx(
            [
                {
                    "drift": {
                        "feature_psi": 0.03,
                        "prediction_drift_js": 0.02,
                        "covariate_shift_score": 0.04,
                    }
                }
            ]
        )
    )
    assert low.status == EngineStatus.OK
    assert low.severity == RiskLevel.LOW
    assert low.indicator_coverage == 1.0
    assert low.confidence is None
    assert low.risk_score is not None and low.risk_score < 0.25

    custom_ctx = EngineContext(
        system_id="00000000-0000-0000-0000-000000000001",
        baseline_config={},
        thresholds_config={"drift_psi_critical": 0.50, "drift_psi_outlier_upper": 1.0},
        raw_events=[
            {
                "drift": {
                    "feature_psi": 1.5,
                    "prediction_drift_js": 0.0,
                    "covariate_shift_score": 0.0,
                }
            }
        ],
    )
    clipped = engine.evaluate(custom_ctx)
    assert clipped.outliers_clipped == 1
    assert clipped.indicators["avg_feature_psi"] == 1.0
    assert clipped.normalization_metadata["thresholds"]["drift_psi_outlier_upper"] == 1.0


def test_performance_engine_sla_breach_missing_and_configurable_outlier() -> None:
    engine = PerformanceEngine()
    breach = engine.evaluate(
        _ctx(
            [
                {
                    "performance": {
                        "accuracy": 0.65,
                        "latency_p95_ms": 800.0,
                        "error_rate": 0.12,
                        "avg_confidence": 0.55,
                    }
                }
            ]
        )
    )
    assert breach.status == EngineStatus.OK
    assert breach.indicator_coverage == 1.0
    assert breach.confidence is None
    assert breach.risk_score is not None and breach.risk_score >= 0.75

    custom_ctx = EngineContext(
        system_id="00000000-0000-0000-0000-000000000001",
        baseline_config={"baseline_accuracy": 0.92, "latency_sla_ms": 200.0},
        thresholds_config={"performance_latency_outlier_upper_ms": 500.0},
        raw_events=[{"performance": {"latency_p95_ms": 900.0}}],
    )
    clipped = engine.evaluate(custom_ctx)
    assert clipped.outliers_clipped == 1
    assert clipped.indicators["avg_latency_p95_ms"] == 500.0
    assert (
        clipped.normalization_metadata["thresholds"]["performance_latency_outlier_upper_ms"]
        == 500.0
    )

    missing = engine.evaluate(_ctx([{"drift": {"feature_psi": 0.1}}]))
    assert missing.status == EngineStatus.INSUFFICIENT_DATA
    assert missing.risk_score is None
    assert missing.indicator_coverage == 0.0
    assert missing.confidence is None
    assert missing.severity == RiskLevel.UNKNOWN


def test_fairness_engine_four_fifths_rule() -> None:
    engine = FairnessEngine()
    skewed = engine.evaluate(
        _ctx(
            [
                {
                    "fairness": {
                        "demographic_parity_diff": 0.22,
                        "equalized_odds_diff": 0.20,
                        "disparate_impact_ratio": 0.60,
                    }
                }
            ]
        )
    )
    assert skewed.risk_score is not None and skewed.risk_score >= 0.75
    assert any("0.80" in f for f in skewed.findings)


def test_security_engine_injection_and_exfiltration() -> None:
    engine = SecurityEngine()
    incident = engine.evaluate(
        _ctx(
            [
                {
                    "security": {
                        "prompt_injection_rate": 0.05,
                        "adversarial_evasion_rate": 0.04,
                        "data_exfiltration_attempt_rate": 0.02,
                        "unauthorized_access_rate": 0.04,
                    }
                }
            ]
        )
    )
    assert incident.status == EngineStatus.OK
    assert incident.risk_score is not None and incident.risk_score >= 0.75
    assert incident.severity == RiskLevel.CRITICAL
    assert any("exfiltration" in f.lower() for f in incident.findings)

    missing = engine.evaluate(_ctx([{"drift": {"feature_psi": 0.1}}]))
    assert missing.status == EngineStatus.INSUFFICIENT_DATA
    assert missing.risk_score is None


def test_operational_health_engine_saturation_and_availability() -> None:
    engine = OperationalHealthEngine()
    degraded = engine.evaluate(
        _ctx(
            [
                {
                    "operational_health": {
                        "availability_ratio": 0.94,
                        "cpu_saturation_ratio": 0.95,
                        "memory_saturation_ratio": 0.92,
                        "dependency_timeout_rate": 0.09,
                    }
                }
            ]
        )
    )
    assert degraded.status == EngineStatus.OK
    assert degraded.risk_score is not None and degraded.risk_score >= 0.75
    assert degraded.severity == RiskLevel.CRITICAL


def test_separated_governance_policy_evaluation() -> None:
    report = evaluate_snapshot_policy(
        risk_tier="critical",
        overall_risk_score=0.80,
        risk_level=RiskLevel.CRITICAL,
        has_degraded_dimensions=True,
    )
    assert not report.compliant
    assert "CRITICAL_TIER_RISK_THRESHOLD_EXCEEDED" in report.triggered_policies
    assert "MANDATORY_INCIDENT_REVIEW_REQUIRED" in report.triggered_policies
    assert "DEGRADED_TELEMETRY_AUDIT_FLAG" in report.triggered_policies
