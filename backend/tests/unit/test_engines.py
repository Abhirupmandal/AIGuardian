"""Unit tests for the five independent monitoring engines."""

from app.engines.base import EngineContext, build_default_registry
from app.engines.drift import DriftEngine
from app.engines.fairness import FairnessEngine
from app.engines.governance import GovernanceEngine
from app.engines.performance import PerformanceEngine
from app.engines.safety import SafetyEngine
from app.schemas.common import DimensionName, EngineStatus, RiskLevel


def _ctx(events: list[dict]) -> EngineContext:
    return EngineContext(
        system_id="00000000-0000-0000-0000-000000000001",
        baseline_config={"baseline_accuracy": 0.92, "latency_sla_ms": 200.0},
        thresholds_config={"drift_psi_critical": 0.50},
        raw_events=events,
    )


def test_registry_registers_five_engines() -> None:
    registry = build_default_registry()
    dims = {e.dimension for e in registry.all_engines()}
    assert dims == {
        DimensionName.DRIFT,
        DimensionName.PERFORMANCE,
        DimensionName.FAIRNESS,
        DimensionName.SAFETY,
        DimensionName.GOVERNANCE,
    }


def test_drift_engine_normal_and_high_risk() -> None:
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
    assert low.risk_score is not None and low.risk_score < 0.25

    high = engine.evaluate(
        _ctx(
            [
                {
                    "drift": {
                        "feature_psi": 0.45,
                        "prediction_drift_js": 0.40,
                        "covariate_shift_score": 0.50,
                    }
                }
            ]
        )
    )
    assert high.risk_score is not None and high.risk_score >= 0.75
    assert high.severity == RiskLevel.CRITICAL


def test_performance_engine_sla_breach_and_missing_data() -> None:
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
    assert breach.risk_score is not None and breach.risk_score >= 0.75

    missing = engine.evaluate(_ctx([{"drift": {"feature_psi": 0.1}}]))
    assert missing.status == EngineStatus.INSUFFICIENT_DATA
    assert missing.risk_score is None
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


def test_safety_engine_toxicity_and_hallucination() -> None:
    engine = SafetyEngine()
    incident = engine.evaluate(
        _ctx(
            [
                {
                    "safety": {
                        "toxicity_rate": 0.09,
                        "hallucination_rate": 0.18,
                        "guardrail_trigger_rate": 0.16,
                        "ood_anomaly_rate": 0.15,
                    }
                }
            ]
        )
    )
    assert incident.risk_score is not None and incident.risk_score >= 0.75
    assert incident.severity == RiskLevel.CRITICAL


def test_governance_engine_pii_and_policy_violations() -> None:
    engine = GovernanceEngine()
    res = engine.evaluate(
        _ctx(
            [
                {
                    "governance": {
                        "explanation_coverage": 0.60,
                        "pii_leak_rate": 0.02,
                        "audit_log_completeness": 0.80,
                        "policy_violation_count": 3,
                    }
                }
            ]
        )
    )
    assert res.status == EngineStatus.OK
    assert res.risk_score is not None and res.risk_score >= 0.50
    assert any("PII" in f for f in res.findings)
