"""Policy and compliance evaluation separated from the five core monitoring engines."""

from dataclasses import dataclass

from app.schemas.common import RiskLevel


@dataclass(frozen=True)
class PolicyComplianceReport:
    """Result of evaluating a MetricSnapshot against organizational governance policies."""

    compliant: bool
    triggered_policies: list[str]


def evaluate_snapshot_policy(
    risk_tier: str,
    overall_risk_score: float | None,
    risk_level: RiskLevel,
    has_degraded_dimensions: bool,
) -> PolicyComplianceReport:
    """Evaluate organizational governance rules on a completed MetricSnapshot."""
    triggered: list[str] = []

    if risk_tier == "critical" and overall_risk_score is not None and overall_risk_score >= 0.50:
        triggered.append("CRITICAL_TIER_RISK_THRESHOLD_EXCEEDED")

    if risk_level == RiskLevel.CRITICAL:
        triggered.append("MANDATORY_INCIDENT_REVIEW_REQUIRED")

    if has_degraded_dimensions and risk_tier in ("high", "critical"):
        triggered.append("DEGRADED_TELEMETRY_AUDIT_FLAG")

    return PolicyComplianceReport(
        compliant=len(triggered) == 0,
        triggered_policies=triggered,
    )
