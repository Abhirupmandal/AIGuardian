"""Explainability & Governance Compliance monitoring engine."""

from app.engines.base import (
    DimensionEvaluation,
    EngineContext,
    clamp01,
    extract_metric_values,
    insufficient_data_evaluation,
    mean_or_none,
    score_to_severity,
)
from app.schemas.common import DimensionName, EngineStatus


class GovernanceEngine:
    """Evaluates explanation coverage, PII leakage, audit completeness, and policy violations."""

    dimension = DimensionName.GOVERNANCE
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        exp_vals = extract_metric_values(ctx.raw_events, self.dimension, "explanation_coverage")
        pii_vals = extract_metric_values(ctx.raw_events, self.dimension, "pii_leak_rate")
        aud_vals = extract_metric_values(ctx.raw_events, self.dimension, "audit_log_completeness")
        pol_vals = extract_metric_values(ctx.raw_events, self.dimension, "policy_violation_count")

        exp_mean = mean_or_none(exp_vals)
        pii_mean = mean_or_none(pii_vals)
        aud_mean = mean_or_none(aud_vals)
        pol_total = int(sum(pol_vals)) if pol_vals else None

        sub_scores: list[float] = []
        findings: list[str] = []

        if exp_mean is not None:
            sub_scores.append(clamp01(1.0 - exp_mean))
            if exp_mean < 0.85:
                findings.append(f"Explanation coverage below target ({exp_mean:.1%}).")

        if pii_mean is not None:
            sub_scores.append(clamp01(pii_mean / 0.02))
            if pii_mean > 0.0:
                findings.append(f"PII leakage detected in telemetry ({pii_mean:.3%}).")

        if aud_mean is not None:
            sub_scores.append(clamp01(1.0 - aud_mean))
            if aud_mean < 0.98:
                findings.append(f"Audit log completeness degraded ({aud_mean:.1%}).")

        if pol_total is not None:
            sub_scores.append(clamp01(pol_total / max(len(pol_vals), 1) / 3.0))
            if pol_total > 0:
                findings.append(f"{pol_total} policy violation(s) recorded in window.")

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension,
                self.version,
                "No governance telemetry metrics available in window.",
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 4.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 4 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Governance, auditability, and PII controls are compliant.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_explanation_coverage": exp_mean,
                "avg_pii_leak_rate": pii_mean,
                "avg_audit_log_completeness": aud_mean,
                "total_policy_violations": float(pol_total) if pol_total is not None else None,
            },
            findings=findings,
        )
