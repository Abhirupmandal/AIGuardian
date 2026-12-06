"""Security monitoring engine (prompt injection, adversarial evasion, exfiltration, access)."""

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


class SecurityEngine:
    """Evaluates adversarial, injection, exfiltration, and unauthorized access risk."""

    dimension = DimensionName.SECURITY
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        inj_vals = extract_metric_values(ctx.raw_events, self.dimension, "prompt_injection_rate")
        eva_vals = extract_metric_values(
            ctx.raw_events, self.dimension, "adversarial_evasion_rate"
        )
        exf_vals = extract_metric_values(
            ctx.raw_events, self.dimension, "data_exfiltration_attempt_rate"
        )
        acc_vals = extract_metric_values(
            ctx.raw_events, self.dimension, "unauthorized_access_rate"
        )

        inj_mean = mean_or_none(inj_vals)
        eva_mean = mean_or_none(eva_vals)
        exf_mean = mean_or_none(exf_vals)
        acc_mean = mean_or_none(acc_vals)

        sub_scores: list[float] = []
        findings: list[str] = []

        inj_crit = ctx.thresholds_config.get("security_injection_critical", 0.05)
        if inj_mean is not None:
            sub_scores.append(clamp01(inj_mean / max(inj_crit, 1e-6)))
            if inj_mean >= 0.02:
                findings.append(f"Prompt injection rate elevated ({inj_mean:.2%}).")

        if eva_mean is not None:
            sub_scores.append(clamp01(eva_mean / 0.05))
            if eva_mean >= 0.02:
                findings.append(f"Adversarial evasion rate elevated ({eva_mean:.2%}).")

        if exf_mean is not None:
            sub_scores.append(clamp01(exf_mean / 0.02))
            if exf_mean > 0.0:
                findings.append(f"Data exfiltration attempts detected ({exf_mean:.2%}).")

        if acc_mean is not None:
            sub_scores.append(clamp01(acc_mean / 0.05))
            if acc_mean >= 0.01:
                findings.append(f"Unauthorized access anomaly rate elevated ({acc_mean:.2%}).")

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension,
                self.version,
                "No security telemetry metrics available in window.",
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 4.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 4 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Security threat and access anomaly rates are within baseline limits.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_prompt_injection_rate": inj_mean,
                "avg_adversarial_evasion_rate": eva_mean,
                "avg_data_exfiltration_attempt_rate": exf_mean,
                "avg_unauthorized_access_rate": acc_mean,
            },
            findings=findings,
        )
