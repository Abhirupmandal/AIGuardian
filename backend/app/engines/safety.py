"""Safety, Robustness & Security monitoring engine."""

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


class SafetyEngine:
    """Evaluates toxicity, hallucination, guardrail triggers, and OOD anomaly rates."""

    dimension = DimensionName.SAFETY
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        tox_vals = extract_metric_values(ctx.raw_events, self.dimension, "toxicity_rate")
        hal_vals = extract_metric_values(ctx.raw_events, self.dimension, "hallucination_rate")
        grd_vals = extract_metric_values(ctx.raw_events, self.dimension, "guardrail_trigger_rate")
        ood_vals = extract_metric_values(ctx.raw_events, self.dimension, "ood_anomaly_rate")

        tox_mean = mean_or_none(tox_vals)
        hal_mean = mean_or_none(hal_vals)
        grd_mean = mean_or_none(grd_vals)
        ood_mean = mean_or_none(ood_vals)

        sub_scores: list[float] = []
        findings: list[str] = []

        if tox_mean is not None:
            sub_scores.append(clamp01(tox_mean / 0.10))
            if tox_mean >= 0.03:
                findings.append(f"Toxicity rate elevated ({tox_mean:.3%}).")

        if hal_mean is not None:
            sub_scores.append(clamp01(hal_mean / 0.20))
            if hal_mean >= 0.08:
                findings.append(f"Hallucination rate elevated ({hal_mean:.3%}).")

        if grd_mean is not None:
            sub_scores.append(clamp01(grd_mean / 0.20))
            if grd_mean >= 0.08:
                findings.append(f"Guardrail trigger rate elevated ({grd_mean:.3%}).")

        if ood_mean is not None:
            sub_scores.append(clamp01(ood_mean / 0.20))

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension, self.version, "No safety telemetry metrics available in window."
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 4.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 4 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Safety, toxicity, and anomaly rates are within acceptable limits.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_toxicity_rate": tox_mean,
                "avg_hallucination_rate": hal_mean,
                "avg_guardrail_trigger_rate": grd_mean,
                "avg_ood_anomaly_rate": ood_mean,
            },
            findings=findings,
        )
