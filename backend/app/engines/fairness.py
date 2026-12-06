"""Fairness & Bias monitoring engine."""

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


class FairnessEngine:
    """Evaluates demographic parity, equalized odds, and disparate impact."""

    dimension = DimensionName.FAIRNESS
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        dp_vals = extract_metric_values(ctx.raw_events, self.dimension, "demographic_parity_diff")
        eo_vals = extract_metric_values(ctx.raw_events, self.dimension, "equalized_odds_diff")
        di_vals = extract_metric_values(ctx.raw_events, self.dimension, "disparate_impact_ratio")

        dp_mean = mean_or_none(dp_vals)
        eo_mean = mean_or_none(eo_vals)
        di_mean = mean_or_none(di_vals)

        sub_scores: list[float] = []
        findings: list[str] = []

        if dp_mean is not None:
            sub_scores.append(clamp01(dp_mean / 0.25))
            if dp_mean >= 0.10:
                findings.append(f"Demographic parity difference elevated ({dp_mean:.3f}).")

        if eo_mean is not None:
            sub_scores.append(clamp01(eo_mean / 0.25))
            if eo_mean >= 0.10:
                findings.append(f"Equalized odds difference elevated ({eo_mean:.3f}).")

        if di_mean is not None:
            # Ideal disparate impact ratio is 1.0; < 0.80 violates the four-fifths rule
            deviation = max(0.0, 1.0 - di_mean) if di_mean <= 1.0 else max(0.0, di_mean - 1.0)
            sub_scores.append(clamp01(deviation / 0.40))
            if di_mean < 0.80:
                findings.append(f"Disparate impact ratio ({di_mean:.3f}) below 0.80 threshold.")

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension,
                self.version,
                "No fairness telemetry metrics available in window.",
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 3.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 3 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Subgroup fairness metrics satisfy parity thresholds.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_demographic_parity_diff": dp_mean,
                "avg_equalized_odds_diff": eo_mean,
                "avg_disparate_impact_ratio": di_mean,
            },
            findings=findings,
        )
