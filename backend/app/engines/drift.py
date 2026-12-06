"""Data & Concept Drift monitoring engine."""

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


class DriftEngine:
    """Evaluates input feature PSI, prediction drift, and covariate shift."""

    dimension = DimensionName.DRIFT
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        psi_vals = extract_metric_values(ctx.raw_events, self.dimension, "feature_psi")
        js_vals = extract_metric_values(ctx.raw_events, self.dimension, "prediction_drift_js")
        cov_vals = extract_metric_values(ctx.raw_events, self.dimension, "covariate_shift_score")

        psi_mean = mean_or_none(psi_vals)
        js_mean = mean_or_none(js_vals)
        cov_mean = mean_or_none(cov_vals)

        sub_scores: list[float] = []
        findings: list[str] = []

        psi_crit = ctx.thresholds_config.get("drift_psi_critical", 0.50)
        if psi_mean is not None:
            sub_scores.append(clamp01(psi_mean / max(psi_crit, 1e-6)))
            if psi_mean >= 0.25:
                findings.append(f"Elevated feature PSI detected ({psi_mean:.3f}).")

        if js_mean is not None:
            sub_scores.append(clamp01(js_mean / 0.50))
            if js_mean >= 0.20:
                findings.append(f"Prediction distribution JS divergence elevated ({js_mean:.3f}).")

        if cov_mean is not None:
            sub_scores.append(clamp01(cov_mean / 0.60))

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension, self.version, "No drift telemetry metrics available in window."
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 3.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 3 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Input and prediction distributions remain within baseline bounds.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_feature_psi": psi_mean,
                "avg_prediction_drift_js": js_mean,
                "avg_covariate_shift": cov_mean,
            },
            findings=findings,
        )
