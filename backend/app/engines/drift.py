"""Data & Concept Drift monitoring engine."""

from app.engines.base import (
    DimensionEvaluation,
    EngineContext,
    build_availability,
    clamp01,
    extract_metric_values,
    insufficient_data_evaluation,
    mean_or_none,
    score_to_severity,
)
from app.engines.normalization import clip_outliers
from app.schemas.common import DimensionName, EngineStatus

EXPECTED_DRIFT_INDICATORS = ("feature_psi", "prediction_drift_js", "covariate_shift_score")


class DriftEngine:
    """Evaluates input feature PSI, prediction drift, and covariate shift."""

    dimension = DimensionName.DRIFT
    version = "1.1.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        psi_crit = ctx.thresholds_config.get("drift_psi_critical", 0.50)
        psi_outlier_upper = ctx.thresholds_config.get("drift_psi_outlier_upper", 2.0)

        raw_psi = extract_metric_values(ctx.raw_events, self.dimension, "feature_psi")
        psi_vals, psi_clipped = clip_outliers(raw_psi, lower=0.0, upper=psi_outlier_upper)
        js_vals = extract_metric_values(ctx.raw_events, self.dimension, "prediction_drift_js")
        cov_vals = extract_metric_values(ctx.raw_events, self.dimension, "covariate_shift_score")

        psi_mean = mean_or_none(psi_vals)
        js_mean = mean_or_none(js_vals)
        cov_mean = mean_or_none(cov_vals)

        available: list[str] = []
        sub_scores: list[float] = []
        findings: list[str] = []

        if psi_mean is not None:
            available.append("feature_psi")
            sub_scores.append(clamp01(psi_mean / max(psi_crit, 1e-6)))
            if psi_mean >= 0.25:
                findings.append(f"Elevated feature PSI detected ({psi_mean:.3f}).")
        if psi_clipped > 0:
            findings.append(
                f"Clipped {psi_clipped} extreme feature_psi outlier(s) > {psi_outlier_upper}."
            )

        if js_mean is not None:
            available.append("prediction_drift_js")
            sub_scores.append(clamp01(js_mean / 0.50))
            if js_mean >= 0.20:
                findings.append(f"Prediction distribution JS divergence elevated ({js_mean:.3f}).")

        if cov_mean is not None:
            available.append("covariate_shift_score")
            sub_scores.append(clamp01(cov_mean / 0.60))

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension,
                self.version,
                "No drift telemetry metrics available in window.",
                EXPECTED_DRIFT_INDICATORS,
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        availability = build_availability(available, EXPECTED_DRIFT_INDICATORS)
        indicator_coverage = float(availability["availability_ratio"])
        status = (
            EngineStatus.OK
            if len(available) == len(EXPECTED_DRIFT_INDICATORS)
            else EngineStatus.DEGRADED
        )
        if not findings:
            findings.append("Input and prediction distributions remain within baseline bounds.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            indicator_coverage=indicator_coverage,
            confidence=None,
            engine_version=self.version,
            indicators={
                "avg_feature_psi": psi_mean,
                "avg_prediction_drift_js": js_mean,
                "avg_covariate_shift": cov_mean,
            },
            findings=findings,
            measurement_availability=availability,
            outliers_clipped=psi_clipped,
            normalization_metadata={
                "formula": "mean(clip01(psi/psi_crit), clip01(js/0.50), clip01(cov/0.60))",
                "thresholds": {
                    "drift_psi_critical": psi_crit,
                    "drift_psi_outlier_upper": psi_outlier_upper,
                },
            },
        )
