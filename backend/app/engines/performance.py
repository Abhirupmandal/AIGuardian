"""Model Performance & Reliability monitoring engine."""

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


class PerformanceEngine:
    """Evaluates accuracy degradation, p95 latency SLA breaches, error rate, and confidence."""

    dimension = DimensionName.PERFORMANCE
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        acc_vals = extract_metric_values(ctx.raw_events, self.dimension, "accuracy")
        lat_vals = extract_metric_values(ctx.raw_events, self.dimension, "latency_p95_ms")
        err_vals = extract_metric_values(ctx.raw_events, self.dimension, "error_rate")
        conf_vals = extract_metric_values(ctx.raw_events, self.dimension, "avg_confidence")

        acc_mean = mean_or_none(acc_vals)
        lat_mean = mean_or_none(lat_vals)
        err_mean = mean_or_none(err_vals)
        conf_mean = mean_or_none(conf_vals)

        baseline_acc = ctx.baseline_config.get("baseline_accuracy", 0.92)
        latency_sla_ms = ctx.baseline_config.get("latency_sla_ms", 250.0)

        sub_scores: list[float] = []
        findings: list[str] = []

        if acc_mean is not None:
            acc_drop = max(0.0, baseline_acc - acc_mean)
            sub_scores.append(clamp01(acc_drop / 0.30))
            if acc_drop >= 0.08:
                findings.append(
                    f"Accuracy dropped to {acc_mean:.3f} (baseline {baseline_acc:.3f})."
                )

        if lat_mean is not None:
            lat_ratio = max(0.0, (lat_mean - latency_sla_ms) / max(latency_sla_ms, 1.0))
            sub_scores.append(clamp01(lat_ratio / 2.0))
            if lat_mean > latency_sla_ms * 1.5:
                findings.append(
                    f"p95 latency ({lat_mean:.1f} ms) exceeds SLA ({latency_sla_ms:.1f} ms)."
                )

        if err_mean is not None:
            sub_scores.append(clamp01(err_mean / 0.15))
            if err_mean >= 0.05:
                findings.append(f"Elevated error rate ({err_mean:.3%}).")

        if conf_mean is not None:
            sub_scores.append(clamp01(max(0.0, 0.85 - conf_mean) / 0.35))

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension,
                self.version,
                "No performance telemetry metrics available in window.",
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 4.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 4 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Model accuracy, latency, and error rates are within SLA.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_accuracy": acc_mean,
                "avg_latency_p95_ms": lat_mean,
                "avg_error_rate": err_mean,
                "avg_confidence": conf_mean,
            },
            findings=findings,
        )
