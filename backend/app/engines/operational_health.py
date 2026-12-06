"""Operational Health monitoring engine (availability, CPU/memory saturation, timeouts)."""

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


class OperationalHealthEngine:
    """Evaluates infrastructure saturation, service availability, and dependency timeouts."""

    dimension = DimensionName.OPERATIONAL_HEALTH
    version = "1.0.0"

    def evaluate(self, ctx: EngineContext) -> DimensionEvaluation:
        avail_vals = extract_metric_values(ctx.raw_events, self.dimension, "availability_ratio")
        cpu_vals = extract_metric_values(ctx.raw_events, self.dimension, "cpu_saturation_ratio")
        mem_vals = extract_metric_values(ctx.raw_events, self.dimension, "memory_saturation_ratio")
        tmo_vals = extract_metric_values(
            ctx.raw_events, self.dimension, "dependency_timeout_rate"
        )

        avail_mean = mean_or_none(avail_vals)
        cpu_mean = mean_or_none(cpu_vals)
        mem_mean = mean_or_none(mem_vals)
        tmo_mean = mean_or_none(tmo_vals)

        sub_scores: list[float] = []
        findings: list[str] = []

        if avail_mean is not None:
            # 1.0 availability -> 0.0 risk; 0.95 availability -> 1.0 risk
            sub_scores.append(clamp01((1.0 - avail_mean) / 0.05))
            if avail_mean < 0.995:
                findings.append(f"Service availability degraded ({avail_mean:.2%}).")

        if cpu_mean is not None:
            sub_scores.append(clamp01(max(0.0, cpu_mean - 0.50) / 0.50))
            if cpu_mean >= 0.85:
                findings.append(f"High CPU saturation ({cpu_mean:.1%}).")

        if mem_mean is not None:
            sub_scores.append(clamp01(max(0.0, mem_mean - 0.50) / 0.50))
            if mem_mean >= 0.85:
                findings.append(f"High memory saturation ({mem_mean:.1%}).")

        if tmo_mean is not None:
            sub_scores.append(clamp01(tmo_mean / 0.10))
            if tmo_mean >= 0.03:
                findings.append(f"Elevated dependency timeout rate ({tmo_mean:.2%}).")

        if not sub_scores:
            return insufficient_data_evaluation(
                self.dimension,
                self.version,
                "No operational health telemetry metrics available in window.",
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        confidence = round(len(sub_scores) / 4.0, 4)
        status = EngineStatus.OK if len(sub_scores) == 4 else EngineStatus.DEGRADED
        if not findings:
            findings.append("Service availability and compute saturation are healthy.")

        return DimensionEvaluation(
            dimension=self.dimension,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            confidence=confidence,
            engine_version=self.version,
            indicators={
                "avg_availability_ratio": avail_mean,
                "avg_cpu_saturation_ratio": cpu_mean,
                "avg_memory_saturation_ratio": mem_mean,
                "avg_dependency_timeout_rate": tmo_mean,
            },
            findings=findings,
        )
