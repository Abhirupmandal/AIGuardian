"""Auxiliary Safety monitoring capability (optional, outside the 5 primary dimensions)."""

from dataclasses import dataclass
from typing import Any

from app.engines.base import clamp01, mean_or_none, score_to_severity
from app.schemas.common import EngineStatus, RiskLevel


@dataclass(frozen=True)
class AuxiliarySafetyResult:
    """Output of the optional auxiliary Safety capability."""

    capability: str
    risk_score: float | None
    severity: RiskLevel
    status: EngineStatus
    indicators: dict[str, float | None]
    findings: list[str]


class SafetyEngine:
    """Optional independent Safety monitor (toxicity, hallucination, guardrails, OOD)."""

    capability = "safety"
    version = "1.0.0"

    def evaluate(self, raw_safety_events: list[dict[str, Any]]) -> AuxiliarySafetyResult:
        def _vals(field: str) -> list[float]:
            out: list[float] = []
            for raw in raw_safety_events:
                block = raw.get("safety")
                if isinstance(block, dict) and block.get(field) is not None:
                    out.append(float(block[field]))
            return out

        tox_mean = mean_or_none(_vals("toxicity_rate"))
        hal_mean = mean_or_none(_vals("hallucination_rate"))
        grd_mean = mean_or_none(_vals("guardrail_trigger_rate"))
        ood_mean = mean_or_none(_vals("ood_anomaly_rate"))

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
        if ood_mean is not None:
            sub_scores.append(clamp01(ood_mean / 0.20))

        if not sub_scores:
            return AuxiliarySafetyResult(
                capability=self.capability,
                risk_score=None,
                severity=RiskLevel.UNKNOWN,
                status=EngineStatus.INSUFFICIENT_DATA,
                indicators={},
                findings=["No auxiliary safety metrics provided."],
            )

        risk_score = round(clamp01(sum(sub_scores) / len(sub_scores)), 4)
        status = EngineStatus.OK if len(sub_scores) == 4 else EngineStatus.DEGRADED
        return AuxiliarySafetyResult(
            capability=self.capability,
            risk_score=risk_score,
            severity=score_to_severity(risk_score),
            status=status,
            indicators={
                "avg_toxicity_rate": tox_mean,
                "avg_hallucination_rate": hal_mean,
                "avg_guardrail_trigger_rate": grd_mean,
                "avg_ood_anomaly_rate": ood_mean,
            },
            findings=findings or ["Auxiliary safety rates within acceptable limits."],
        )
