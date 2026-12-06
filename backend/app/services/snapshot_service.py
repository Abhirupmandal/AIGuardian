"""Snapshot orchestrator combining five monitoring engines into immutable MetricSnapshots."""

import uuid
from datetime import UTC, datetime, timedelta
from statistics import fmean
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InsufficientDataError, NotFoundError
from app.engines.base import (
    DimensionEvaluation,
    EngineContext,
    EngineRegistry,
    build_default_registry,
    score_to_severity,
)
from app.governance.policy import evaluate_snapshot_policy
from app.models.snapshot import MetricSnapshot
from app.repositories.snapshot_repo import SnapshotRepository
from app.repositories.system_repo import SystemRepository
from app.repositories.telemetry_repo import TelemetryRepository
from app.schemas.common import DimensionName, EngineStatus

DEFAULT_DIMENSION_WEIGHTS: dict[DimensionName, float] = {
    DimensionName.DRIFT: 0.20,
    DimensionName.PERFORMANCE: 0.20,
    DimensionName.FAIRNESS: 0.20,
    DimensionName.SECURITY: 0.20,
    DimensionName.OPERATIONAL_HEALTH: 0.20,
}


class SnapshotService:
    """Coordinates windowed telemetry retrieval, 5-engine evaluation, and snapshot storage."""

    def __init__(
        self,
        session: AsyncSession,
        registry: EngineRegistry | None = None,
    ) -> None:
        self.session = session
        self.systems = SystemRepository(session)
        self.telemetry = TelemetryRepository(session)
        self.snapshots = SnapshotRepository(session)
        self.registry = registry or build_default_registry()

    async def evaluate_and_store(
        self,
        system_id: uuid.UUID,
        window_minutes: int = 60,
        now: datetime | None = None,
    ) -> MetricSnapshot:
        """Evaluate telemetry in the trailing window and persist a new MetricSnapshot."""
        system = await self.systems.get_by_id(system_id)
        if system is None:
            raise NotFoundError(f"AI system '{system_id}' not found.")

        window_end = now or datetime.now(UTC)
        window_start = window_end - timedelta(minutes=window_minutes)
        events = await self.telemetry.list_window(system_id, window_start, window_end)
        if not events:
            raise InsufficientDataError(
                f"No telemetry events found for system '{system_id}' in the last {window_minutes}m."
            )

        ctx = EngineContext(
            system_id=str(system.id),
            baseline_config=system.baseline_config or {},
            thresholds_config=system.thresholds_config or {},
            raw_events=[e.raw_metrics for e in events],
        )

        evaluations: list[DimensionEvaluation] = [
            engine.evaluate(ctx) for engine in self.registry.all_engines()
        ]

        overall_score, has_degraded = _compute_composite_risk(
            evaluations, system.thresholds_config or {}
        )
        risk_level = score_to_severity(overall_score)

        dimension_scores: dict[str, Any] = {}
        dimension_details: dict[str, Any] = {}
        engine_versions: dict[str, str] = {}

        for ev in evaluations:
            key = ev.dimension.value
            dimension_scores[key] = {
                "risk_score": ev.risk_score,
                "severity": ev.severity.value,
                "status": ev.status.value,
                "confidence": ev.confidence,
                "engine_version": ev.engine_version,
            }
            dimension_details[key] = {
                "indicators": ev.indicators,
                "findings": ev.findings,
            }
            engine_versions[key] = ev.engine_version

        policy_report = evaluate_snapshot_policy(
            risk_tier=system.risk_tier,
            overall_risk_score=overall_score,
            risk_level=risk_level,
            has_degraded_dimensions=has_degraded,
        )

        quality_scores = [float(e.data_quality_score) for e in events]
        missing_occurrences = sum(len(e.missing_fields or []) for e in events)
        data_quality_summary = {
            "avg_quality_score": round(fmean(quality_scores), 4),
            "min_quality_score": round(min(quality_scores), 4),
            "missing_field_occurrences": missing_occurrences,
            "policy_compliant": policy_report.compliant,
            "triggered_policies": policy_report.triggered_policies,
        }

        snapshot = MetricSnapshot(
            system_id=system.id,
            snapshot_timestamp=window_end,
            window_start=window_start,
            window_end=window_end,
            sample_count=len(events),
            overall_risk_score=overall_score,
            risk_level=risk_level.value,
            has_degraded_dimensions=has_degraded,
            dimension_scores=dimension_scores,
            dimension_details=dimension_details,
            data_quality_summary=data_quality_summary,
            engine_versions=engine_versions,
        )
        return await self.snapshots.create(snapshot)


def _compute_composite_risk(
    evaluations: list[DimensionEvaluation],
    thresholds_config: dict[str, float],
) -> tuple[float | None, bool]:
    """Compute weighted composite risk score across available dimensions."""
    weighted_sum = 0.0
    weight_total = 0.0
    has_degraded = False

    for ev in evaluations:
        if ev.status != EngineStatus.OK:
            has_degraded = True
        if ev.risk_score is None:
            continue
        weight = max(
            0.0,
            float(
                thresholds_config.get(
                    f"weight_{ev.dimension.value}",
                    DEFAULT_DIMENSION_WEIGHTS[ev.dimension],
                )
            ),
        )
        weighted_sum += ev.risk_score * weight
        weight_total += weight

    if weight_total <= 0.0:
        return None, True
    return round(weighted_sum / weight_total, 4), has_degraded
