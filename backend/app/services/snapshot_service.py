"""Snapshot orchestrator combining five monitoring engines into reproducible MetricSnapshots."""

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

SNAPSHOT_SCHEMA_VERSION = "1.3.0"
CALCULATION_VERSION = "1.3.0"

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
        """Evaluate telemetry in the trailing window and persist a reproducible MetricSnapshot."""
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

        valid_events = [e for e in events if not (e.quality_flags or {}).get("is_duplicate", False)]
        if not valid_events:
            raise InsufficientDataError(
                f"No non-duplicate telemetry events found for system '{system_id}'."
            )

        ctx = EngineContext(
            system_id=str(system.id),
            baseline_config=system.baseline_config or {},
            thresholds_config=system.thresholds_config or {},
            raw_events=[e.raw_metrics for e in valid_events],
        )

        evaluations: list[DimensionEvaluation] = [
            engine.evaluate(ctx) for engine in self.registry.all_engines()
        ]

        effective_weights = _resolve_effective_weights(system.thresholds_config or {})
        overall_score, has_degraded = _compute_composite_risk(evaluations, effective_weights)
        risk_level = score_to_severity(overall_score)

        dimension_scores: dict[str, Any] = {}
        dimension_details: dict[str, Any] = {}
        measurement_availability: dict[str, Any] = {}
        normalization_metadata: dict[str, Any] = {
            "_config_snapshot": {
                "baseline_config": system.baseline_config or {},
                "thresholds_config": system.thresholds_config or {},
            }
        }
        engine_versions: dict[str, str] = {}
        missing_dimensions: list[str] = []

        for ev in evaluations:
            key = ev.dimension.value
            if ev.status == EngineStatus.INSUFFICIENT_DATA:
                missing_dimensions.append(key)
            dimension_scores[key] = {
                "risk_score": ev.risk_score,
                "severity": ev.severity.value,
                "status": ev.status.value,
                "indicator_coverage": ev.indicator_coverage,
                "confidence": ev.confidence,
                "engine_version": ev.engine_version,
            }
            dimension_details[key] = {
                "indicators": ev.indicators,
                "findings": ev.findings,
                "outliers_clipped": ev.outliers_clipped,
            }
            measurement_availability[key] = ev.measurement_availability
            normalization_metadata[key] = ev.normalization_metadata
            engine_versions[key] = ev.engine_version

        policy_report = evaluate_snapshot_policy(
            risk_tier=system.risk_tier,
            overall_risk_score=overall_score,
            risk_level=risk_level,
            has_degraded_dimensions=has_degraded,
        )

        quality_scores = [float(e.data_quality_score) for e in valid_events]
        avg_quality = round(fmean(quality_scores), 4)
        missing_occurrences = sum(len(e.missing_fields or []) for e in valid_events)
        low_quality_warning = avg_quality < 0.60 or has_degraded

        data_quality_summary = {
            "avg_quality_score": avg_quality,
            "min_quality_score": round(min(quality_scores), 4),
            "missing_field_occurrences": missing_occurrences,
            "duplicate_events_excluded": len(events) - len(valid_events),
            "low_quality_warning": low_quality_warning,
            "policy_compliant": policy_report.compliant,
            "triggered_policies": policy_report.triggered_policies,
        }

        snapshot = MetricSnapshot(
            system_id=system.id,
            schema_version=SNAPSHOT_SCHEMA_VERSION,
            calculation_version=CALCULATION_VERSION,
            snapshot_timestamp=window_end,
            window_start=window_start,
            window_end=window_end,
            sample_count=len(valid_events),
            overall_risk_score=overall_score,
            risk_level=risk_level.value,
            data_quality_score=avg_quality,
            has_degraded_dimensions=has_degraded,
            missing_dimensions=missing_dimensions,
            dimension_weights=effective_weights,
            dimension_scores=dimension_scores,
            dimension_details=dimension_details,
            measurement_availability=measurement_availability,
            normalization_metadata=normalization_metadata,
            data_quality_summary=data_quality_summary,
            source_event_ids=[str(e.id) for e in valid_events],
            engine_versions=engine_versions,
        )
        return await self.snapshots.create(snapshot)


def _resolve_effective_weights(thresholds_config: dict[str, float]) -> dict[str, float]:
    """Return effective per-dimension weights using 0.20 equal defaults unless overridden."""
    return {
        dim.value: max(
            0.0,
            float(thresholds_config.get(f"weight_{dim.value}", DEFAULT_DIMENSION_WEIGHTS[dim])),
        )
        for dim in DimensionName
    }


def _compute_composite_risk(
    evaluations: list[DimensionEvaluation],
    effective_weights: dict[str, float],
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
        weight = effective_weights.get(ev.dimension.value, 0.20)
        weighted_sum += ev.risk_score * weight
        weight_total += weight

    if weight_total <= 0.0:
        return None, True
    return round(weighted_sum / weight_total, 4), has_degraded
