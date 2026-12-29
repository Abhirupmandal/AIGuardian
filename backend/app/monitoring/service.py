"""Orchestration service for Tier 1 Open Source Telemetry & Risk Normalization."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.engines.base import DimensionEvaluation, score_to_severity
from app.engines.normalization import StructuredRiskAssessment
from app.governance.policy import evaluate_snapshot_policy
from app.models.snapshot import MetricSnapshot
from app.monitoring.drift_monitor import DriftMonitor
from app.monitoring.fairness_monitor import FairnessMonitor
from app.monitoring.operational_monitor import OperationalMonitor
from app.monitoring.performance_monitor import PerformanceMonitor
from app.monitoring.security_monitor import SecurityAnomalyMonitor
from app.repositories.snapshot_repo import SnapshotRepository
from app.repositories.system_repo import SystemRepository
from app.schemas.common import DimensionName, EngineStatus
from app.schemas.monitoring import (
    DimensionAssessmentResponse,
    Tier1MonitorRequest,
    Tier1MonitorResponse,
)
from app.services.snapshot_service import (
    CALCULATION_VERSION,
    SNAPSHOT_SCHEMA_VERSION,
    _compute_composite_risk,
    _resolve_effective_weights,
)


def _to_response(assessment: StructuredRiskAssessment) -> DimensionAssessmentResponse:
    return DimensionAssessmentResponse(
        dimension=assessment.dimension,
        risk_score=assessment.risk_score,
        metric_name=assessment.metric_name,
        metric_value=assessment.metric_value,
        baseline_value=assessment.baseline_value,
        status=assessment.status,
        timestamp=assessment.timestamp,
        evidence=assessment.evidence,
        findings=assessment.findings,
    )


class Tier1MonitoringService:
    """Runs Tier 1 open-source monitors for a registered AISystem and integrates with snapshots."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session
        self.systems = SystemRepository(session)
        self.snapshots = SnapshotRepository(session)

    async def assess_system(
        self,
        system_id: uuid.UUID,
        payload: Tier1MonitorRequest,
    ) -> Tier1MonitorResponse:
        system = await self.systems.get_by_id(system_id)
        if system is None:
            raise NotFoundError(f"AI system '{system_id}' not found.")

        baseline_cfg = system.baseline_config or {}
        thresholds_cfg = system.thresholds_config or {}
        assessments: dict[DimensionName, StructuredRiskAssessment] = {}

        if payload.drift is not None:
            drift_monitor = DriftMonitor(
                ks_alpha=thresholds_cfg.get("drift_ks_alpha"),
                max_wasserstein=thresholds_cfg.get("drift_max_wasserstein"),
            )
            assessments[DimensionName.DRIFT] = drift_monitor.evaluate(
                reference_data=payload.drift.reference_data,
                current_data=payload.drift.current_data,
                features=payload.drift.features,
                normalization_strategy=payload.drift.normalization_strategy,
            )

        if payload.performance is not None:
            perf_monitor = PerformanceMonitor(
                max_drop_tolerance=thresholds_cfg.get("performance_max_drop_tolerance")
            )
            base_val = payload.performance.baseline_value
            if base_val is None:
                base_val = baseline_cfg.get(
                    f"baseline_{payload.performance.metric_name}",
                    baseline_cfg.get("baseline_accuracy"),
                )
            assessments[DimensionName.PERFORMANCE] = perf_monitor.evaluate(
                current_data=payload.performance.current_data,
                reference_data=payload.performance.reference_data,
                metric_name=payload.performance.metric_name,
                baseline_value=base_val,
                max_drop_tolerance=payload.performance.max_drop_tolerance,
            )

        if payload.fairness is not None:
            fairness_monitor = FairnessMonitor(
                max_dp_diff_tolerance=thresholds_cfg.get("fairness_max_dp_diff_tolerance"),
                max_eo_diff_tolerance=thresholds_cfg.get("fairness_max_eo_diff_tolerance"),
            )
            assessments[DimensionName.FAIRNESS] = fairness_monitor.evaluate(
                data=payload.fairness.data,
                sensitive_feature_col=payload.fairness.sensitive_feature_col,
                y_pred_col=payload.fairness.y_pred_col,
                y_true_col=payload.fairness.y_true_col,
                metric_name=payload.fairness.metric_name,
                max_tolerance=payload.fairness.max_tolerance,
            )

        if payload.security is not None:
            sec_monitor = SecurityAnomalyMonitor(
                algorithm=payload.security.algorithm,
                contamination=payload.security.contamination,
            )
            assessments[DimensionName.SECURITY] = sec_monitor.evaluate(
                current_data=payload.security.current_data,
                reference_data=payload.security.reference_data,
                features=payload.security.features,
                cache_key=str(system.id),
                score_threshold=payload.security.score_threshold,
            )

        if payload.include_operational:
            op_monitor = OperationalMonitor(
                sla_ms=baseline_cfg.get("latency_sla_ms"),
            )
            assessments[DimensionName.OPERATIONAL_HEALTH] = op_monitor.evaluate()

        evaluations: list[DimensionEvaluation] = [
            a.to_dimension_evaluation(engine_version="tier1-1.0.0") for a in assessments.values()
        ]
        effective_weights = _resolve_effective_weights(thresholds_cfg)
        overall_score, has_degraded = _compute_composite_risk(evaluations, effective_weights)
        risk_level = score_to_severity(overall_score)

        snapshot_id: uuid.UUID | None = None
        if payload.persist_snapshot and evaluations:
            now = datetime.now(UTC)
            dimension_scores: dict[str, Any] = {}
            dimension_details: dict[str, Any] = {}
            measurement_availability: dict[str, Any] = {}
            normalization_metadata: dict[str, Any] = {}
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

            sample_count = max(
                [
                    len(payload.drift.current_data) if payload.drift else 0,
                    len(payload.performance.current_data) if payload.performance else 0,
                    len(payload.fairness.data) if payload.fairness else 0,
                    len(payload.security.current_data) if payload.security else 0,
                    1,
                ]
            )

            snapshot = MetricSnapshot(
                system_id=system.id,
                schema_version=SNAPSHOT_SCHEMA_VERSION,
                calculation_version=CALCULATION_VERSION,
                snapshot_timestamp=now,
                window_start=now,
                window_end=now,
                sample_count=sample_count,
                overall_risk_score=overall_score,
                risk_level=risk_level.value,
                data_quality_score=1.0,
                has_degraded_dimensions=has_degraded,
                missing_dimensions=missing_dimensions,
                dimension_weights=effective_weights,
                dimension_scores=dimension_scores,
                dimension_details=dimension_details,
                measurement_availability=measurement_availability,
                normalization_metadata=normalization_metadata,
                data_quality_summary={
                    "tier": "tier1_opensource",
                    "policy_compliant": policy_report.compliant,
                    "triggered_policies": policy_report.triggered_policies,
                },
                source_event_ids=[],
                engine_versions=engine_versions,
            )
            created = await self.snapshots.create(snapshot)
            snapshot_id = created.id

        return Tier1MonitorResponse(
            system_id=system.id,
            status="completed",
            overall_risk_score=overall_score,
            risk_level=risk_level,
            snapshot_id=snapshot_id,
            assessments={dim: _to_response(a) for dim, a in assessments.items()},
        )
