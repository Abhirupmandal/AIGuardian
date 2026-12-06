"""Deterministic trajectory and perturbation profiles for all ten incident categories."""

import math
import random
import uuid
from datetime import datetime, timedelta
from typing import Literal

from app.schemas.common import DimensionName, RiskLevel, TelemetrySource
from app.schemas.telemetry import (
    DriftMetrics,
    FairnessMetrics,
    OperationalHealthMetrics,
    PerformanceMetrics,
    SecurityMetrics,
    SourceInfo,
    TelemetryContext,
    TelemetryIngestItem,
    TelemetryMetricsPayload,
)
from app.synthetic_lab.scenarios import (
    GroundTruthLabel,
    IncidentCategory,
    QualityPerturbationSpec,
    ScenarioConfig,
)

SEVERITY_SCALE: dict[RiskLevel, float] = {
    RiskLevel.LOW: 0.30,
    RiskLevel.MEDIUM: 0.55,
    RiskLevel.HIGH: 0.80,
    RiskLevel.CRITICAL: 1.00,
    RiskLevel.UNKNOWN: 0.50,
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _alpha_to_severity(effective_alpha: float) -> RiskLevel:
    if effective_alpha < 0.25:
        return RiskLevel.LOW
    if effective_alpha < 0.50:
        return RiskLevel.MEDIUM
    if effective_alpha < 0.75:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


def _compute_phase_and_alpha(
    ts: datetime,
    cfg: ScenarioConfig,
    lag_seconds: float = 0.0,
) -> tuple[Literal["normal", "onset", "active", "recovery", "quality_degraded"], float]:
    """Compute incident phase and normalized intensity alpha in [0.0, 1.0]."""
    if cfg.category == IncidentCategory.NORMAL_OPERATION or cfg.incident_start is None:
        return "normal", 0.0

    effective_start = cfg.incident_start + timedelta(seconds=lag_seconds)
    effective_end = cfg.incident_end or cfg.end_time

    if ts < effective_start:
        if (
            cfg.precursor_seconds > 0
            and cfg.category != IncidentCategory.MISSING_NOISY_DELAYED
            and lag_seconds == 0.0
        ):
            pre_start = cfg.incident_start - timedelta(seconds=cfg.precursor_seconds)
            if ts >= pre_start:
                frac = _clamp(
                    (ts - pre_start).total_seconds() / max(cfg.precursor_seconds, 1.0),
                    0.0,
                    1.0,
                )
                return "normal", round(0.40 * (frac**1.2), 6)
        return "normal", 0.0

    if cfg.category == IncidentCategory.MISSING_NOISY_DELAYED:
        return ("quality_degraded", 0.0) if ts <= effective_end else ("normal", 0.0)

    if ts <= effective_end:
        duration = max((effective_end - effective_start).total_seconds(), 1.0)
        elapsed = (ts - effective_start).total_seconds()
        if cfg.category == IncidentCategory.GRADUAL_DATA_DRIFT:
            alpha = _clamp(elapsed / duration, 0.0, 1.0)
            phase: Literal["normal", "onset", "active", "recovery", "quality_degraded"] = (
                "onset" if alpha < 0.25 else "active"
            )
            return phase, alpha
        return "active", 1.0

    # Post-incident recovery window with explicit completion threshold
    rec = cfg.recovery_characteristics
    if rec.recovery_type == "none":
        return "active", 1.0
    if rec.recovery_type == "step":
        return "normal", 0.0

    dt = (ts - effective_end).total_seconds()
    alpha = _clamp(math.exp(-math.log(2.0) * dt / max(rec.half_life_seconds, 1.0)), 0.0, 1.0)
    if alpha <= rec.recovery_completion_threshold:
        return "normal", 0.0
    return "recovery", alpha


def generate_scenario_sequence(
    cfg: ScenarioConfig,
) -> tuple[list[TelemetryIngestItem], list[GroundTruthLabel]]:
    """Generate a strictly chronological telemetry sequence and aligned ground-truth labels."""
    rng = random.Random(f"{cfg.seed}:{cfg.scenario_id}:{cfg.system_id}")
    events: list[TelemetryIngestItem] = []
    labels: list[GroundTruthLabel] = []

    scale = SEVERITY_SCALE[cfg.severity]
    pert = cfg.quality_perturbation or (
        QualityPerturbationSpec(dropout_rate=0.35, noise_std=0.05, max_delay_seconds=180)
        if cfg.category == IncidentCategory.MISSING_NOISY_DELAYED
        else QualityPerturbationSpec()
    )
    has_quality_perturbation = (
        pert.dropout_rate > 0.0 or pert.noise_std > 0.0 or pert.max_delay_seconds > 0
    )

    step = timedelta(seconds=cfg.step_seconds)
    current = cfg.start_time
    idx = 0

    while current <= cfg.end_time:
        event_id = uuid.UUID(int=rng.getrandbits(128), version=4)
        phase, alpha = _compute_phase_and_alpha(current, cfg)

        # Base healthy telemetry
        psi = rng.uniform(0.02, 0.07)
        js = rng.uniform(0.01, 0.05)
        cov = rng.uniform(0.02, 0.07)

        acc = rng.uniform(0.91, 0.96)
        lat = rng.uniform(100.0, 160.0)
        err = rng.uniform(0.002, 0.009)
        conf = rng.uniform(0.85, 0.93)

        dp = rng.uniform(0.01, 0.04)
        eo = rng.uniform(0.01, 0.04)
        di = rng.uniform(0.92, 1.03)

        inj = rng.uniform(0.001, 0.005)
        eva = rng.uniform(0.001, 0.005)
        exf = 0.0
        unauth = rng.uniform(0.0, 0.002)

        avail = rng.uniform(0.996, 1.0)
        cpu = rng.uniform(0.32, 0.52)
        mem = rng.uniform(0.35, 0.55)
        tmo = rng.uniform(0.001, 0.007)

        eff = alpha * scale
        cat = cfg.category

        if cat in (
            IncidentCategory.GRADUAL_DATA_DRIFT,
            IncidentCategory.SUDDEN_DATA_DRIFT,
            IncidentCategory.RECOVERY_PERIOD,
        ) and (DimensionName.DRIFT in cfg.affected_dimensions or not cfg.affected_dimensions):
            psi += 0.45 * eff
            js += 0.38 * eff
            cov += 0.48 * eff

        if cat in (
            IncidentCategory.MODEL_PERFORMANCE_DEGRADATION,
            IncidentCategory.RECOVERY_PERIOD,
        ) and (
            DimensionName.PERFORMANCE in cfg.affected_dimensions
            or cat == IncidentCategory.MODEL_PERFORMANCE_DEGRADATION
        ):
            acc -= 0.28 * eff
            lat += 700.0 * eff
            err += 0.11 * eff
            conf -= 0.28 * eff

        if cat == IncidentCategory.FAIRNESS_VIOLATION or (
            cat == IncidentCategory.RECOVERY_PERIOD
            and DimensionName.FAIRNESS in cfg.affected_dimensions
        ):
            dp += 0.22 * eff
            eo += 0.20 * eff
            di -= 0.38 * eff

        if cat == IncidentCategory.SECURITY_ANOMALY or (
            cat == IncidentCategory.RECOVERY_PERIOD
            and DimensionName.SECURITY in cfg.affected_dimensions
        ):
            burst = 1.0 if rng.random() < 0.75 else 0.3
            inj += 0.06 * eff * burst
            eva += 0.05 * eff * burst
            exf += 0.025 * eff * burst
            unauth += 0.045 * eff * burst

        if cat == IncidentCategory.OPERATIONAL_DEGRADATION or (
            cat == IncidentCategory.RECOVERY_PERIOD
            and DimensionName.OPERATIONAL_HEALTH in cfg.affected_dimensions
        ):
            avail -= 0.055 * eff
            cpu += 0.44 * eff
            mem += 0.40 * eff
            tmo += 0.09 * eff

        if cat == IncidentCategory.COMBINED_MULTI_DIMENSIONAL:
            duration = max(
                (
                    (cfg.incident_end or cfg.end_time) - (cfg.incident_start or cfg.start_time)
                ).total_seconds(),
                1.0,
            )
            _, a_perf = _compute_phase_and_alpha(current, cfg, lag_seconds=0.15 * duration)
            _, a_ops = _compute_phase_and_alpha(current, cfg, lag_seconds=0.30 * duration)
            a_perf_eff = max(a_perf, 0.75 * alpha if phase == "normal" else 0.0)
            a_ops_eff = max(a_ops, 0.65 * alpha if phase == "normal" else 0.0)
            psi += 0.42 * eff
            js += 0.34 * eff
            cov += 0.40 * eff
            acc -= 0.24 * a_perf_eff * scale
            lat += 580.0 * a_perf_eff * scale
            err += 0.09 * a_perf_eff * scale
            avail -= 0.045 * a_ops_eff * scale
            cpu += 0.40 * a_ops_eff * scale
            mem += 0.38 * a_ops_eff * scale

        # Quality perturbation applies only during quality_degraded or across sequence if configured
        apply_perturbation = has_quality_perturbation and (
            cat != IncidentCategory.MISSING_NOISY_DELAYED or phase == "quality_degraded"
        )
        if apply_perturbation and pert.noise_std > 0.0:
            psi += abs(rng.gauss(0.0, pert.noise_std))
            acc += rng.gauss(0.0, pert.noise_std * 0.5)
            cpu += rng.gauss(0.0, pert.noise_std)

        def _maybe(
            val: float, lo: float, hi: float, perturb: bool = apply_perturbation
        ) -> float | None:
            if perturb and pert.dropout_rate > 0.0 and rng.random() < pert.dropout_rate:
                return None
            return round(_clamp(val, lo, hi), 4)

        drift = DriftMetrics(
            feature_psi=_maybe(psi, 0.0, 2.0),
            prediction_drift_js=_maybe(js, 0.0, 1.0),
            covariate_shift_score=_maybe(cov, 0.0, 1.0),
        )
        performance = PerformanceMetrics(
            accuracy=_maybe(acc, 0.0, 1.0),
            latency_p95_ms=_maybe(lat, 1.0, 5000.0),
            error_rate=_maybe(err, 0.0, 1.0),
            avg_confidence=_maybe(conf, 0.0, 1.0),
        )
        fairness = FairnessMetrics(
            demographic_parity_diff=_maybe(dp, 0.0, 1.0),
            equalized_odds_diff=_maybe(eo, 0.0, 1.0),
            disparate_impact_ratio=_maybe(di, 0.0, 2.0),
        )
        security = SecurityMetrics(
            prompt_injection_rate=_maybe(inj, 0.0, 1.0),
            adversarial_evasion_rate=_maybe(eva, 0.0, 1.0),
            data_exfiltration_attempt_rate=_maybe(exf, 0.0, 1.0),
            unauthorized_access_rate=_maybe(unauth, 0.0, 1.0),
        )
        op_health = OperationalHealthMetrics(
            availability_ratio=_maybe(avail, 0.0, 1.0),
            cpu_saturation_ratio=_maybe(cpu, 0.0, 1.0),
            memory_saturation_ratio=_maybe(mem, 0.0, 1.0),
            dependency_timeout_rate=_maybe(tmo, 0.0, 1.0),
        )

        if all(
            m is None
            for m in (
                drift.feature_psi,
                performance.accuracy,
                fairness.demographic_parity_diff,
                security.prompt_injection_rate,
                op_health.availability_ratio,
            )
        ):
            drift.feature_psi = round(_clamp(psi, 0.0, 2.0), 4)

        delay_sec = (
            rng.randint(0, pert.max_delay_seconds)
            if apply_perturbation and pert.max_delay_seconds > 0
            else 0
        )
        payload = TelemetryMetricsPayload(
            drift=drift,
            performance=performance,
            fairness=fairness,
            security=security,
            operational_health=op_health,
        )

        events.append(
            TelemetryIngestItem(
                event_id=event_id,
                system_id=cfg.system_id,
                timestamp=current,
                schema_version="1.1.0",
                source=TelemetrySource.SYNTHETIC,
                source_info=SourceInfo(
                    source_type=TelemetrySource.SYNTHETIC,
                    collector_id=f"synthetic-lab:{cfg.scenario_id}",
                    channel="generator",
                ),
                context=TelemetryContext(
                    tags={
                        "scenario_id": cfg.scenario_id,
                        "arrival_delay_seconds": str(delay_sec),
                    }
                ),
                metrics=payload,
            )
        )

        is_sys_inc = phase in ("onset", "active", "recovery")
        is_qual_evt = phase == "quality_degraded" or (
            apply_perturbation and (pert.dropout_rate > 0.0 or pert.max_delay_seconds > 0)
        )
        incident_id = f"{cfg.scenario_id}:incident" if is_sys_inc else None
        if phase in ("onset", "active"):
            label_severity = cfg.severity
        elif phase == "recovery":
            label_severity = _alpha_to_severity(eff)
        else:
            label_severity = RiskLevel.LOW

        labels.append(
            GroundTruthLabel(
                event_index=idx,
                event_id=event_id,
                timestamp=current,
                scenario_id=cfg.scenario_id,
                source_scenario_ids=[cfg.scenario_id],
                system_id=cfg.system_id,
                incident_id=incident_id,
                is_system_incident=is_sys_inc,
                is_telemetry_quality_event=is_qual_evt,
                incident_phase=phase,
                incident_category=cfg.category,
                affected_dimensions=list(cfg.affected_dimensions) if is_sys_inc else [],
                severity=label_severity,
            )
        )

        current += step
        idx += 1

    return events, labels
