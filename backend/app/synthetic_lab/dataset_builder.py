"""Chronological dataset builder with overlap validation and leakage-safe splitting."""

import hashlib
import json
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.common import RiskLevel
from app.schemas.telemetry import (
    DriftMetrics,
    FairnessMetrics,
    OperationalHealthMetrics,
    PerformanceMetrics,
    SecurityMetrics,
    TelemetryContext,
    TelemetryIngestItem,
    TelemetryMetricsPayload,
)
from app.synthetic_lab.profiles import generate_scenario_sequence
from app.synthetic_lab.scenarios import GroundTruthLabel, IncidentCategory, ScenarioConfig

GENERATOR_VERSION = "1.4.3"

SEVERITY_RANK: dict[RiskLevel, int] = {
    RiskLevel.UNKNOWN: 0,
    RiskLevel.LOW: 1,
    RiskLevel.MEDIUM: 2,
    RiskLevel.HIGH: 3,
    RiskLevel.CRITICAL: 4,
}

PHASE_RANK: dict[str, int] = {
    "normal": 0,
    "quality_degraded": 1,
    "recovery": 2,
    "onset": 3,
    "active": 4,
}


class SplitConfig(BaseModel):
    """Experiment configuration from which the chronological purge gap is derived."""

    model_config = ConfigDict(extra="forbid")

    lookback_window_seconds: int = Field(default=900, ge=0)
    prediction_horizon_seconds: int = Field(default=300, ge=0)
    evaluation_window_seconds: int = Field(default=600, ge=0)
    min_train_samples: int = Field(default=10, ge=1)
    min_val_samples: int = Field(default=5, ge=1)
    min_test_samples: int = Field(default=5, ge=1)

    @property
    def derived_purge_gap_seconds(self) -> int:
        return (
            self.lookback_window_seconds
            + self.prediction_horizon_seconds
            + self.evaluation_window_seconds
        )


class SplitSummary(BaseModel):
    count: int
    start_time: datetime | None
    end_time: datetime | None
    system_incident_events: int
    quality_events: int
    distinct_incident_ids: list[str]
    sha256_events: str | None = None
    sha256_labels: str | None = None


class DatasetManifest(BaseModel):
    generator_version: str = GENERATOR_VERSION
    generated_at: datetime
    split_config: SplitConfig
    derived_purge_gap_seconds: int
    allow_scenario_composition: bool
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    scenario_configs: list[ScenarioConfig]
    splits: dict[str, SplitSummary]


@dataclass(frozen=True)
class SplitDatasets:
    """Chronologically partitioned telemetry & ground-truth datasets with embargo gaps."""

    train_events: list[TelemetryIngestItem]
    train_labels: list[GroundTruthLabel]
    val_events: list[TelemetryIngestItem]
    val_labels: list[GroundTruthLabel]
    test_events: list[TelemetryIngestItem]
    test_labels: list[GroundTruthLabel]
    manifest: DatasetManifest


def _sha256_lines(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _validate_overlaps(scenarios: list[ScenarioConfig], allow_scenario_composition: bool) -> None:
    by_system: dict[uuid.UUID, list[ScenarioConfig]] = defaultdict(list)
    for cfg in scenarios:
        by_system[cfg.system_id].append(cfg)

    for sys_id, sys_scenarios in by_system.items():
        for i in range(len(sys_scenarios)):
            for j in range(i + 1, len(sys_scenarios)):
                a, b = sys_scenarios[i], sys_scenarios[j]
                overlaps = a.start_time <= b.end_time and b.start_time <= a.end_time
                if overlaps and not allow_scenario_composition:
                    raise ValueError(
                        f"Overlapping scenarios '{a.scenario_id}' and '{b.scenario_id}' "
                        f"for system '{sys_id}'. Set allow_scenario_composition=True to merge."
                    )


def _merge_metric_dicts(dicts: list[dict[str, float | None]]) -> dict[str, float | None]:
    merged: dict[str, float | None] = {}
    for d in dicts:
        for k, v in d.items():
            if v is not None:
                # Deterministic worst-case merge for overlapping same-dimension indicators
                if k not in merged or merged[k] is None:
                    merged[k] = v
                elif k in (
                    "accuracy",
                    "avg_confidence",
                    "disparate_impact_ratio",
                    "availability_ratio",
                ):
                    merged[k] = min(merged[k], v)  # type: ignore[type-var]
                else:
                    merged[k] = max(merged[k], v)  # type: ignore[type-var]
    return merged


def _compose_pairs(
    pairs: list[tuple[TelemetryIngestItem, GroundTruthLabel]],
) -> list[tuple[TelemetryIngestItem, GroundTruthLabel]]:
    """Deterministically compose overlapping events sharing (system_id, timestamp)."""
    grouped: dict[
        tuple[uuid.UUID, datetime], list[tuple[TelemetryIngestItem, GroundTruthLabel]]
    ] = defaultdict(list)
    for ev, lb in pairs:
        grouped[(ev.system_id, ev.timestamp)].append((ev, lb))

    composed: list[tuple[TelemetryIngestItem, GroundTruthLabel]] = []
    for (_, _), group in sorted(grouped.items(), key=lambda kv: kv[0][1]):
        if len(group) == 1:
            composed.append(group[0])
            continue

        group.sort(key=lambda pair: pair[1].scenario_id)
        evs = [p[0] for p in group]
        lbs = [p[1] for p in group]

        # Check contradictory system-incident assertions when neither is normal/quality-only
        sys_inc_flags = {
            lb.is_system_incident
            for lb in lbs
            if lb.incident_category != IncidentCategory.MISSING_NOISY_DELAYED
        }
        if len(sys_inc_flags) > 1 and any(
            lb.incident_category == IncidentCategory.NORMAL_OPERATION for lb in lbs
        ):
            raise ValueError(
                f"Contradictory overlapping labels at {evs[0].timestamp.isoformat()} "
                f"for system '{evs[0].system_id}': normal_operation overlaps active incident."
            )

        def _dim_payload(
            dim_attr: str, items: list[TelemetryIngestItem] = evs
        ) -> dict[str, float | None]:
            return _merge_metric_dicts(
                [
                    getattr(e.metrics, dim_attr).model_dump()
                    for e in items
                    if getattr(e.metrics, dim_attr) is not None
                ]
            )

        d_dict = _dim_payload("drift")
        p_dict = _dim_payload("performance")
        f_dict = _dim_payload("fairness")
        s_dict = _dim_payload("security")
        o_dict = _dim_payload("operational_health")

        merged_metrics = TelemetryMetricsPayload(
            drift=DriftMetrics(**d_dict) if d_dict else None,
            performance=PerformanceMetrics(**p_dict) if p_dict else None,
            fairness=FairnessMetrics(**f_dict) if f_dict else None,
            security=SecurityMetrics(**s_dict) if s_dict else None,
            operational_health=OperationalHealthMetrics(**o_dict) if o_dict else None,
        )

        source_ids = sorted({sid for lb in lbs for sid in lb.source_scenario_ids})
        merged_ev = TelemetryIngestItem(
            event_id=evs[0].event_id,
            system_id=evs[0].system_id,
            timestamp=evs[0].timestamp,
            schema_version=evs[0].schema_version,
            source=evs[0].source,
            source_info=evs[0].source_info,
            context=TelemetryContext(
                tags={"source_scenario_ids": ",".join(source_ids)},
            ),
            metrics=merged_metrics,
        )

        inc_ids = sorted({lb.incident_id for lb in lbs if lb.incident_id is not None})
        dims = sorted({d for lb in lbs for d in lb.affected_dimensions}, key=lambda d: d.value)
        best_phase = max((lb.incident_phase for lb in lbs), key=lambda p: PHASE_RANK[p])
        best_sev = max((lb.severity for lb in lbs), key=lambda s: SEVERITY_RANK[s])

        merged_lb = GroundTruthLabel(
            event_index=lbs[0].event_index,
            event_id=merged_ev.event_id or lbs[0].event_id,
            timestamp=lbs[0].timestamp,
            scenario_id="+".join(source_ids),
            source_scenario_ids=source_ids,
            system_id=lbs[0].system_id,
            incident_id="+".join(inc_ids) if inc_ids else None,
            is_system_incident=any(lb.is_system_incident for lb in lbs),
            is_telemetry_quality_event=any(lb.is_telemetry_quality_event for lb in lbs),
            incident_phase=best_phase,
            incident_category=(
                IncidentCategory.COMBINED_MULTI_DIMENSIONAL
                if len(dims) > 1
                else lbs[0].incident_category
            ),
            affected_dimensions=list(dims),
            severity=best_sev,
        )
        composed.append((merged_ev, merged_lb))

    return composed


class DatasetBuilder:
    """Builds chronological, leakage-free synthetic datasets from ScenarioConfig objects."""

    def build(
        self,
        scenarios: list[ScenarioConfig],
        split_config: SplitConfig | None = None,
        allow_scenario_composition: bool = False,
    ) -> SplitDatasets:
        if not scenarios:
            raise ValueError("At least one ScenarioConfig is required.")

        cfg = split_config or SplitConfig()
        purge_gap_seconds = cfg.derived_purge_gap_seconds

        _validate_overlaps(scenarios, allow_scenario_composition)

        raw_pairs: list[tuple[TelemetryIngestItem, GroundTruthLabel]] = []
        for sc in scenarios:
            evs, lbs = generate_scenario_sequence(sc)
            raw_pairs.extend(zip(evs, lbs, strict=True))

        all_pairs = _compose_pairs(raw_pairs) if allow_scenario_composition else raw_pairs
        all_pairs.sort(key=lambda pair: pair[0].timestamp)

        for idx, (_, lb) in enumerate(all_pairs):
            lb.event_index = idx

        min_ts = all_pairs[0][0].timestamp
        max_ts = all_pairs[-1][0].timestamp
        total_span = (max_ts - min_ts).total_seconds()
        if total_span <= 0:
            raise ValueError("Dataset temporal span must be > 0 seconds to partition.")

        train_cutoff = min_ts + timedelta(seconds=total_span * 0.70)
        val_start = train_cutoff + timedelta(seconds=purge_gap_seconds)
        val_cutoff = min_ts + timedelta(seconds=total_span * 0.85)
        test_start = val_cutoff + timedelta(seconds=purge_gap_seconds)

        if val_start >= val_cutoff:
            raise ValueError(
                f"Derived purge gap ({purge_gap_seconds}s) exceeds validation window "
                f"({(val_cutoff - train_cutoff).total_seconds():.0f}s). "
                "Increase scenario duration or reduce SplitConfig window/horizon."
            )

        # Identify incident_ids that straddle a split boundary so they cannot leak across splits
        inc_bounds: dict[str, tuple[datetime, datetime]] = {}
        for ev, lb in all_pairs:
            if lb.incident_id is not None:
                lo, hi = inc_bounds.get(lb.incident_id, (ev.timestamp, ev.timestamp))
                inc_bounds[lb.incident_id] = (min(lo, ev.timestamp), max(hi, ev.timestamp))

        straddling_ids: set[str] = set()
        for inc_id, (lo, hi) in inc_bounds.items():
            crosses_tv = lo <= train_cutoff and hi >= val_start
            crosses_vt = lo <= val_cutoff and hi >= test_start
            if crosses_tv or crosses_vt:
                straddling_ids.add(inc_id)

        train_ev: list[TelemetryIngestItem] = []
        train_lb: list[GroundTruthLabel] = []
        val_ev: list[TelemetryIngestItem] = []
        val_lb: list[GroundTruthLabel] = []
        test_ev: list[TelemetryIngestItem] = []
        test_lb: list[GroundTruthLabel] = []

        for ev, lb in all_pairs:
            if lb.incident_id in straddling_ids:
                continue
            ts = ev.timestamp
            if ts <= train_cutoff:
                train_ev.append(ev)
                train_lb.append(lb)
            elif val_start <= ts <= val_cutoff:
                val_ev.append(ev)
                val_lb.append(lb)
            elif ts >= test_start:
                test_ev.append(ev)
                test_lb.append(lb)

        if len(train_ev) < cfg.min_train_samples:
            raise ValueError(
                f"Train partition has {len(train_ev)} samples (< {cfg.min_train_samples})."
            )
        if len(val_ev) < cfg.min_val_samples:
            raise ValueError(
                f"Validation partition has {len(val_ev)} samples (< {cfg.min_val_samples})."
            )
        if len(test_ev) < cfg.min_test_samples:
            raise ValueError(
                f"Test partition has {len(test_ev)} samples (< {cfg.min_test_samples})."
            )

        def _summarize(evs: list[TelemetryIngestItem], lbs: list[GroundTruthLabel]) -> SplitSummary:
            ev_lines = [e.model_dump_json() for e in evs]
            lb_lines = [lb.model_dump_json() for lb in lbs]
            return SplitSummary(
                count=len(evs),
                start_time=evs[0].timestamp,
                end_time=evs[-1].timestamp,
                system_incident_events=sum(1 for lb in lbs if lb.is_system_incident),
                quality_events=sum(1 for lb in lbs if lb.is_telemetry_quality_event),
                distinct_incident_ids=sorted(
                    {lb.incident_id for lb in lbs if lb.incident_id is not None}
                ),
                sha256_events=_sha256_lines(ev_lines),
                sha256_labels=_sha256_lines(lb_lines),
            )

        manifest = DatasetManifest(
            generated_at=datetime.now(UTC),
            split_config=cfg,
            derived_purge_gap_seconds=purge_gap_seconds,
            allow_scenario_composition=allow_scenario_composition,
            scenario_configs=scenarios,
            splits={
                "train": _summarize(train_ev, train_lb),
                "val": _summarize(val_ev, val_lb),
                "test": _summarize(test_ev, test_lb),
            },
        )
        return SplitDatasets(
            train_events=train_ev,
            train_labels=train_lb,
            val_events=val_ev,
            val_labels=val_lb,
            test_events=test_ev,
            test_labels=test_lb,
            manifest=manifest,
        )

    def export_jsonl(self, datasets: SplitDatasets, output_dir: Path) -> Path:
        """Write split JSONL files and manifest.json to output_dir."""
        output_dir.mkdir(parents=True, exist_ok=True)
        mapping = {
            "train": (datasets.train_events, datasets.train_labels),
            "val": (datasets.val_events, datasets.val_labels),
            "test": (datasets.test_events, datasets.test_labels),
        }
        for name, (evs, lbs) in mapping.items():
            (output_dir / f"{name}_events.jsonl").write_text(
                "\n".join(e.model_dump_json() for e in evs) + ("\n" if evs else ""),
                encoding="utf-8",
            )
            (output_dir / f"{name}_labels.jsonl").write_text(
                "\n".join(lb.model_dump_json() for lb in lbs) + ("\n" if lbs else ""),
                encoding="utf-8",
            )
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(datasets.manifest.model_dump(mode="json"), indent=2),
            encoding="utf-8",
        )
        return manifest_path
