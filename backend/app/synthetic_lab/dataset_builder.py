"""Chronological dataset builder with 70/15/15 purge-gap splitting and manifest checksums."""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from pydantic import BaseModel

from app.schemas.telemetry import TelemetryIngestItem
from app.synthetic_lab.profiles import generate_scenario_sequence
from app.synthetic_lab.scenarios import GroundTruthLabel, ScenarioConfig

GENERATOR_VERSION = "1.4.0"


class SplitSummary(BaseModel):
    count: int
    start_time: datetime | None
    end_time: datetime | None
    incident_events: int
    sha256_events: str | None = None
    sha256_labels: str | None = None


class DatasetManifest(BaseModel):
    generator_version: str = GENERATOR_VERSION
    generated_at: datetime
    purge_gap_seconds: int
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


class DatasetBuilder:
    """Builds chronological, leakage-free synthetic datasets from ScenarioConfig objects."""

    def build(
        self,
        scenarios: list[ScenarioConfig],
        purge_gap_seconds: int = 3600,
    ) -> SplitDatasets:
        if not scenarios:
            raise ValueError("At least one ScenarioConfig is required.")
        if purge_gap_seconds < 0:
            raise ValueError("purge_gap_seconds must be >= 0.")

        all_pairs: list[tuple[TelemetryIngestItem, GroundTruthLabel]] = []
        for cfg in scenarios:
            evs, lbls = generate_scenario_sequence(cfg)
            all_pairs.extend(zip(evs, lbls, strict=True))

        # Strictly sort chronologically across all scenarios
        all_pairs.sort(key=lambda pair: pair[0].timestamp)

        min_ts = all_pairs[0][0].timestamp
        max_ts = all_pairs[-1][0].timestamp
        total_span = (max_ts - min_ts).total_seconds()

        train_cutoff = min_ts + timedelta(seconds=total_span * 0.70)
        val_start = train_cutoff + timedelta(seconds=purge_gap_seconds)
        val_cutoff = min_ts + timedelta(seconds=total_span * 0.85)
        test_start = max(val_cutoff + timedelta(seconds=purge_gap_seconds), val_start)

        train_ev: list[TelemetryIngestItem] = []
        train_lb: list[GroundTruthLabel] = []
        val_ev: list[TelemetryIngestItem] = []
        val_lb: list[GroundTruthLabel] = []
        test_ev: list[TelemetryIngestItem] = []
        test_lb: list[GroundTruthLabel] = []

        for ev, lb in all_pairs:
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
            # Events inside [train_cutoff, val_start) or [val_cutoff, test_start) are purged

        def _summarize(evs: list[TelemetryIngestItem], lbs: list[GroundTruthLabel]) -> SplitSummary:
            ev_lines = [e.model_dump_json() for e in evs]
            lb_lines = [lb.model_dump_json() for lb in lbs]
            return SplitSummary(
                count=len(evs),
                start_time=evs[0].timestamp if evs else None,
                end_time=evs[-1].timestamp if evs else None,
                incident_events=sum(1 for lb in lbs if lb.is_incident),
                sha256_events=_sha256_lines(ev_lines) if evs else None,
                sha256_labels=_sha256_lines(lb_lines) if lbs else None,
            )

        manifest = DatasetManifest(
            generated_at=datetime.now(UTC),
            purge_gap_seconds=purge_gap_seconds,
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
