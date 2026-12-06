"""Unit tests for data-quality scoring, normalization, batch adapter, and synthetic generator."""

import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.engines.normalization import clip_outliers
from app.schemas.common import SyntheticScenario
from app.schemas.telemetry import (
    DriftMetrics,
    PerformanceMetrics,
    TelemetryIngestItem,
    TelemetryMetricsPayload,
)
from app.services.batch_adapter import parse_flat_record
from app.services.quality_scorer import (
    assess_telemetry_quality,
    compute_payload_hash,
    detect_inconsistent_batch_timestamps,
)
from app.services.synthetic_service import generate_synthetic_events


def test_quality_scorer_tracks_missing_fields_and_low_quality() -> None:
    item = TelemetryIngestItem(
        system_id=uuid.uuid4(),
        metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.12)),
    )
    qa = assess_telemetry_quality(item)
    assert qa.quality_flags["missing_count"] == 17
    assert qa.quality_flags["covered_dimensions"] == 1
    assert "performance.accuracy" in qa.missing_fields
    assert 0.0 < qa.data_quality_score < 0.6
    assert qa.quality_flags["low_quality_warning"] is True


def test_non_finite_and_out_of_range_metrics_rejected() -> None:
    with pytest.raises(ValidationError):
        DriftMetrics(feature_psi=math.nan)
    with pytest.raises(ValidationError):
        DriftMetrics(feature_psi=math.inf)
    with pytest.raises(ValidationError):
        PerformanceMetrics(accuracy=1.25)
    with pytest.raises(ValidationError):
        PerformanceMetrics(error_rate=-0.01)


def test_future_timestamp_rejected_and_inconsistent_batch_detected() -> None:
    sys_id = uuid.uuid4()
    with pytest.raises(ValidationError):
        TelemetryIngestItem(
            system_id=sys_id,
            timestamp=datetime.now(UTC) + timedelta(minutes=10),
            metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.1)),
        )

    now = datetime.now(UTC)
    later = TelemetryIngestItem(
        system_id=sys_id,
        timestamp=now,
        metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.1)),
    )
    earlier = TelemetryIngestItem(
        system_id=sys_id,
        timestamp=now - timedelta(minutes=5),
        metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.1)),
    )
    assert detect_inconsistent_batch_timestamps([later, earlier]) is True
    assert detect_inconsistent_batch_timestamps([earlier, later]) is False


def test_duplicate_payload_hash_and_clip_outliers() -> None:
    sys_id = uuid.uuid4()
    ts = datetime.now(UTC)
    a = TelemetryIngestItem(
        system_id=sys_id,
        timestamp=ts,
        metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.1)),
    )
    b = TelemetryIngestItem(
        system_id=sys_id,
        timestamp=ts,
        metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.1)),
    )
    assert compute_payload_hash(a) == compute_payload_hash(b)

    clipped, count = clip_outliers([0.1, 3.5, -0.2], lower=0.0, upper=2.0)
    assert clipped == [0.1, 2.0, 0.0]
    assert count == 2


def test_batch_adapter_parses_flat_csv_record() -> None:
    sys_id = uuid.uuid4()
    item = parse_flat_record(
        sys_id,
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "drift.feature_psi": "0.18",
            "performance.accuracy": "0.91",
            "performance.latency_p95_ms": "150.0",
        },
    )
    assert item.system_id == sys_id
    assert item.metrics.drift is not None and item.metrics.drift.feature_psi == 0.18
    assert item.metrics.performance is not None and item.metrics.performance.accuracy == 0.91


def test_synthetic_generator_is_deterministic_by_seed() -> None:
    sys_id = uuid.uuid4()
    a = generate_synthetic_events(sys_id, SyntheticScenario.DATA_DRIFT, count=5, seed=123)
    b = generate_synthetic_events(sys_id, SyntheticScenario.DATA_DRIFT, count=5, seed=123)
    assert [e.metrics.model_dump() for e in a] == [e.metrics.model_dump() for e in b]
    assert len(a) == 5
