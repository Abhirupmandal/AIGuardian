"""Unit tests for data-quality scoring, schema validation, and synthetic generator."""

import math
import uuid

import pytest
from pydantic import ValidationError

from app.schemas.common import SyntheticScenario
from app.schemas.telemetry import (
    DriftMetrics,
    TelemetryIngestItem,
    TelemetryMetricsPayload,
)
from app.services.quality_scorer import assess_telemetry_quality
from app.services.synthetic_service import generate_synthetic_events


def test_quality_scorer_tracks_missing_fields() -> None:
    item = TelemetryIngestItem(
        system_id=uuid.uuid4(),
        metrics=TelemetryMetricsPayload(drift=DriftMetrics(feature_psi=0.12)),
    )
    qa = assess_telemetry_quality(item)
    assert qa.quality_flags["missing_count"] == 17
    assert "performance.accuracy" in qa.missing_fields
    assert 0.0 < qa.data_quality_score < 0.6


def test_non_finite_metric_rejected() -> None:
    with pytest.raises(ValidationError):
        DriftMetrics(feature_psi=math.nan)
    with pytest.raises(ValidationError):
        DriftMetrics(feature_psi=math.inf)


def test_synthetic_generator_is_deterministic_by_seed() -> None:
    sys_id = uuid.uuid4()
    a = generate_synthetic_events(sys_id, SyntheticScenario.DATA_DRIFT, count=5, seed=123)
    b = generate_synthetic_events(sys_id, SyntheticScenario.DATA_DRIFT, count=5, seed=123)
    assert [e.metrics.model_dump() for e in a] == [e.metrics.model_dump() for e in b]
    assert len(a) == 5
