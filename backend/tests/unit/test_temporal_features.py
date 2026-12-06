"""Comprehensive mathematical, boundary, leakage, and benchmark tests for Phase 2.2."""

import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest

from app.features import (
    FeatureExtractor,
    ImputedScaledAdapter,
    NativeNaNAdapter,
)
from app.schemas.common import DimensionName, EngineStatus, RiskLevel
from app.schemas.snapshot import DimensionScoreSummary, MetricSnapshotResponse
from app.synthetic_lab.benchmarks import build_96h_multiseed_benchmark


def _snap(
    ts: datetime,
    scores: dict[DimensionName, float | None],
    quality: float = 0.95,
    missing_dims: list[str] | None = None,
) -> MetricSnapshotResponse:
    dim_scores: dict[DimensionName, DimensionScoreSummary] = {}
    for d in DimensionName:
        val = scores.get(d)
        dim_scores[d] = DimensionScoreSummary(
            risk_score=val,
            severity=RiskLevel.LOW if val is not None and val < 0.25 else RiskLevel.HIGH,
            status=EngineStatus.OK if val is not None else EngineStatus.INSUFFICIENT_DATA,
            indicator_coverage=1.0 if val is not None else 0.0,
            confidence=None,
            engine_version="1.1.0",
        )
    valid_vals = [v for v in scores.values() if v is not None]
    overall = sum(valid_vals) / len(valid_vals) if valid_vals else None
    return MetricSnapshotResponse(
        id=uuid.uuid4(),
        system_id=uuid.UUID("11111111-1111-1111-1111-111111111111"),
        schema_version="1.3.0",
        calculation_version="1.3.0",
        snapshot_timestamp=ts,
        window_start=ts - timedelta(minutes=10),
        window_end=ts,
        sample_count=10,
        overall_risk_score=overall,
        risk_level=RiskLevel.LOW,
        data_quality_score=quality,
        has_degraded_dimensions=bool(missing_dims),
        missing_dimensions=missing_dims or [],
        dimension_weights={d.value: 0.20 for d in DimensionName},
        dimension_scores=dim_scores,
        dimension_details={},
        measurement_availability={},
        normalization_metadata={},
        data_quality_summary={},
        source_event_ids=[],
        engine_versions={},
    )


def _val(matrix, row_idx: int, col_name: str) -> float:
    return matrix.rows[row_idx][matrix.feature_names.index(col_name)]


def test_analytical_math_across_irregular_timestamps_and_all_families() -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    # Irregular spacing: 0m, +2m, +6m -> linear drift y = 0.10 + 0.05 * t_min (0.10, 0.20, 0.40)
    snaps = [
        _snap(
            t0,
            {
                DimensionName.DRIFT: 0.10,
                DimensionName.PERFORMANCE: 0.20,
                DimensionName.FAIRNESS: 0.10,
                DimensionName.SECURITY: 0.10,
                DimensionName.OPERATIONAL_HEALTH: 0.10,
            },
            quality=0.90,
        ),
        _snap(
            t0 + timedelta(minutes=2),
            {
                DimensionName.DRIFT: 0.20,
                DimensionName.PERFORMANCE: 0.30,
                DimensionName.FAIRNESS: 0.10,
                DimensionName.SECURITY: 0.10,
                DimensionName.OPERATIONAL_HEALTH: 0.10,
            },
            quality=0.85,
        ),
        _snap(
            t0 + timedelta(minutes=6),
            {
                DimensionName.DRIFT: 0.40,
                DimensionName.PERFORMANCE: 0.60,
                DimensionName.FAIRNESS: 0.10,
                DimensionName.SECURITY: 0.10,
                DimensionName.OPERATIONAL_HEALTH: 0.10,
            },
            quality=0.80,
        ),
    ]

    extractor = FeatureExtractor()
    mat = extractor.extract(snaps)
    assert len(mat.feature_names) == 146
    assert len(mat.rows) == 3

    # Row 0 has n=1 -> std, diff_1, slope must be NaN
    assert math.isnan(_val(mat, 0, "drift__std_900s"))
    assert math.isnan(_val(mat, 0, "drift__diff_1"))
    assert math.isnan(_val(mat, 0, "drift__slope_900s"))

    # Row 2 (t0 + 6m) has all 3 points in 900s and 1800s, and 2 points (0.20, 0.40) in 300s
    assert _val(mat, 2, "drift__score_latest") == pytest.approx(0.40)
    assert _val(mat, 2, "drift__mean_900s") == pytest.approx((0.10 + 0.20 + 0.40) / 3.0)
    assert _val(mat, 2, "drift__max_900s") == pytest.approx(0.40)
    assert _val(mat, 2, "drift__min_900s") == pytest.approx(0.10)
    assert _val(mat, 2, "drift__range_900s") == pytest.approx(0.30)
    assert _val(mat, 2, "drift__diff_1") == pytest.approx(0.20)
    assert _val(mat, 2, "drift__rel_change_1") == pytest.approx((0.40 - 0.20) / 0.20)
    assert _val(mat, 2, "drift__roc_900s") == pytest.approx((0.40 - 0.10) / 6.0)
    # Exact OLS slope for (0, 0.10), (2, 0.20), (6, 0.40) is 0.05/min
    assert _val(mat, 2, "drift__slope_900s") == pytest.approx(0.05)
    assert _val(mat, 2, "drift__trend_dir_900s") == 1.0

    # Cross-dimensional interactions at row 2: drift=0.40 (>=0.25), perf=0.60 (>=0.25 & >=0.50)
    assert _val(mat, 2, "cross__dims_above_med") == 2.0
    assert _val(mat, 2, "cross__dims_above_high") == 1.0
    assert _val(mat, 2, "cross__simultaneous_rising") == 2.0
    assert _val(mat, 2, "cross__max_dim_score") == pytest.approx(0.60)
    assert _val(mat, 2, "quality__score_latest") == pytest.approx(0.80)
    assert _val(mat, 2, "quality__diff_1") == pytest.approx(-0.05)


def test_nan_preservation_near_zero_denominators_and_volatility_floor() -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    snaps = [
        _snap(
            t0,
            {DimensionName.DRIFT: 0.002, DimensionName.FAIRNESS: None},
            missing_dims=["fairness"],
        ),
        _snap(
            t0 + timedelta(minutes=1),
            {DimensionName.DRIFT: 0.002, DimensionName.FAIRNESS: None},
            missing_dims=["fairness"],
        ),
        _snap(
            t0 + timedelta(minutes=2),
            {DimensionName.DRIFT: 0.002, DimensionName.FAIRNESS: None},
            missing_dims=["fairness"],
        ),
    ]
    mat = FeatureExtractor().extract(snaps)

    # Missing dimension stays NaN (never 0.0)
    assert math.isnan(_val(mat, 2, "fairness__score_latest"))
    assert math.isnan(_val(mat, 2, "fairness__mean_900s"))
    assert _val(mat, 2, "fairness__coverage_latest") == 0.0
    assert _val(mat, 2, "quality__missing_dim_count") == 1.0
    assert _val(mat, 2, "quality__degraded_flag") == 1.0

    # Near-zero denominator (< 0.01) yields NaN for rel_change_1
    assert math.isnan(_val(mat, 2, "drift__rel_change_1"))
    # Zero std_1800s uses floor=0.01 -> 0.0 / 0.01 == 0.0
    assert _val(mat, 2, "drift__volatility_ratio") == pytest.approx(0.0)


def test_duplicate_and_non_monotonic_timestamps_rejected() -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    s1 = _snap(t0, {DimensionName.DRIFT: 0.1})
    s_dup = _snap(t0, {DimensionName.DRIFT: 0.2})
    s_back = _snap(t0 - timedelta(minutes=1), {DimensionName.DRIFT: 0.2})

    extractor = FeatureExtractor()
    with pytest.raises(ValueError, match="Duplicate"):
        extractor.extract([s1, s_dup])
    with pytest.raises(ValueError, match="Non-monotonic"):
        extractor.extract([s1, s_back])


def test_strict_causality_and_train_only_preprocessing_isolation() -> None:
    t0 = datetime(2026, 12, 1, 0, 0, tzinfo=UTC)
    train_snaps = [
        _snap(t0 + timedelta(minutes=i), {DimensionName.DRIFT: 0.10 + 0.02 * i}) for i in range(5)
    ]
    val_snaps_a = [
        _snap(
            t0 + timedelta(minutes=40 + i),
            {DimensionName.DRIFT: 0.50 + 0.05 * i, DimensionName.FAIRNESS: None},
        )
        for i in range(4)
    ]
    # Perturb future snapshot at index 3
    val_snaps_b = list(val_snaps_a)
    val_snaps_b[3] = _snap(
        t0 + timedelta(minutes=43), {DimensionName.DRIFT: 0.99, DimensionName.FAIRNESS: 0.99}
    )

    extractor = FeatureExtractor()
    mat_a = extractor.extract(val_snaps_a)
    mat_b = extractor.extract(val_snaps_b)
    # Rows 0, 1, 2 must be bit-for-bit identical despite perturbing row 3
    for r in range(3):
        for va, vb in zip(mat_a.rows[r], mat_b.rows[r], strict=True):
            assert (math.isnan(va) and math.isnan(vb)) or va == vb

    # Native-NaN adapter preserves NaN and rejects incompatible estimator
    native = NativeNaNAdapter(supports_native_nan=True)
    native_out = native.fit_transform(mat_a)
    assert math.isnan(_val(native_out, 0, "fairness__score_latest"))
    with pytest.raises(ValueError, match="supports_native_nan"):
        NativeNaNAdapter(supports_native_nan=False).fit(mat_a)

    # ImputedScaledAdapter fits on train only; val/test changes cannot affect fitted params
    train_mat = extractor.extract(train_snaps)
    adapter = ImputedScaledAdapter().fit(train_mat)
    medians_before = list(adapter._medians)
    means_before = list(adapter._means)
    val_out = adapter.transform(mat_a)
    assert adapter._medians == medians_before
    assert adapter._means == means_before
    assert len(val_out.feature_names) == len(train_mat.feature_names) * 2
    assert not any(math.isnan(v) for row in val_out.rows for v in row)


def test_multiseed_96h_benchmark_integrity() -> None:
    benchmarks = build_96h_multiseed_benchmark(seeds=(101, 202, 303))
    benchmarks_repeat = build_96h_multiseed_benchmark(seeds=(101, 202, 303))

    for seed in (101, 202, 303):
        ds = benchmarks[seed]
        ds2 = benchmarks_repeat[seed]
        assert ds.manifest.derived_purge_gap_seconds == 1800
        assert (
            ds.manifest.splits["train"].sha256_events == ds2.manifest.splits["train"].sha256_events
        )
        assert ds.manifest.splits["val"].sha256_events == ds2.manifest.splits["val"].sha256_events
        assert ds.manifest.splits["test"].sha256_events == ds2.manifest.splits["test"].sha256_events

        tr_ids = set(ds.manifest.splits["train"].distinct_incident_ids)
        va_ids = set(ds.manifest.splits["val"].distinct_incident_ids)
        te_ids = set(ds.manifest.splits["test"].distinct_incident_ids)

        assert len(tr_ids) == 14
        assert len(va_ids) >= 6
        assert len(te_ids) >= 6
        assert tr_ids.isdisjoint(va_ids)
        assert va_ids.isdisjoint(te_ids)
        assert tr_ids.isdisjoint(te_ids)
