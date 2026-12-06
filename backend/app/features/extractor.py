"""Causal temporal feature extractor operating on ordered MetricSnapshotResponse sequences."""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from statistics import fmean

from app.features.config import FeatureConfig
from app.schemas.common import DimensionName
from app.schemas.snapshot import MetricSnapshotResponse

NAN = float("nan")
DIMENSIONS: tuple[DimensionName, ...] = (
    DimensionName.DRIFT,
    DimensionName.PERFORMANCE,
    DimensionName.FAIRNESS,
    DimensionName.SECURITY,
    DimensionName.OPERATIONAL_HEALTH,
)


@dataclass(frozen=True)
class FeatureMatrix:
    """Extracted temporal feature matrix with aligned timestamps and column names."""

    timestamps: list[datetime]
    feature_names: list[str]
    rows: list[list[float]]


def _is_valid(val: float | None) -> bool:
    return val is not None and math.isfinite(val)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return NAN
    mean = fmean(values)
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(max(0.0, var))


def _ols_slope(pairs: list[tuple[datetime, float]]) -> float:
    n = len(pairs)
    if n < 3:
        return NAN
    t0 = pairs[0][0]
    xs = [(ts - t0).total_seconds() / 60.0 for ts, _ in pairs]
    ys = [val for _, val in pairs]
    x_mean = fmean(xs)
    y_mean = fmean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom < 1e-9:
        return NAN
    numer = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    return numer / denom


def _roc(pairs: list[tuple[datetime, float]]) -> float:
    if len(pairs) < 2:
        return NAN
    dt_seconds = (pairs[-1][0] - pairs[0][0]).total_seconds()
    if dt_seconds < 1.0:
        return NAN
    return (pairs[-1][1] - pairs[0][1]) / (dt_seconds / 60.0)


class FeatureExtractor:
    """Extracts 146 causal temporal features from chronologically ordered MetricSnapshots."""

    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()

    def feature_names(self) -> list[str]:
        names: list[str] = []
        # 1. Current state
        for dim in DIMENSIONS:
            names.append(f"{dim.value}__score_latest")
        names.append("overall__score_latest")

        # 2. Rolling stats
        for dim in DIMENSIONS:
            for w in self.config.windows_for(dim):
                names.extend(
                    [
                        f"{dim.value}__mean_{w}s",
                        f"{dim.value}__max_{w}s",
                        f"{dim.value}__min_{w}s",
                        f"{dim.value}__std_{w}s",
                    ]
                )

        # 3. Temporal changes
        for dim in DIMENSIONS:
            names.extend([f"{dim.value}__diff_1", f"{dim.value}__rel_change_1"])
            for w in self.config.windows_for(dim):
                names.append(f"{dim.value}__roc_{w}s")

        # 4. Trend features
        for dim in DIMENSIONS:
            for w in self.config.windows_for(dim):
                names.extend([f"{dim.value}__slope_{w}s", f"{dim.value}__trend_dir_{w}s"])

        # 5. Volatility
        for dim in DIMENSIONS:
            names.extend([f"{dim.value}__range_900s", f"{dim.value}__volatility_ratio"])

        # 6. Cross-dimensional interactions
        names.extend(
            [
                "cross__dims_above_med",
                "cross__dims_above_high",
                "cross__simultaneous_rising",
                "cross__max_dim_score",
                "cross__score_dispersion",
            ]
        )

        # 7. Data reliability
        for dim in DIMENSIONS:
            names.append(f"{dim.value}__coverage_latest")
        names.extend(
            [
                "quality__score_latest",
                "quality__mean_900s",
                "quality__diff_1",
                "quality__missing_dim_count",
                "quality__degraded_flag",
            ]
        )
        return names

    def extract(self, snapshots: list[MetricSnapshotResponse]) -> FeatureMatrix:
        """Extract causal temporal features strictly within this snapshot sequence."""
        if not snapshots:
            return FeatureMatrix(timestamps=[], feature_names=self.feature_names(), rows=[])

        for i in range(1, len(snapshots)):
            prev_ts = snapshots[i - 1].snapshot_timestamp
            curr_ts = snapshots[i].snapshot_timestamp
            if curr_ts == prev_ts:
                raise ValueError(f"Duplicate snapshot_timestamp detected at {curr_ts.isoformat()}.")
            if curr_ts < prev_ts:
                raise ValueError(
                    f"Non-monotonic timestamp: {curr_ts.isoformat()} < {prev_ts.isoformat()}."
                )

        names = self.feature_names()
        timestamps: list[datetime] = []
        rows: list[list[float]] = []

        for idx, snap in enumerate(snapshots):
            t = snap.snapshot_timestamp
            timestamps.append(t)
            # Strict causality: only snapshots[0 : idx + 1] (i.e. tau <= t) are visible
            history = snapshots[: idx + 1]
            row = self._extract_row(t, snap, history)
            rows.append(row)

        return FeatureMatrix(timestamps=timestamps, feature_names=names, rows=rows)

    def _valid_series(
        self,
        history: list[MetricSnapshotResponse],
        t: datetime,
        window_seconds: int,
        dim: DimensionName,
    ) -> list[tuple[datetime, float]]:
        cutoff = t - timedelta(seconds=window_seconds)
        pairs: list[tuple[datetime, float]] = []
        for s in history:
            if s.snapshot_timestamp <= cutoff:
                continue
            summary = s.dimension_scores.get(dim)
            if summary is not None and _is_valid(summary.risk_score):
                pairs.append((s.snapshot_timestamp, float(summary.risk_score)))  # type: ignore[arg-type]
        return pairs

    def _extract_row(
        self,
        t: datetime,
        current: MetricSnapshotResponse,
        history: list[MetricSnapshotResponse],
    ) -> list[float]:
        cfg = self.config
        row: list[float] = []

        latest_scores: dict[DimensionName, float] = {}
        for dim in DIMENSIONS:
            summary = current.dimension_scores.get(dim)
            val = (
                float(summary.risk_score)
                if summary is not None
                and summary.risk_score is not None
                and math.isfinite(summary.risk_score)
                else NAN
            )
            latest_scores[dim] = val
            row.append(val)

        overall_val = (
            float(current.overall_risk_score)
            if current.overall_risk_score is not None
            and math.isfinite(current.overall_risk_score)
            else NAN
        )
        row.append(overall_val)

        # Precompute series per (dim, window) for reuse
        max_w = max(cfg.windows_seconds)
        series_cache: dict[tuple[DimensionName, int], list[tuple[datetime, float]]] = {}
        for dim in DIMENSIONS:
            for w in cfg.windows_for(dim):
                series_cache[(dim, w)] = self._valid_series(history, t, w, dim)

        # 2. Rolling stats
        std_300: dict[DimensionName, float] = {}
        std_1800: dict[DimensionName, float] = {}
        for dim in DIMENSIONS:
            for w in cfg.windows_for(dim):
                vals = [v for _, v in series_cache[(dim, w)]]
                if vals:
                    mean_v = fmean(vals)
                    max_v = max(vals)
                    min_v = min(vals)
                    std_v = _sample_std(vals)
                else:
                    mean_v = max_v = min_v = std_v = NAN
                if w == 300:
                    std_300[dim] = std_v
                if w == 1800:
                    std_1800[dim] = std_v
                row.extend([mean_v, max_v, min_v, std_v])

        # 3. Temporal changes
        diff_1_map: dict[DimensionName, float] = {}
        for dim in DIMENSIONS:
            long_pairs = self._valid_series(history, t, max_w, dim)
            cur_v = latest_scores[dim]
            if math.isnan(cur_v) or len(long_pairs) < 2:
                diff_1 = NAN
                rel_1 = NAN
            else:
                prev_v = long_pairs[-2][1]
                diff_1 = cur_v - prev_v
                if prev_v < cfg.rel_change_min_denom:
                    rel_1 = NAN
                else:
                    raw_rel = diff_1 / prev_v
                    rel_1 = max(-cfg.rel_change_clip, min(cfg.rel_change_clip, raw_rel))
            diff_1_map[dim] = diff_1
            row.extend([diff_1, rel_1])
            for w in cfg.windows_for(dim):
                row.append(_roc(series_cache[(dim, w)]))

        # 4. Trend features
        for dim in DIMENSIONS:
            for w in cfg.windows_for(dim):
                slope = _ols_slope(series_cache[(dim, w)])
                if math.isnan(slope):
                    t_dir = NAN
                elif slope > cfg.slope_deadzone:
                    t_dir = 1.0
                elif slope < -cfg.slope_deadzone:
                    t_dir = -1.0
                else:
                    t_dir = 0.0
                row.extend([slope, t_dir])

        # 5. Volatility
        for dim in DIMENSIONS:
            pairs_900 = series_cache.get((dim, 900)) or self._valid_series(history, t, 900, dim)
            vals_900 = [v for _, v in pairs_900]
            range_900 = (max(vals_900) - min(vals_900)) if len(vals_900) >= 2 else NAN
            s300 = std_300.get(dim, NAN)
            s1800 = std_1800.get(dim, NAN)
            if math.isnan(s300) or math.isnan(s1800):
                vol_ratio = NAN
            else:
                vol_ratio = s300 / max(s1800, cfg.volatility_floor)
            row.extend([range_900, vol_ratio])

        # 6. Cross-dimensional interactions
        avail_latest = [v for v in latest_scores.values() if not math.isnan(v)]
        if avail_latest:
            above_med = float(sum(1 for v in avail_latest if v >= 0.25))
            above_high = float(sum(1 for v in avail_latest if v >= 0.50))
            max_dim = max(avail_latest)
            disp = _sample_std(avail_latest)
        else:
            above_med = above_high = max_dim = disp = NAN

        valid_diffs = [v for v in diff_1_map.values() if not math.isnan(v)]
        sim_rising = (
            float(sum(1 for v in valid_diffs if v > cfg.simultaneous_rising_delta))
            if valid_diffs
            else NAN
        )
        row.extend([above_med, above_high, sim_rising, max_dim, disp])

        # 7. Data reliability
        for dim in DIMENSIONS:
            summary = current.dimension_scores.get(dim)
            cov = float(summary.indicator_coverage) if summary is not None else 0.0
            row.append(cov)

        q_latest = float(current.data_quality_score)
        q_900 = [
            float(s.data_quality_score)
            for s in history
            if s.snapshot_timestamp > t - timedelta(seconds=900)
        ]
        q_mean_900 = fmean(q_900) if q_900 else NAN

        q_long = [
            float(s.data_quality_score)
            for s in history
            if s.snapshot_timestamp > t - timedelta(seconds=max_w)
        ]
        q_diff = (q_long[-1] - q_long[-2]) if len(q_long) >= 2 else NAN

        row.extend(
            [
                q_latest,
                q_mean_900,
                q_diff,
                float(len(current.missing_dimensions)),
                1.0 if current.has_degraded_dimensions else 0.0,
            ]
        )
        return row
