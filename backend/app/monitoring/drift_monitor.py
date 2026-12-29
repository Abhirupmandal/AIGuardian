"""Data Drift Monitoring using Evidently AI and SciPy."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

from app.core.config import get_settings
from app.engines.normalization import (
    AssessmentStatus,
    StructuredRiskAssessment,
    normalize_proportion,
    validate_and_clip_score,
)
from app.schemas.common import DimensionName

logger = logging.getLogger(__name__)


def _to_dataframe(data: pd.DataFrame | list[dict[str, Any]] | None, max_rows: int) -> pd.DataFrame:
    """Convert tabular input to a bounded DataFrame to respect 8 GB RAM constraints."""
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.iloc[:max_rows].copy() if len(data) > max_rows else data.copy()
    if isinstance(data, list):
        return pd.DataFrame(data[:max_rows])
    return pd.DataFrame()


def _categorical_js_distance(ref_series: pd.Series, cur_series: pd.Series) -> float:
    """Compute Jensen-Shannon distance in [0, 1] between two categorical distributions."""
    ref_counts = ref_series.dropna().astype(str).value_counts(normalize=True)
    cur_counts = cur_series.dropna().astype(str).value_counts(normalize=True)
    categories = sorted(set(ref_counts.index).union(set(cur_counts.index)))
    if not categories:
        return 0.0
    p = np.array([ref_counts.get(cat, 0.0) for cat in categories], dtype=float)
    q = np.array([cur_counts.get(cat, 0.0) for cat in categories], dtype=float)
    if p.sum() == 0.0 or q.sum() == 0.0:
        return 1.0
    js = float(jensenshannon(p, q, base=2.0))
    if not np.isfinite(js):
        return 0.0
    return validate_and_clip_score(js)


class DriftMonitor:
    """Tabular data drift monitor backed by Evidently AI and SciPy."""

    def __init__(
        self,
        ks_alpha: float | None = None,
        max_wasserstein: float | None = None,
        js_max: float | None = None,
        min_samples: int | None = None,
        max_batch_rows: int | None = None,
    ) -> None:
        settings = get_settings()
        self.ks_alpha = ks_alpha if ks_alpha is not None else settings.drift_ks_alpha
        self.max_wasserstein = (
            max_wasserstein if max_wasserstein is not None else settings.drift_max_wasserstein
        )
        self.js_max = js_max if js_max is not None else settings.drift_js_max
        self.min_samples = min_samples if min_samples is not None else settings.drift_min_samples
        self.max_batch_rows = (
            max_batch_rows if max_batch_rows is not None else settings.monitoring_max_batch_rows
        )

    def evaluate(
        self,
        reference_data: pd.DataFrame | list[dict[str, Any]] | None,
        current_data: pd.DataFrame | list[dict[str, Any]] | None,
        features: list[str] | None = None,
        normalization_strategy: str = "hybrid",
    ) -> StructuredRiskAssessment:
        """Evaluate data drift between reference and current tabular datasets."""
        now = datetime.now(UTC)
        ref_df = _to_dataframe(reference_data, self.max_batch_rows)
        cur_df = _to_dataframe(current_data, self.max_batch_rows)

        if ref_df.empty or cur_df.empty:
            return StructuredRiskAssessment(
                dimension=DimensionName.DRIFT,
                risk_score=None,
                metric_name="drifted_column_share",
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=["Reference or current tabular dataset is empty."],
            )

        common_cols = (
            [c for c in features if c in ref_df.columns and c in cur_df.columns]
            if features
            else [c for c in ref_df.columns if c in cur_df.columns]
        )
        if not common_cols:
            return StructuredRiskAssessment(
                dimension=DimensionName.DRIFT,
                risk_score=None,
                metric_name="drifted_column_share",
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=["No overlapping feature columns between reference and current data."],
            )

        if len(ref_df) < self.min_samples or len(cur_df) < self.min_samples:
            return StructuredRiskAssessment(
                dimension=DimensionName.DRIFT,
                risk_score=None,
                metric_name="drifted_column_share",
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                evidence={
                    "reference_rows": len(ref_df),
                    "current_rows": len(cur_df),
                    "min_samples": self.min_samples,
                },
                findings=[
                    f"Insufficient samples for drift analysis (need >= {self.min_samples} rows)."
                ],
            )

        ref_sub = ref_df[common_cols]
        cur_sub = cur_df[common_cols]

        try:
            evidently_result = self._run_evidently(ref_sub, cur_sub)
            scipy_result = self._run_scipy(ref_sub, cur_sub, common_cols)
        except Exception as exc:
            logger.exception("Drift monitoring execution failed: %s", exc)
            return StructuredRiskAssessment(
                dimension=DimensionName.DRIFT,
                risk_score=None,
                metric_name="drifted_column_share",
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"Drift monitoring failed: {exc}"],
            )

        drifted_cols = evidently_result["drifted_columns"]
        total_cols = len(common_cols)
        drifted_share = normalize_proportion(len(drifted_cols), total_cols)
        distance_risk = scipy_result["mean_normalized_distance"]

        if normalization_strategy == "drifted_share":
            risk_score = drifted_share
            metric_name = "drifted_column_share"
            metric_value = drifted_share
        elif normalization_strategy == "distance":
            risk_score = distance_risk
            metric_name = "mean_normalized_distribution_distance"
            metric_value = distance_risk
        else:
            risk_score = validate_and_clip_score(0.5 * drifted_share + 0.5 * distance_risk)
            metric_name = "hybrid_drift_score"
            metric_value = risk_score

        findings: list[str] = []
        if drifted_cols:
            findings.append(
                f"Detected drift in {len(drifted_cols)}/{total_cols} column(s): "
                + ", ".join(drifted_cols[:10])
            )
        else:
            findings.append("All monitored features remain within reference distribution bounds.")

        return StructuredRiskAssessment(
            dimension=DimensionName.DRIFT,
            risk_score=risk_score,
            metric_name=metric_name,
            metric_value=round(metric_value, 6),
            baseline_value=0.0,
            status=AssessmentStatus.COMPLETED,
            timestamp=now,
            evidence={
                "total_monitored_columns": total_cols,
                "drifted_columns_count": len(drifted_cols),
                "drifted_columns": drifted_cols,
                "drifted_column_share": drifted_share,
                "mean_normalized_distance": distance_risk,
                "evidently": evidently_result,
                "scipy_per_column": scipy_result["per_column"],
            },
            findings=findings,
            normalization_metadata={
                "strategy": normalization_strategy,
                "ks_alpha": self.ks_alpha,
                "max_wasserstein": self.max_wasserstein,
                "js_max": self.js_max,
            },
        )

    def _run_evidently(self, ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
        """Run Evidently DataDriftPreset and extract drifted columns."""
        from evidently import Report
        from evidently.presets import DataDriftPreset

        report = Report([DataDriftPreset(num_method="ks", num_threshold=self.ks_alpha)])
        snapshot = report.run(current_data=cur_df, reference_data=ref_df)
        raw = snapshot.dict()

        drifted_columns: list[str] = []
        column_p_values: dict[str, dict[str, Any]] = {}
        evidently_share = 0.0

        for metric in raw.get("metrics", []):
            cfg = metric.get("config", {})
            m_type = str(cfg.get("type", ""))
            val = metric.get("value")
            if "DriftedColumnsCount" in m_type and isinstance(val, dict):
                evidently_share = float(val.get("share", 0.0))
            elif "ValueDrift" in m_type:
                col = cfg.get("column")
                threshold = float(cfg.get("threshold", self.ks_alpha))
                method = str(cfg.get("method", ""))
                if col is not None and isinstance(val, (int, float)):
                    val_f = float(val)
                    # Evidently ValueDrift returns p-value for statistical tests
                    # (drifted if < threshold) or distance otherwise (>= threshold).
                    method_l = method.lower()
                    is_p_value = (
                        any(
                            tok in method_l
                            for tok in (
                                "p_value",
                                "ks",
                                "chisquare",
                                "z-test",
                                "anderson",
                                "fisher",
                                "cramer",
                                "mannw",
                                "g_test",
                                "t_test",
                            )
                        )
                        and "distance" not in method_l
                    )
                    is_drifted = val_f < threshold if is_p_value else val_f >= threshold
                    if is_drifted:
                        drifted_columns.append(str(col))
                    column_p_values[str(col)] = {
                        "method": method,
                        "value": round(val_f, 6),
                        "threshold": threshold,
                        "drifted": is_drifted,
                    }

        return {
            "drifted_columns": sorted(set(drifted_columns)),
            "drifted_share": round(evidently_share, 6),
            "columns": column_p_values,
        }

    def _run_scipy(
        self,
        ref_df: pd.DataFrame,
        cur_df: pd.DataFrame,
        columns: list[str],
    ) -> dict[str, Any]:
        """Compute SciPy KS-test, Wasserstein distance, and Jensen-Shannon distance per column."""
        per_column: dict[str, dict[str, Any]] = {}
        normalized_distances: list[float] = []

        for col in columns:
            ref_s = ref_df[col].dropna()
            cur_s = cur_df[col].dropna()
            if ref_s.empty or cur_s.empty:
                continue

            if pd.api.types.is_numeric_dtype(ref_s) and pd.api.types.is_numeric_dtype(cur_s):
                ref_arr = ref_s.to_numpy(dtype=float)
                cur_arr = cur_s.to_numpy(dtype=float)
                ks_res = ks_2samp(ref_arr, cur_arr)
                w_dist = float(wasserstein_distance(ref_arr, cur_arr))
                # Normalize Wasserstein by reference scale to keep distance scale-aware
                ref_scale = float(np.std(ref_arr))
                denom = max(ref_scale * self.max_wasserstein, self.max_wasserstein, 1e-6)
                norm_dist = validate_and_clip_score(w_dist / denom)
                normalized_distances.append(norm_dist)
                per_column[col] = {
                    "dtype": "numeric",
                    "ks_statistic": round(float(ks_res.statistic), 6),
                    "ks_p_value": round(float(ks_res.pvalue), 6),
                    "ks_drifted": bool(ks_res.pvalue < self.ks_alpha),
                    "wasserstein_distance": round(w_dist, 6),
                    "normalized_distance": norm_dist,
                }
            else:
                js_dist = _categorical_js_distance(ref_s, cur_s)
                norm_dist = validate_and_clip_score(js_dist / max(self.js_max, 1e-6))
                normalized_distances.append(norm_dist)
                per_column[col] = {
                    "dtype": "categorical",
                    "jensen_shannon_distance": round(js_dist, 6),
                    "normalized_distance": norm_dist,
                }

        mean_dist = (
            validate_and_clip_score(sum(normalized_distances) / len(normalized_distances))
            if normalized_distances
            else 0.0
        )
        return {
            "per_column": per_column,
            "mean_normalized_distance": mean_dist,
        }
