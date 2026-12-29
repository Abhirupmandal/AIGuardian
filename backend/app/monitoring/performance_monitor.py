"""Performance Degradation Monitoring using NannyML CBPE and Scikit-learn."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score

from app.core.config import get_settings
from app.engines.normalization import (
    AssessmentStatus,
    StructuredRiskAssessment,
    normalize_metric_aware,
)
from app.schemas.common import DimensionName

logger = logging.getLogger(__name__)

HIGHER_IS_BETTER_METRICS = {"roc_auc", "accuracy", "f1"}
LOWER_IS_BETTER_METRICS = {"log_loss", "brier_score", "error_rate"}


def _to_df(data: pd.DataFrame | list[dict[str, Any]] | None, max_rows: int) -> pd.DataFrame:
    if data is None:
        return pd.DataFrame()
    if isinstance(data, pd.DataFrame):
        return data.iloc[:max_rows].copy() if len(data) > max_rows else data.copy()
    if isinstance(data, list):
        return pd.DataFrame(data[:max_rows])
    return pd.DataFrame()


def _validate_probabilities(y_pred_proba: np.ndarray | None, metric_name: str) -> np.ndarray:
    """Ensure y_pred_proba is present, finite, and within [0.0, 1.0]."""
    if y_pred_proba is None:
        raise ValueError(f"{metric_name} requires y_pred_proba.")
    arr = np.asarray(y_pred_proba, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{metric_name} received non-finite values in y_pred_proba.")
    if np.any((arr < 0.0) | (arr > 1.0)):
        raise ValueError(f"{metric_name} requires y_pred_proba values in [0.0, 1.0].")
    return arr


def _resolve_binary_predictions(
    y_pred: np.ndarray | None,
    y_pred_proba: np.ndarray | None,
    metric_name: str,
) -> np.ndarray:
    """Return discrete predictions from y_pred or thresholded y_pred_proba."""
    if y_pred is not None:
        return np.asarray(y_pred)
    probs = _validate_probabilities(y_pred_proba, metric_name)
    return (probs >= 0.5).astype(int)


def _compute_sklearn_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray | None,
    y_pred_proba: np.ndarray | None,
    metric_name: str,
) -> float:
    """Compute a classification performance metric using Scikit-learn."""
    if metric_name == "roc_auc":
        probs = _validate_probabilities(y_pred_proba, metric_name)
        if len(np.unique(y_true)) < 2:
            raise ValueError("roc_auc requires at least two classes in y_true.")
        return float(roc_auc_score(y_true, probs))

    if metric_name == "accuracy":
        preds = _resolve_binary_predictions(y_pred, y_pred_proba, metric_name)
        return float(accuracy_score(y_true, preds))

    if metric_name == "f1":
        preds = _resolve_binary_predictions(y_pred, y_pred_proba, metric_name)
        return float(f1_score(y_true, preds, zero_division=0))

    if metric_name == "log_loss":
        probs = _validate_probabilities(y_pred_proba, metric_name)
        return float(log_loss(y_true, probs, labels=[0, 1]))

    if metric_name == "brier_score":
        probs = _validate_probabilities(y_pred_proba, metric_name)
        return float(brier_score_loss(y_true, probs))

    if metric_name == "error_rate":
        preds = _resolve_binary_predictions(y_pred, y_pred_proba, metric_name)
        return float(1.0 - accuracy_score(y_true, preds))

    raise ValueError(f"Unsupported performance metric: '{metric_name}'.")


class PerformanceMonitor:
    """Evaluates performance degradation via Scikit-learn or NannyML CBPE."""

    def __init__(
        self,
        max_drop_tolerance: float | None = None,
        min_samples: int | None = None,
        max_batch_rows: int | None = None,
    ) -> None:
        settings = get_settings()
        self.max_drop_tolerance = (
            max_drop_tolerance
            if max_drop_tolerance is not None
            else settings.performance_max_drop_tolerance
        )
        self.min_samples = (
            min_samples if min_samples is not None else settings.performance_min_samples
        )
        self.max_batch_rows = (
            max_batch_rows if max_batch_rows is not None else settings.monitoring_max_batch_rows
        )

    def evaluate(
        self,
        current_data: pd.DataFrame | list[dict[str, Any]] | None,
        reference_data: pd.DataFrame | list[dict[str, Any]] | None = None,
        metric_name: str = "roc_auc",
        baseline_value: float | None = None,
        max_drop_tolerance: float | None = None,
        y_true_col: str = "y_true",
        y_pred_col: str = "y_pred",
        y_pred_proba_col: str = "y_pred_proba",
    ) -> StructuredRiskAssessment:
        """Evaluate current performance against baseline, using CBPE when labels are missing."""
        now = datetime.now(UTC)
        if metric_name not in HIGHER_IS_BETTER_METRICS | LOWER_IS_BETTER_METRICS:
            return StructuredRiskAssessment(
                dimension=DimensionName.PERFORMANCE,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=baseline_value,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"Unsupported performance metric '{metric_name}'."],
            )

        higher_is_better = metric_name in HIGHER_IS_BETTER_METRICS
        tolerance = (
            max_drop_tolerance if max_drop_tolerance is not None else self.max_drop_tolerance
        )

        cur_df = _to_df(current_data, self.max_batch_rows)
        ref_df = _to_df(reference_data, self.max_batch_rows)

        if cur_df.empty or len(cur_df) < self.min_samples:
            return StructuredRiskAssessment(
                dimension=DimensionName.PERFORMANCE,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=baseline_value,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                evidence={"current_rows": len(cur_df), "min_samples": self.min_samples},
                findings=[
                    f"Insufficient samples for performance monitoring (need >= {self.min_samples})."
                ],
            )

        has_cur_labels = y_true_col in cur_df.columns and cur_df[y_true_col].notna().all()

        # Case 1: Ground-truth labels are available -> Scikit-learn evaluation
        if has_cur_labels:
            has_proba = (
                y_pred_proba_col in cur_df.columns and cur_df[y_pred_proba_col].notna().all()
            )
            has_pred = y_pred_col in cur_df.columns and cur_df[y_pred_col].notna().all()
            needs_proba = metric_name in ("roc_auc", "log_loss", "brier_score")
            if (needs_proba and not has_proba) or (not has_pred and not has_proba):
                return StructuredRiskAssessment(
                    dimension=DimensionName.PERFORMANCE,
                    risk_score=None,
                    metric_name=metric_name,
                    metric_value=None,
                    baseline_value=baseline_value,
                    status=AssessmentStatus.INSUFFICIENT_DATA,
                    timestamp=now,
                    findings=[
                        f"Required prediction/probability inputs missing for '{metric_name}'."
                    ],
                )
            try:
                y_true = cur_df[y_true_col].to_numpy()
                y_pred = cur_df[y_pred_col].to_numpy() if has_pred else None
                y_proba = cur_df[y_pred_proba_col].to_numpy(dtype=float) if has_proba else None
                current_val = _compute_sklearn_metric(y_true, y_pred, y_proba, metric_name)

                eff_baseline = baseline_value
                if eff_baseline is None and not ref_df.empty and y_true_col in ref_df.columns:
                    ref_y_true = ref_df[y_true_col].to_numpy()
                    ref_y_pred = (
                        ref_df[y_pred_col].to_numpy() if y_pred_col in ref_df.columns else None
                    )
                    ref_y_proba = (
                        ref_df[y_pred_proba_col].to_numpy(dtype=float)
                        if y_pred_proba_col in ref_df.columns
                        else None
                    )
                    eff_baseline = _compute_sklearn_metric(
                        ref_y_true, ref_y_pred, ref_y_proba, metric_name
                    )

                if eff_baseline is None:
                    return StructuredRiskAssessment(
                        dimension=DimensionName.PERFORMANCE,
                        risk_score=None,
                        metric_name=metric_name,
                        metric_value=round(current_val, 6),
                        baseline_value=None,
                        status=AssessmentStatus.INSUFFICIENT_DATA,
                        timestamp=now,
                        findings=["Baseline performance value or labeled reference data required."],
                    )

                risk_score = normalize_metric_aware(
                    baseline=eff_baseline,
                    current=current_val,
                    tolerance=tolerance,
                    higher_is_better=higher_is_better,
                )
                return StructuredRiskAssessment(
                    dimension=DimensionName.PERFORMANCE,
                    risk_score=risk_score,
                    metric_name=metric_name,
                    metric_value=round(current_val, 6),
                    baseline_value=round(eff_baseline, 6),
                    status=AssessmentStatus.COMPLETED,
                    timestamp=now,
                    evidence={
                        "mode": "sklearn_ground_truth",
                        "sample_count": len(cur_df),
                        "higher_is_better": higher_is_better,
                    },
                    findings=[
                        f"{metric_name}={current_val:.4f} vs baseline={eff_baseline:.4f} "
                        f"(risk={risk_score:.3f})."
                    ],
                    normalization_metadata={
                        "formula": (
                            "clip((baseline - current) / tol, 0, 1)"
                            if higher_is_better
                            else "clip((current - baseline) / tol, 0, 1)"
                        ),
                        "tolerance": tolerance,
                    },
                )
            except Exception as exc:
                logger.exception("Sklearn performance evaluation failed: %s", exc)
                return StructuredRiskAssessment(
                    dimension=DimensionName.PERFORMANCE,
                    risk_score=None,
                    metric_name=metric_name,
                    metric_value=None,
                    baseline_value=baseline_value,
                    status=AssessmentStatus.FAILED,
                    timestamp=now,
                    findings=[f"Performance evaluation failed: {exc}"],
                )

        # Case 2: Ground-truth labels delayed/unavailable -> NannyML CBPE estimation
        if metric_name not in ("roc_auc", "accuracy", "f1"):
            return StructuredRiskAssessment(
                dimension=DimensionName.PERFORMANCE,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=baseline_value,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=[
                    "Ground-truth labels unavailable and NannyML CBPE does not support "
                    f"'{metric_name}'."
                ],
            )

        if (
            ref_df.empty
            or len(ref_df) < self.min_samples
            or y_true_col not in ref_df.columns
            or y_pred_proba_col not in ref_df.columns
            or y_pred_proba_col not in cur_df.columns
        ):
            return StructuredRiskAssessment(
                dimension=DimensionName.PERFORMANCE,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=baseline_value,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=[
                    "Ground-truth labels unavailable; labeled reference data and y_pred_proba "
                    "are required for NannyML CBPE estimation."
                ],
            )

        try:
            estimated_val, realized_ref = self._run_nannyml_cbpe(
                ref_df=ref_df,
                cur_df=cur_df,
                metric_name=metric_name,
                y_true_col=y_true_col,
                y_pred_col=y_pred_col,
                y_pred_proba_col=y_pred_proba_col,
            )
            eff_baseline = baseline_value if baseline_value is not None else realized_ref
            if eff_baseline is None:
                return StructuredRiskAssessment(
                    dimension=DimensionName.PERFORMANCE,
                    risk_score=None,
                    metric_name=metric_name,
                    metric_value=round(estimated_val, 6),
                    baseline_value=None,
                    status=AssessmentStatus.INSUFFICIENT_DATA,
                    timestamp=now,
                    findings=["Could not determine baseline performance from reference data."],
                )

            risk_score = normalize_metric_aware(
                baseline=eff_baseline,
                current=estimated_val,
                tolerance=tolerance,
                higher_is_better=True,
            )
            return StructuredRiskAssessment(
                dimension=DimensionName.PERFORMANCE,
                risk_score=risk_score,
                metric_name=f"cbpe_estimated_{metric_name}",
                metric_value=round(estimated_val, 6),
                baseline_value=round(eff_baseline, 6),
                status=AssessmentStatus.COMPLETED,
                timestamp=now,
                evidence={
                    "mode": "nannyml_cbpe",
                    "reference_rows": len(ref_df),
                    "analysis_rows": len(cur_df),
                    "higher_is_better": True,
                },
                findings=[
                    f"Labels delayed: NannyML CBPE estimated {metric_name}={estimated_val:.4f} "
                    f"vs baseline={eff_baseline:.4f} (risk={risk_score:.3f})."
                ],
                normalization_metadata={
                    "formula": "clip((baseline - cbpe_estimated) / tol, 0, 1)",
                    "tolerance": tolerance,
                },
            )
        except Exception as exc:
            logger.exception("NannyML CBPE estimation failed: %s", exc)
            return StructuredRiskAssessment(
                dimension=DimensionName.PERFORMANCE,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=baseline_value,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"NannyML CBPE estimation failed: {exc}"],
            )

    def _run_nannyml_cbpe(
        self,
        ref_df: pd.DataFrame,
        cur_df: pd.DataFrame,
        metric_name: str,
        y_true_col: str,
        y_pred_col: str,
        y_pred_proba_col: str,
    ) -> tuple[float, float | None]:
        """Fit NannyML CBPE on reference data and estimate current window performance."""
        import nannyml as nml

        ref_work = ref_df.copy()
        cur_work = cur_df.copy()

        if y_pred_col not in ref_work.columns:
            ref_work[y_pred_col] = (ref_work[y_pred_proba_col] >= 0.5).astype(int)
        if y_pred_col not in cur_work.columns:
            cur_work[y_pred_col] = (cur_work[y_pred_proba_col] >= 0.5).astype(int)

        chunk_size = max(10, min(len(ref_work), len(cur_work)))
        estimator = nml.CBPE(
            y_pred_proba=y_pred_proba_col,
            y_pred=y_pred_col,
            y_true=y_true_col,
            problem_type="classification_binary",
            metrics=[metric_name],
            chunk_size=chunk_size,
        )
        estimator.fit(ref_work)
        result = estimator.estimate(cur_work)

        ana_df = result.filter(period="analysis").to_df()
        ref_res_df = result.filter(period="reference").to_df()

        est_series = ana_df[(metric_name, "value")].dropna()
        if est_series.empty:
            raise ValueError("NannyML CBPE produced no analysis estimates.")
        estimated_val = float(est_series.mean())

        realized_series = ref_res_df[(metric_name, "realized")].dropna()
        realized_ref = float(realized_series.mean()) if not realized_series.empty else None
        return estimated_val, realized_ref
