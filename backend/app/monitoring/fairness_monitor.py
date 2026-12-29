"""Fairness & Bias Monitoring using Fairlearn."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    selection_rate,
)

from app.core.config import get_settings
from app.engines.normalization import (
    AssessmentStatus,
    StructuredRiskAssessment,
    normalize_magnitude,
)
from app.schemas.common import DimensionName

logger = logging.getLogger(__name__)


class FairnessMonitor:
    """Evaluates subgroup fairness for tabular classification models via Fairlearn."""

    def __init__(
        self,
        max_dp_diff_tolerance: float | None = None,
        max_eo_diff_tolerance: float | None = None,
        min_samples: int | None = None,
        max_batch_rows: int | None = None,
    ) -> None:
        settings = get_settings()
        self.max_dp_diff_tolerance = (
            max_dp_diff_tolerance
            if max_dp_diff_tolerance is not None
            else settings.fairness_max_dp_diff_tolerance
        )
        self.max_eo_diff_tolerance = (
            max_eo_diff_tolerance
            if max_eo_diff_tolerance is not None
            else settings.fairness_max_eo_diff_tolerance
        )
        self.min_samples = min_samples if min_samples is not None else settings.fairness_min_samples
        self.max_batch_rows = (
            max_batch_rows if max_batch_rows is not None else settings.monitoring_max_batch_rows
        )

    def evaluate(
        self,
        data: pd.DataFrame | list[dict[str, Any]] | None,
        sensitive_feature_col: str = "sensitive_attribute",
        y_pred_col: str = "y_pred",
        y_true_col: str = "y_true",
        metric_name: str = "demographic_parity_difference",
        max_tolerance: float | None = None,
    ) -> StructuredRiskAssessment:
        """Evaluate fairness disparity across sensitive groups using Fairlearn."""
        now = datetime.now(UTC)

        if data is None:
            df = pd.DataFrame()
        elif isinstance(data, pd.DataFrame):
            df = data.iloc[: self.max_batch_rows].copy()
        else:
            df = pd.DataFrame(data[: self.max_batch_rows])

        if df.empty or len(df) < self.min_samples:
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                evidence={"sample_count": len(df), "min_samples": self.min_samples},
                findings=[
                    f"Insufficient samples for fairness evaluation (need >= {self.min_samples})."
                ],
            )

        if sensitive_feature_col not in df.columns or y_pred_col not in df.columns:
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=[
                    f"Required columns '{sensitive_feature_col}' and/or '{y_pred_col}' "
                    "are unavailable."
                ],
            )

        has_y_true = y_true_col in df.columns and df[y_true_col].notna().all()
        if metric_name == "equalized_odds_difference" and not has_y_true:
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=[
                    "Ground-truth labels ('y_true') are required to evaluate "
                    "equalized odds difference."
                ],
            )

        clean_cols = [sensitive_feature_col, y_pred_col] + ([y_true_col] if has_y_true else [])
        work = df[clean_cols].dropna()
        if len(work) < self.min_samples:
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=["Too many missing values in fairness columns for reliable evaluation."],
            )

        sensitive = work[sensitive_feature_col].astype(str)
        if sensitive.nunique() < 2:
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=[f"At least 2 demographic groups required in '{sensitive_feature_col}'."],
            )

        y_pred = work[y_pred_col].to_numpy()
        y_true = work[y_true_col].to_numpy() if has_y_true else np.zeros(len(work), dtype=int)

        try:
            dp_diff = float(
                demographic_parity_difference(
                    y_true=y_true,
                    y_pred=y_pred,
                    sensitive_features=sensitive,
                )
            )
            dp_ratio = float(
                demographic_parity_ratio(
                    y_true=y_true,
                    y_pred=y_pred,
                    sensitive_features=sensitive,
                )
            )
            frame = MetricFrame(
                metrics={"selection_rate": selection_rate},
                y_true=y_true,
                y_pred=y_pred,
                sensitive_features=sensitive,
            )
            group_rates = {
                str(k): round(float(v), 6) for k, v in frame.by_group["selection_rate"].items()
            }

            eo_diff: float | None = None
            if has_y_true:
                eo_diff = float(
                    equalized_odds_difference(
                        y_true=y_true,
                        y_pred=y_pred,
                        sensitive_features=sensitive,
                    )
                )
        except Exception as exc:
            logger.exception("Fairlearn evaluation failed: %s", exc)
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"Fairness evaluation failed: {exc}"],
            )

        if metric_name == "equalized_odds_difference":
            assert eo_diff is not None
            tol = max_tolerance if max_tolerance is not None else self.max_eo_diff_tolerance
            metric_val = eo_diff
            risk_score = normalize_magnitude(eo_diff, tol)
        elif metric_name == "demographic_parity_difference":
            tol = max_tolerance if max_tolerance is not None else self.max_dp_diff_tolerance
            metric_val = dp_diff
            risk_score = normalize_magnitude(dp_diff, tol)
        else:
            return StructuredRiskAssessment(
                dimension=DimensionName.FAIRNESS,
                risk_score=None,
                metric_name=metric_name,
                metric_value=None,
                baseline_value=0.0,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"Unsupported fairness metric '{metric_name}'."],
            )

        findings: list[str] = []
        if risk_score >= 0.5:
            findings.append(
                f"Elevated fairness disparity: {metric_name}={metric_val:.4f} "
                f"(risk={risk_score:.3f})."
            )
        else:
            findings.append(
                f"Fairness disparity within tolerance ({metric_name}={metric_val:.4f})."
            )

        return StructuredRiskAssessment(
            dimension=DimensionName.FAIRNESS,
            risk_score=risk_score,
            metric_name=metric_name,
            metric_value=round(metric_val, 6),
            baseline_value=0.0,
            status=AssessmentStatus.COMPLETED,
            timestamp=now,
            evidence={
                "sensitive_attribute": sensitive_feature_col,
                "sample_count": len(work),
                "demographic_parity_difference": round(dp_diff, 6),
                "demographic_parity_ratio": round(dp_ratio, 6),
                "equalized_odds_difference": round(eo_diff, 6) if eo_diff is not None else None,
                "group_selection_rates": group_rates,
                "labels_available": has_y_true,
            },
            findings=findings,
            normalization_metadata={
                "formula": "clip(abs(disparity) / tolerance, 0, 1)",
                "tolerance": tol,
            },
        )
