"""Security Anomaly Monitoring using PyOD (IForest and ECOD)."""

from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import UTC, datetime
from threading import Lock
from typing import Any, Literal

import numpy as np
import pandas as pd
from pyod.models.ecod import ECOD
from pyod.models.iforest import IForest

from app.core.config import get_settings
from app.engines.normalization import (
    AssessmentStatus,
    StructuredRiskAssessment,
    normalize_proportion,
)
from app.schemas.common import DimensionName

logger = logging.getLogger(__name__)

AlgorithmName = Literal["iforest", "ecod"]


def _build_detector(algorithm: str, contamination: float, random_state: int = 42) -> Any:
    """Instantiate a lightweight CPU-based PyOD detector."""
    algo = algorithm.lower().strip()
    if algo == "iforest":
        return IForest(
            contamination=contamination,
            n_estimators=100,
            random_state=random_state,
            n_jobs=1,
        )
    if algo == "ecod":
        return ECOD(contamination=contamination, n_jobs=1)
    raise ValueError(f"Unsupported PyOD algorithm '{algorithm}'. Expected 'iforest' or 'ecod'.")


def _extract_numeric_matrix(
    data: pd.DataFrame | list[dict[str, Any]] | np.ndarray | None,
    features: list[str] | None,
    max_rows: int,
) -> tuple[np.ndarray, list[str]]:
    """Extract a clean finite 2D float matrix for PyOD."""
    if data is None:
        return np.empty((0, 0)), []
    if isinstance(data, np.ndarray):
        arr = data[:max_rows]
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        return arr.astype(float), [f"f{i}" for i in range(arr.shape[1])]

    df = (
        data.iloc[:max_rows].copy()
        if isinstance(data, pd.DataFrame)
        else pd.DataFrame(data[:max_rows])
    )
    if df.empty:
        return np.empty((0, 0)), []

    cols = (
        [c for c in features if c in df.columns]
        if features
        else [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    )
    if not cols:
        return np.empty((0, 0)), []

    clean = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if clean.empty:
        return np.empty((0, 0)), cols
    return clean.to_numpy(dtype=float), cols


class SecurityAnomalyMonitor:
    """Unsupervised anomaly detection for request patterns using PyOD (IForest / ECOD)."""

    def __init__(
        self,
        algorithm: str | None = None,
        contamination: float | None = None,
        min_samples: int | None = None,
        max_batch_rows: int | None = None,
        max_cached_models: int | None = None,
        random_state: int = 42,
    ) -> None:
        settings = get_settings()
        self.algorithm = (algorithm or settings.security_default_algorithm).lower()
        self.contamination = (
            contamination if contamination is not None else settings.security_contamination
        )
        self.min_samples = min_samples if min_samples is not None else settings.security_min_samples
        self.max_batch_rows = (
            max_batch_rows if max_batch_rows is not None else settings.monitoring_max_batch_rows
        )
        self.max_cached_models = (
            max_cached_models
            if max_cached_models is not None
            else settings.security_model_cache_max_size
        )
        if self.max_cached_models < 1:
            raise ValueError(f"max_cached_models must be >= 1, got {self.max_cached_models}.")
        self.random_state = random_state
        self._fitted_models: OrderedDict[tuple[str, str, tuple[str, ...]], Any] = OrderedDict()
        self._cache_lock = Lock()

    def _get_cached_model(self, model_key: tuple[str, str, tuple[str, ...]]) -> Any | None:
        with self._cache_lock:
            detector = self._fitted_models.get(model_key)
            if detector is not None:
                self._fitted_models.move_to_end(model_key)
            return detector

    def _put_cached_model(self, model_key: tuple[str, str, tuple[str, ...]], detector: Any) -> None:
        with self._cache_lock:
            self._fitted_models[model_key] = detector
            self._fitted_models.move_to_end(model_key)
            while len(self._fitted_models) > self.max_cached_models:
                self._fitted_models.popitem(last=False)

    def fit(
        self,
        reference_data: pd.DataFrame | list[dict[str, Any]] | np.ndarray,
        features: list[str] | None = None,
        cache_key: str = "default",
    ) -> list[str]:
        """Fit a PyOD detector on baseline/reference data and cache it."""
        x_ref, cols = _extract_numeric_matrix(reference_data, features, self.max_batch_rows)
        if len(x_ref) < self.min_samples or x_ref.shape[1] == 0:
            raise ValueError(
                f"Insufficient reference samples/features to fit PyOD '{self.algorithm}'."
            )
        detector = _build_detector(self.algorithm, self.contamination, self.random_state)
        detector.fit(x_ref)
        self._put_cached_model((cache_key, self.algorithm, tuple(cols)), detector)
        return cols

    def evaluate(
        self,
        current_data: pd.DataFrame | list[dict[str, Any]] | np.ndarray | None,
        reference_data: pd.DataFrame | list[dict[str, Any]] | np.ndarray | None = None,
        features: list[str] | None = None,
        cache_key: str = "default",
        score_threshold: float | None = None,
    ) -> StructuredRiskAssessment:
        """Detect anomalous requests in current_data and normalize risk = anomalous / total."""
        now = datetime.now(UTC)
        x_cur, cols = _extract_numeric_matrix(current_data, features, self.max_batch_rows)

        if len(x_cur) == 0 or x_cur.shape[1] == 0:
            return StructuredRiskAssessment(
                dimension=DimensionName.SECURITY,
                risk_score=None,
                metric_name="anomalous_request_rate",
                metric_value=None,
                baseline_value=self.contamination,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                findings=["No valid numeric request telemetry available for anomaly detection."],
            )

        if len(x_cur) < self.min_samples:
            return StructuredRiskAssessment(
                dimension=DimensionName.SECURITY,
                risk_score=None,
                metric_name="anomalous_request_rate",
                metric_value=None,
                baseline_value=self.contamination,
                status=AssessmentStatus.INSUFFICIENT_DATA,
                timestamp=now,
                evidence={"sample_count": len(x_cur), "min_samples": self.min_samples},
                findings=[
                    f"Insufficient samples for anomaly detection (need >= {self.min_samples})."
                ],
            )

        model_key = (cache_key, self.algorithm, tuple(cols))
        detector = self._get_cached_model(model_key)

        try:
            if detector is None:
                if reference_data is not None:
                    self.fit(reference_data, features=cols, cache_key=cache_key)
                    detector = self._get_cached_model(model_key)
                    if detector is None:
                        raise RuntimeError("Fitted PyOD detector was not found in cache.")
                else:
                    # Fit on current batch if no cached model or reference batch was supplied
                    detector = _build_detector(
                        self.algorithm, self.contamination, self.random_state
                    )
                    detector.fit(x_cur)
                    self._put_cached_model(model_key, detector)

            raw_scores = np.asarray(detector.decision_function(x_cur), dtype=np.float64)
            if score_threshold is not None:
                labels = (raw_scores > score_threshold).astype(int)
                effective_threshold = float(score_threshold)
            else:
                labels = np.asarray(detector.predict(x_cur), dtype=int)
                effective_threshold = float(getattr(detector, "threshold_", 0.0))

            anomalous_count = int(np.sum(labels == 1))
            total_count = int(len(labels))
            risk_score = normalize_proportion(anomalous_count, total_count)
        except Exception as exc:
            logger.exception("PyOD security anomaly detection failed: %s", exc)
            return StructuredRiskAssessment(
                dimension=DimensionName.SECURITY,
                risk_score=None,
                metric_name="anomalous_request_rate",
                metric_value=None,
                baseline_value=self.contamination,
                status=AssessmentStatus.FAILED,
                timestamp=now,
                findings=[f"Security anomaly detection failed: {exc}"],
            )

        findings: list[str] = []
        if anomalous_count > 0:
            findings.append(
                f"PyOD ({self.algorithm.upper()}) flagged {anomalous_count}/{total_count} "
                f"anomalous request(s) ({risk_score:.2%})."
            )
        else:
            findings.append(
                f"No anomalous request patterns detected by PyOD ({self.algorithm.upper()})."
            )

        return StructuredRiskAssessment(
            dimension=DimensionName.SECURITY,
            risk_score=risk_score,
            metric_name="anomalous_request_rate",
            metric_value=risk_score,
            baseline_value=self.contamination,
            status=AssessmentStatus.COMPLETED,
            timestamp=now,
            evidence={
                "algorithm": self.algorithm,
                "anomalous_requests": anomalous_count,
                "total_monitored_requests": total_count,
                "threshold": round(effective_threshold, 6),
                "mean_anomaly_score": round(float(np.mean(raw_scores)), 6),
                "max_anomaly_score": round(float(np.max(raw_scores)), 6),
                "features_used": cols,
            },
            findings=findings,
            normalization_metadata={
                "formula": "anomalous_requests / total_monitored_requests",
                "contamination": self.contamination,
                "score_threshold": score_threshold,
            },
        )
