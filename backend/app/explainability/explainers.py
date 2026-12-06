"""Model-specific explainers for RuleBaseline, LogisticRegression, RandomForest, and XGBoost."""

import math
from datetime import datetime
from typing import Literal, Protocol

import numpy as np
import shap

from app.explainability.buckets import (
    ATTRIBUTION_BUCKETS,
    PRIMARY_DIMENSIONS,
    classify_feature_bucket,
    extract_temporal_window,
)
from app.explainability.contracts import (
    DataReliabilitySection,
    FeatureAttribution,
    GlobalExplanation,
    GlobalFeatureImportance,
    LocalExplanation,
    ModelAttributionSection,
    MonitoringContextSection,
)
from app.explainability.narrative import build_narrative_summary
from app.models_ml.base import RiskPredictor
from app.models_ml.predictors import (
    LogisticRiskPredictor,
    RandomForestRiskPredictor,
    RuleBaselinePredictor,
    XGBoostRiskPredictor,
)
from app.schemas.common import DimensionName
from app.schemas.snapshot import MetricSnapshotResponse

EXPLAINER_VERSION = "2.4.1"


def _direction(val: float) -> Literal["increases_risk", "decreases_risk", "neutral"]:
    if val > 1e-9:
        return "increases_risk"
    if val < -1e-9:
        return "decreases_risk"
    return "neutral"


def _clean_float(val: float) -> float | None:
    return None if math.isnan(val) or not math.isfinite(val) else float(val)


def _aggregate_buckets(
    feature_names: list[str], contributions: list[float]
) -> tuple[dict[str, float], dict[str, float]]:
    signed: dict[str, float] = {b: 0.0 for b in ATTRIBUTION_BUCKETS}
    abs_sum: dict[str, float] = {b: 0.0 for b in ATTRIBUTION_BUCKETS}
    for name, c in zip(feature_names, contributions, strict=True):
        b = classify_feature_bucket(name)
        signed[b] += c
        abs_sum[b] += abs(c)
    return signed, abs_sum


def _build_context_and_reliability(
    snapshot: MetricSnapshotResponse,
    raw_row: list[float],
    feature_names: list[str],
    bucket_abs: dict[str, float],
) -> tuple[MonitoringContextSection, DataReliabilitySection]:
    dim_scores: dict[str, float | None] = {}
    for d in PRIMARY_DIMENSIONS:
        summary = snapshot.dimension_scores.get(DimensionName(d))
        dim_scores[d] = summary.risk_score if summary is not None else None

    ranked_dims = sorted(
        ((d, bucket_abs.get(d, 0.0)) for d in PRIMARY_DIMENSIONS),
        key=lambda kv: kv[1],
        reverse=True,
    )
    primary = ranked_dims[0][0] if ranked_dims and ranked_dims[0][1] > 0.0 else None
    secondary = ranked_dims[1][0] if len(ranked_dims) > 1 and ranked_dims[1][1] > 0.0 else None

    elevated = [
        name
        for name, val in zip(feature_names[: len(raw_row)], raw_row, strict=True)
        if not math.isnan(val)
        and (("__score_latest" in name and val >= 0.25) or ("__slope_" in name and val > 0.01))
    ][:5]

    missing_count = sum(1 for v in raw_row if math.isnan(v))
    monitoring = MonitoringContextSection(
        primary_dimension=primary,
        secondary_dimension=secondary,
        active_dimension_scores=dim_scores,
        elevated_temporal_indicators=elevated,
    )
    reliability = DataReliabilitySection(
        data_quality_score=float(snapshot.data_quality_score),
        missing_dimensions=list(snapshot.missing_dimensions),
        has_degraded_dimensions=bool(snapshot.has_degraded_dimensions),
        missing_feature_count=missing_count,
    )
    return monitoring, reliability


def _assemble_global(
    model_family: str,
    ablation_id: str,
    output_space: Literal["risk_score", "log_odds", "probability", "raw_margin"],
    evaluation_split: str,
    feature_names: list[str],
    contrib_matrix: np.ndarray,
    top_k: int,
    coef_abs: list[float] | None = None,
) -> GlobalExplanation:
    n_samples = int(contrib_matrix.shape[0])
    mean_abs = np.mean(np.abs(contrib_matrix), axis=0)
    signed_mean = np.mean(contrib_matrix, axis=0)
    total_abs = float(np.sum(mean_abs))

    bucket_abs: dict[str, float] = {b: 0.0 for b in ATTRIBUTION_BUCKETS}
    bucket_signed: dict[str, float] = {b: 0.0 for b in ATTRIBUTION_BUCKETS}
    window_abs: dict[str, float] = {}

    all_items: list[GlobalFeatureImportance] = []
    for idx, name in enumerate(feature_names):
        b = classify_feature_bucket(name)
        w = extract_temporal_window(name)
        m_abs = float(mean_abs[idx])
        s_mean = float(signed_mean[idx])
        bucket_abs[b] += m_abs
        bucket_signed[b] += s_mean
        w_key = w or "point"
        window_abs[w_key] = window_abs.get(w_key, 0.0) + m_abs

        all_items.append(
            GlobalFeatureImportance(
                feature_name=name,
                bucket=b,
                temporal_window=w,
                mean_abs_contribution=m_abs,
                signed_mean_contribution=s_mean,
                importance_share=(m_abs / total_abs) if total_abs > 0.0 else 0.0,
                coefficient_abs=coef_abs[idx] if coef_abs is not None else None,
            )
        )

    all_items.sort(key=lambda item: item.mean_abs_contribution, reverse=True)
    return GlobalExplanation(
        explainer_version=EXPLAINER_VERSION,
        model_family=model_family,
        ablation_id=ablation_id,
        output_space=output_space,
        evaluation_split=evaluation_split,
        sample_count=n_samples,
        top_features=all_items[:top_k],
        bucket_abs_contributions=bucket_abs,
        bucket_signed_contributions=bucket_signed,
        window_abs_contributions=window_abs,
    )


def _assemble_local(
    model_family: str,
    ablation_id: str,
    output_space: Literal["risk_score", "log_odds", "probability", "raw_margin"],
    timestamp: datetime,
    alert_threshold: float,
    base_value: float,
    predicted_score: float,
    feature_names: list[str],
    raw_row: list[float],
    transformed_row: list[float],
    contributions: list[float],
    snapshot: MetricSnapshotResponse,
    top_k: int,
) -> LocalExplanation:
    raw_model_output = base_value + sum(contributions)
    bucket_signed, bucket_abs = _aggregate_buckets(feature_names, contributions)

    attrs: list[FeatureAttribution] = []
    for idx, name in enumerate(feature_names):
        raw_v = _clean_float(raw_row[idx]) if idx < len(raw_row) else None
        trans_v = _clean_float(transformed_row[idx])
        is_miss = raw_v is None or (name.endswith("__is_missing") and trans_v == 1.0)
        c = float(contributions[idx])
        attrs.append(
            FeatureAttribution(
                feature_name=name,
                bucket=classify_feature_bucket(name),
                temporal_window=extract_temporal_window(name),
                raw_value=raw_v,
                transformed_value=trans_v,
                is_missing=is_miss,
                contribution=c,
                direction=_direction(c),
            )
        )

    attrs.sort(key=lambda a: abs(a.contribution), reverse=True)
    is_alert = predicted_score >= alert_threshold

    model_attr = ModelAttributionSection(
        output_space=output_space,
        base_value=base_value,
        raw_model_output=raw_model_output,
        predicted_score=predicted_score,
        top_features=attrs[:top_k],
        bucket_signed_contributions=bucket_signed,
        bucket_abs_contributions=bucket_abs,
    )
    monitoring_ctx, reliability = _build_context_and_reliability(
        snapshot, raw_row, feature_names, bucket_abs
    )
    summary_text = build_narrative_summary(is_alert, model_attr, monitoring_ctx, reliability)

    return LocalExplanation(
        explainer_version=EXPLAINER_VERSION,
        model_family=model_family,
        ablation_id=ablation_id,
        timestamp=timestamp,
        alert_threshold=alert_threshold,
        is_alert=is_alert,
        model_attribution=model_attr,
        monitoring_context=monitoring_ctx,
        data_reliability=reliability,
        summary_text=summary_text,
    )


class ModelExplainer(Protocol):
    """Protocol for model-specific global and local explainers."""

    def explain_global(
        self,
        feature_names: list[str],
        transformed_rows: list[list[float]],
        ablation_id: str,
        evaluation_split: str,
        top_k: int = 10,
    ) -> GlobalExplanation: ...

    def explain_local(
        self,
        feature_names: list[str],
        raw_row: list[float],
        transformed_row: list[float],
        snapshot: MetricSnapshotResponse,
        ablation_id: str,
        alert_threshold: float,
        top_k: int = 10,
    ) -> LocalExplanation: ...


class RuleExplainer:
    """Exact argmax attribution for RuleBaselinePredictor."""

    def __init__(self, predictor: RuleBaselinePredictor) -> None:
        self.predictor = predictor

    def _contribs_for_row(self, row: list[float]) -> tuple[float, list[float]]:
        indices = (
            self.predictor.score_indices
            if self.predictor.score_indices is not None
            else list(range(min(6, len(row))))
        )
        contribs = [0.0] * len(row)
        best_idx: int | None = None
        best_val = -1.0
        for i in indices:
            if i < len(row) and not math.isnan(row[i]):
                clamped = max(0.0, min(1.0, row[i]))
                if clamped > best_val:
                    best_val = clamped
                    best_idx = i
        if best_idx is not None:
            contribs[best_idx] = best_val
            return best_val, contribs
        return 0.0, contribs

    def explain_global(
        self,
        feature_names: list[str],
        transformed_rows: list[list[float]],
        ablation_id: str,
        evaluation_split: str,
        top_k: int = 10,
    ) -> GlobalExplanation:
        matrix = np.array(
            [self._contribs_for_row(r)[1] for r in transformed_rows], dtype=np.float64
        )
        return _assemble_global(
            "rule_baseline",
            ablation_id,
            "risk_score",
            evaluation_split,
            feature_names,
            matrix,
            top_k,
        )

    def explain_local(
        self,
        feature_names: list[str],
        raw_row: list[float],
        transformed_row: list[float],
        snapshot: MetricSnapshotResponse,
        ablation_id: str,
        alert_threshold: float,
        top_k: int = 10,
    ) -> LocalExplanation:
        score, contribs = self._contribs_for_row(transformed_row)
        return _assemble_local(
            "rule_baseline",
            ablation_id,
            "risk_score",
            snapshot.snapshot_timestamp,
            alert_threshold,
            0.0,
            score,
            feature_names,
            raw_row,
            transformed_row,
            contribs,
            snapshot,
            top_k,
        )


class LinearExplainer:
    """Exact log-odds decomposition (w_j * z_j) on transformed features for LogisticRegression."""

    def __init__(self, predictor: LogisticRiskPredictor) -> None:
        if predictor._model is None:
            raise RuntimeError("LogisticRiskPredictor must be fit before explaining.")
        self.predictor = predictor
        self.weights = predictor._model.coef_[0].astype(np.float64)
        self.intercept = float(predictor._model.intercept_[0])

    def explain_global(
        self,
        feature_names: list[str],
        transformed_rows: list[list[float]],
        ablation_id: str,
        evaluation_split: str,
        top_k: int = 10,
    ) -> GlobalExplanation:
        arr = np.asarray(transformed_rows, dtype=np.float64)
        matrix = arr * self.weights[None, :]
        coef_abs = [float(abs(w)) for w in self.weights]
        return _assemble_global(
            "logistic_regression",
            ablation_id,
            "log_odds",
            evaluation_split,
            feature_names,
            matrix,
            top_k,
            coef_abs=coef_abs,
        )

    def explain_local(
        self,
        feature_names: list[str],
        raw_row: list[float],
        transformed_row: list[float],
        snapshot: MetricSnapshotResponse,
        ablation_id: str,
        alert_threshold: float,
        top_k: int = 10,
    ) -> LocalExplanation:
        arr = np.asarray(transformed_row, dtype=np.float64)
        contribs = [float(w * z) for w, z in zip(self.weights, arr, strict=True)]
        score = self.predictor.predict_scores([transformed_row])[0]
        return _assemble_local(
            "logistic_regression",
            ablation_id,
            "log_odds",
            snapshot.snapshot_timestamp,
            alert_threshold,
            self.intercept,
            score,
            feature_names,
            raw_row,
            transformed_row,
            contribs,
            snapshot,
            top_k,
        )


class RandomForestSHAPExplainer:
    """Interventional TreeSHAP explaining positive-class probability with train-only background."""

    def __init__(
        self,
        predictor: RandomForestRiskPredictor,
        train_background_rows: list[list[float]],
        seed: int = 42,
        max_background: int = 100,
    ) -> None:
        if predictor._model is None:
            raise RuntimeError("RandomForestRiskPredictor must be fit before explaining.")
        if not train_background_rows:
            raise ValueError("RandomForestSHAPExplainer requires non-empty train_background_rows.")
        self.predictor = predictor
        bg_arr = np.asarray(train_background_rows, dtype=np.float64)
        if bg_arr.shape[0] > max_background:
            rng = np.random.default_rng(seed)
            idx = np.sort(rng.choice(bg_arr.shape[0], size=max_background, replace=False))
            bg_arr = bg_arr[idx]
        self._explainer = shap.TreeExplainer(
            predictor._model,
            data=bg_arr,
            model_output="probability",
            feature_perturbation="interventional",
        )

    def _shap_pos_class(self, arr: np.ndarray) -> tuple[float, np.ndarray]:
        sv = self._explainer.shap_values(arr, check_additivity=True)
        ev = self._explainer.expected_value
        if isinstance(sv, list):
            pos_sv = np.asarray(sv[1], dtype=np.float64)
            base_v = float(ev[1])
        elif sv.ndim == 3:
            pos_sv = np.asarray(sv[:, :, 1], dtype=np.float64)
            base_v = float(ev[1])
        else:
            pos_sv = np.asarray(sv, dtype=np.float64)
            base_v = float(np.asarray(ev).ravel()[-1])
        return base_v, pos_sv

    def explain_global(
        self,
        feature_names: list[str],
        transformed_rows: list[list[float]],
        ablation_id: str,
        evaluation_split: str,
        top_k: int = 10,
    ) -> GlobalExplanation:
        arr = np.asarray(transformed_rows, dtype=np.float64)
        _, pos_sv = self._shap_pos_class(arr)
        return _assemble_global(
            "random_forest",
            ablation_id,
            "probability",
            evaluation_split,
            feature_names,
            pos_sv,
            top_k,
        )

    def explain_local(
        self,
        feature_names: list[str],
        raw_row: list[float],
        transformed_row: list[float],
        snapshot: MetricSnapshotResponse,
        ablation_id: str,
        alert_threshold: float,
        top_k: int = 10,
    ) -> LocalExplanation:
        arr = np.asarray([transformed_row], dtype=np.float64)
        base_v, pos_sv = self._shap_pos_class(arr)
        contribs = [float(v) for v in pos_sv[0]]
        score = self.predictor.predict_scores([transformed_row])[0]
        return _assemble_local(
            "random_forest",
            ablation_id,
            "probability",
            snapshot.snapshot_timestamp,
            alert_threshold,
            base_v,
            score,
            feature_names,
            raw_row,
            transformed_row,
            contribs,
            snapshot,
            top_k,
        )


class XGBoostSHAPExplainer:
    """TreeSHAP (tree_path_dependent) explaining raw log-odds margin with native NaN support."""

    def __init__(self, predictor: XGBoostRiskPredictor) -> None:
        if predictor._model is None:
            raise RuntimeError("XGBoostRiskPredictor must be fit before explaining.")
        self.predictor = predictor
        self._explainer = shap.TreeExplainer(
            predictor._model,
            model_output="raw",
            feature_perturbation="tree_path_dependent",
        )

    def _shap_raw(self, arr: np.ndarray) -> tuple[float, np.ndarray]:
        sv = np.asarray(self._explainer.shap_values(arr, check_additivity=True), dtype=np.float64)
        ev = float(np.asarray(self._explainer.expected_value).ravel()[0])
        return ev, sv

    def explain_global(
        self,
        feature_names: list[str],
        transformed_rows: list[list[float]],
        ablation_id: str,
        evaluation_split: str,
        top_k: int = 10,
    ) -> GlobalExplanation:
        arr = np.asarray(transformed_rows, dtype=np.float64)
        _, sv = self._shap_raw(arr)
        return _assemble_global(
            "xgboost", ablation_id, "raw_margin", evaluation_split, feature_names, sv, top_k
        )

    def explain_local(
        self,
        feature_names: list[str],
        raw_row: list[float],
        transformed_row: list[float],
        snapshot: MetricSnapshotResponse,
        ablation_id: str,
        alert_threshold: float,
        top_k: int = 10,
    ) -> LocalExplanation:
        arr = np.asarray([transformed_row], dtype=np.float64)
        base_v, sv = self._shap_raw(arr)
        contribs = [float(v) for v in sv[0]]
        score = self.predictor.predict_scores([transformed_row])[0]
        return _assemble_local(
            "xgboost",
            ablation_id,
            "raw_margin",
            snapshot.snapshot_timestamp,
            alert_threshold,
            base_v,
            score,
            feature_names,
            raw_row,
            transformed_row,
            contribs,
            snapshot,
            top_k,
        )


def build_explainer(
    predictor: RiskPredictor,
    train_background_rows: list[list[float]] | None = None,
    seed: int = 42,
) -> ModelExplainer:
    """Factory returning the appropriate ModelExplainer for a trained RiskPredictor."""
    if isinstance(predictor, RuleBaselinePredictor):
        return RuleExplainer(predictor)
    if isinstance(predictor, LogisticRiskPredictor):
        return LinearExplainer(predictor)
    if isinstance(predictor, RandomForestRiskPredictor):
        if not train_background_rows:
            raise ValueError("RandomForestSHAPExplainer requires train_background_rows.")
        return RandomForestSHAPExplainer(predictor, train_background_rows, seed=seed)
    if isinstance(predictor, XGBoostRiskPredictor):
        return XGBoostSHAPExplainer(predictor)
    raise ValueError(f"Unsupported predictor type: {type(predictor).__name__}")
