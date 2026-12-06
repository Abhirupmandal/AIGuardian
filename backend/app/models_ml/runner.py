"""Training, validation-only tuning, untouched test evaluation, and ablation runner."""

import uuid
from datetime import timedelta
from pathlib import Path
from statistics import fmean
from typing import Any

from pydantic import BaseModel

from app.engines.base import EngineContext, build_default_registry, score_to_severity
from app.features.extractor import FeatureExtractor, FeatureMatrix
from app.features.scaler import ImputedScaledAdapter, NativeNaNAdapter
from app.models_ml.ablations import AblationId, select_ablation_features
from app.models_ml.base import ModelArtifactMetadata, RiskPredictor, save_model_artifact
from app.models_ml.evaluator import (
    EvaluationMetrics,
    build_early_prediction_targets,
    evaluate_predictions,
)
from app.models_ml.predictors import (
    LogisticRiskPredictor,
    RandomForestRiskPredictor,
    RuleBaselinePredictor,
    XGBoostRiskPredictor,
)
from app.schemas.common import DimensionName, EngineStatus
from app.schemas.snapshot import DimensionScoreSummary, MetricSnapshotResponse
from app.schemas.telemetry import TelemetryIngestItem
from app.services.quality_scorer import assess_telemetry_quality
from app.synthetic_lab.benchmarks import (
    DEFAULT_BENCHMARK_SEEDS,
    build_96h_multiseed_benchmark,
    build_96h_predictive_multiseed_benchmark,
)
from app.synthetic_lab.dataset_builder import SplitDatasets

THRESHOLDS: tuple[float, ...] = tuple(round(0.10 + 0.05 * i, 2) for i in range(17))


class SeedExperimentResult(BaseModel):
    seed: int
    model_family: str
    ablation_id: AblationId
    best_hyperparameters: dict[str, Any]
    selected_threshold: float
    val_metrics: EvaluationMetrics
    test_metrics: EvaluationMetrics


def events_to_snapshots(
    events: list[TelemetryIngestItem],
    evaluation_window_seconds: int = 600,
) -> list[MetricSnapshotResponse]:
    """Convert a split's chronological telemetry into causal MetricSnapshotResponses."""
    registry = build_default_registry()
    engines = registry.all_engines()
    snapshots: list[MetricSnapshotResponse] = []
    window_delta = timedelta(seconds=evaluation_window_seconds)

    raw_cache = [ev.metrics.model_dump(mode="json") for ev in events]
    qa_cache = [assess_telemetry_quality(ev, reference_now=ev.timestamp) for ev in events]

    start_idx = 0
    for idx, ev in enumerate(events):
        t = ev.timestamp
        cutoff = t - window_delta
        while start_idx < idx and events[start_idx].timestamp <= cutoff:
            start_idx += 1

        window_raw = raw_cache[start_idx : idx + 1]
        ctx = EngineContext(
            system_id=str(ev.system_id),
            baseline_config={},
            thresholds_config={},
            raw_events=window_raw,
        )

        dim_scores: dict[DimensionName, DimensionScoreSummary] = {}
        missing_dims: list[str] = []
        has_degraded = False
        weighted_sum = 0.0
        weight_total = 0.0

        for engine in engines:
            res = engine.evaluate(ctx)
            if res.status != EngineStatus.OK:
                has_degraded = True
            if res.status == EngineStatus.INSUFFICIENT_DATA:
                missing_dims.append(res.dimension.value)
            if res.risk_score is not None:
                weighted_sum += res.risk_score * 0.20
                weight_total += 0.20
            dim_scores[res.dimension] = DimensionScoreSummary(
                risk_score=res.risk_score,
                severity=res.severity,
                status=res.status,
                indicator_coverage=res.indicator_coverage,
                confidence=res.confidence,
                engine_version=res.engine_version,
            )

        overall = round(weighted_sum / weight_total, 4) if weight_total > 0 else None
        avg_q = round(fmean(qa.data_quality_score for qa in qa_cache[start_idx : idx + 1]), 4)

        snapshots.append(
            MetricSnapshotResponse(
                id=uuid.uuid4(),
                system_id=ev.system_id,
                schema_version="1.3.0",
                calculation_version="1.3.0",
                snapshot_timestamp=t,
                window_start=cutoff,
                window_end=t,
                sample_count=len(window_raw),
                overall_risk_score=overall,
                risk_level=score_to_severity(overall),
                data_quality_score=avg_q,
                has_degraded_dimensions=has_degraded,
                missing_dimensions=missing_dims,
                dimension_weights={d.value: 0.20 for d in DimensionName},
                dimension_scores=dim_scores,
                dimension_details={},
                measurement_availability={},
                normalization_metadata={},
                data_quality_summary={},
                source_event_ids=[],
                engine_versions={e.dimension.value: e.version for e in engines},
            )
        )
    return snapshots


def _candidate_configs(model_family: str) -> list[dict[str, Any]]:
    if model_family == "rule_baseline":
        return [{}]
    if model_family == "logistic_regression":
        return [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
    if model_family == "random_forest":
        return [
            {"n_estimators": 100, "max_depth": d, "min_samples_leaf": m}
            for d in (6, 10)
            for m in (2, 5)
        ]
    if model_family == "xgboost":
        return [
            {"n_estimators": 100, "max_depth": d, "learning_rate": lr}
            for d in (3, 5)
            for lr in (0.05, 0.1)
        ]
    raise ValueError(f"Unknown model_family: {model_family}")


def _build_predictor(model_family: str, params: dict[str, Any]) -> RiskPredictor:
    if model_family == "rule_baseline":
        return RuleBaselinePredictor()
    if model_family == "logistic_regression":
        return LogisticRiskPredictor(**params)
    if model_family == "random_forest":
        return RandomForestRiskPredictor(**params)
    if model_family == "xgboost":
        return XGBoostRiskPredictor(**params)
    raise ValueError(f"Unknown model_family: {model_family}")


def run_single_experiment(
    model_family: str,
    ablation_id: AblationId,
    seed: int,
    train_mat_full: FeatureMatrix,
    val_mat_full: FeatureMatrix,
    test_mat_full: FeatureMatrix,
    y_train: list[int],
    y_val: list[int],
    y_test: list[int],
    val_labels: list[Any],
    test_labels: list[Any],
    horizon_seconds: int = 300,
    artifact_dir: Path | None = None,
    manifest_sha256: str | None = None,
) -> SeedExperimentResult:
    """Train on train, tune hyperparameters + threshold on val only, evaluate once on test."""
    tr_ab = select_ablation_features(train_mat_full, ablation_id)
    va_ab = select_ablation_features(val_mat_full, ablation_id)
    te_ab = select_ablation_features(test_mat_full, ablation_id)

    if model_family in ("rule_baseline", "xgboost"):
        adapter: NativeNaNAdapter | ImputedScaledAdapter = NativeNaNAdapter(
            supports_native_nan=True
        )
    elif model_family == "random_forest":
        adapter = ImputedScaledAdapter(scale_unbounded=False)
    else:
        adapter = ImputedScaledAdapter(scale_unbounded=True)

    tr_proc = adapter.fit_transform(tr_ab)
    va_proc = adapter.transform(va_ab)
    te_proc = adapter.transform(te_ab)

    best_score_key = (-1.0, -1.0)
    best_predictor: RiskPredictor | None = None
    best_params: dict[str, Any] = {}
    best_threshold = 0.50
    best_val_metrics: EvaluationMetrics | None = None

    for params in _candidate_configs(model_family):
        predictor = _build_predictor(model_family, params).fit(tr_proc.rows, y_train, seed)
        val_scores = predictor.predict_scores(va_proc.rows)
        for theta in THRESHOLDS:
            vm = evaluate_predictions(
                va_proc.timestamps,
                y_val,
                val_scores,
                val_labels,
                threshold=theta,
                horizon_seconds=horizon_seconds,
            )
            key = (vm.f1, vm.pr_auc)
            if key > best_score_key:
                best_score_key = key
                best_predictor = predictor
                best_params = params
                best_threshold = theta
                best_val_metrics = vm

    assert best_predictor is not None and best_val_metrics is not None

    test_scores = best_predictor.predict_scores(te_proc.rows)
    test_metrics = evaluate_predictions(
        te_proc.timestamps,
        y_test,
        test_scores,
        test_labels,
        threshold=best_threshold,
        horizon_seconds=horizon_seconds,
    )

    if artifact_dir is not None:
        save_model_artifact(
            best_predictor,
            ModelArtifactMetadata(
                model_family=model_family,
                ablation_id=ablation_id.value,
                seed=seed,
                hyperparameters=best_params,
                alert_threshold=best_threshold,
                feature_names=tr_proc.feature_names,
                manifest_sha256=manifest_sha256,
            ),
            artifact_dir,
        )

    return SeedExperimentResult(
        seed=seed,
        model_family=model_family,
        ablation_id=ablation_id,
        best_hyperparameters=best_params,
        selected_threshold=best_threshold,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
    )


def _run_suite_on_benchmarks(
    benchmarks: dict[int, SplitDatasets],
    seeds: tuple[int, ...],
    models: tuple[str, ...],
    ablations: tuple[AblationId, ...],
    horizon_seconds: int,
) -> list[SeedExperimentResult]:
    extractor = FeatureExtractor()
    results: list[SeedExperimentResult] = []

    for seed in seeds:
        ds = benchmarks[seed]
        tr_snaps = events_to_snapshots(ds.train_events)
        va_snaps = events_to_snapshots(ds.val_events)
        te_snaps = events_to_snapshots(ds.test_events)

        tr_mat = extractor.extract(tr_snaps)
        va_mat = extractor.extract(va_snaps)
        te_mat = extractor.extract(te_snaps)

        y_tr = build_early_prediction_targets(ds.train_labels, horizon_seconds=horizon_seconds)
        y_va = build_early_prediction_targets(ds.val_labels, horizon_seconds=horizon_seconds)
        y_te = build_early_prediction_targets(ds.test_labels, horizon_seconds=horizon_seconds)

        for ab in ablations:
            for model_family in models:
                if model_family == "rule_baseline" and ab != AblationId.A:
                    continue
                res = run_single_experiment(
                    model_family=model_family,
                    ablation_id=ab,
                    seed=seed,
                    train_mat_full=tr_mat,
                    val_mat_full=va_mat,
                    test_mat_full=te_mat,
                    y_train=y_tr,
                    y_val=y_va,
                    y_test=y_te,
                    val_labels=ds.val_labels,
                    test_labels=ds.test_labels,
                    horizon_seconds=horizon_seconds,
                )
                results.append(res)
    return results


def run_benchmark_suite(
    seeds: tuple[int, ...] = DEFAULT_BENCHMARK_SEEDS,
    models: tuple[str, ...] = ("rule_baseline", "logistic_regression", "random_forest", "xgboost"),
    ablations: tuple[AblationId, ...] = (AblationId.A, AblationId.B, AblationId.C, AblationId.D),
    horizon_seconds: int = 300,
) -> list[SeedExperimentResult]:
    """Execute multi-seed, multi-model, multi-ablation benchmark on dataset_v2_96h_multiseed."""
    benchmarks = build_96h_multiseed_benchmark(seeds=seeds)
    return _run_suite_on_benchmarks(benchmarks, seeds, models, ablations, horizon_seconds)


def run_predictive_benchmark_suite(
    seeds: tuple[int, ...] = DEFAULT_BENCHMARK_SEEDS,
    models: tuple[str, ...] = ("rule_baseline", "logistic_regression", "random_forest", "xgboost"),
    ablations: tuple[AblationId, ...] = (AblationId.A, AblationId.B, AblationId.C, AblationId.D),
    horizon_seconds: int = 300,
) -> list[SeedExperimentResult]:
    """Execute benchmark on dataset_v3_96h_predictive_multiseed (with 5m/10m/15m precursors)."""
    benchmarks = build_96h_predictive_multiseed_benchmark(seeds=seeds)
    return _run_suite_on_benchmarks(benchmarks, seeds, models, ablations, horizon_seconds)
