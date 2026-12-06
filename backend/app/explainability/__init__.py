"""Explainability and Risk Intelligence layer (Phase 2.4)."""

from app.explainability.buckets import (
    ATTRIBUTION_BUCKETS,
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
from app.explainability.evaluation import (
    compute_cross_seed_stability,
    jaccard_at_k,
    measure_latency_ms,
    verify_local_fidelity,
)
from app.explainability.explainers import (
    LinearExplainer,
    ModelExplainer,
    RandomForestSHAPExplainer,
    RuleExplainer,
    XGBoostSHAPExplainer,
    build_explainer,
)

__all__ = [
    "ATTRIBUTION_BUCKETS",
    "DataReliabilitySection",
    "FeatureAttribution",
    "GlobalExplanation",
    "GlobalFeatureImportance",
    "LinearExplainer",
    "LocalExplanation",
    "ModelAttributionSection",
    "ModelExplainer",
    "MonitoringContextSection",
    "RandomForestSHAPExplainer",
    "RuleExplainer",
    "XGBoostSHAPExplainer",
    "build_explainer",
    "classify_feature_bucket",
    "compute_cross_seed_stability",
    "extract_temporal_window",
    "jaccard_at_k",
    "measure_latency_ms",
    "verify_local_fidelity",
]
