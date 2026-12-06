"""Predictive risk modelling, feature ablation, and evaluation harness (Phase 2.3)."""

from app.models_ml.ablations import AblationId, select_ablation_features
from app.models_ml.base import (
    ModelArtifactMetadata,
    RiskPredictor,
    load_model_artifact,
    save_model_artifact,
)
from app.models_ml.evaluator import (
    AlertEpisode,
    EvaluationMetrics,
    build_early_prediction_targets,
    coalesce_alert_episodes,
    compute_pr_auc,
    evaluate_predictions,
)
from app.models_ml.predictors import (
    LogisticRiskPredictor,
    RandomForestRiskPredictor,
    RuleBaselinePredictor,
    XGBoostRiskPredictor,
)

__all__ = [
    "AblationId",
    "AlertEpisode",
    "EvaluationMetrics",
    "LogisticRiskPredictor",
    "ModelArtifactMetadata",
    "RandomForestRiskPredictor",
    "RiskPredictor",
    "RuleBaselinePredictor",
    "XGBoostRiskPredictor",
    "build_early_prediction_targets",
    "coalesce_alert_episodes",
    "compute_pr_auc",
    "evaluate_predictions",
    "load_model_artifact",
    "save_model_artifact",
    "select_ablation_features",
]
