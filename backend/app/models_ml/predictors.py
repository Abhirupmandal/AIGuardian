"""Four risk predictor implementations: RuleBaseline, LogisticRegression, RandomForest, XGBoost."""

import math

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier


class RuleBaselinePredictor:
    """Deterministic rule baseline producing continuous [0.0, 1.0] risk scores."""

    model_family = "rule_baseline"
    supports_native_nan = True

    def __init__(self, score_indices: list[int] | None = None) -> None:
        self.score_indices = score_indices

    def fit(self, X: list[list[float]], y: list[int], seed: int) -> "RuleBaselinePredictor":
        # Default score_indices to first 6 current-state columns
        if self.score_indices is None and X:
            self.score_indices = list(range(min(6, len(X[0]))))
        return self

    def predict_scores(self, X: list[list[float]]) -> list[float]:
        scores: list[float] = []
        for row in X:
            indices = (
                self.score_indices
                if self.score_indices is not None
                else list(range(min(6, len(row))))
            )
            valid = [row[i] for i in indices if i < len(row) and not math.isnan(row[i])]
            if not valid:
                scores.append(0.0)
            else:
                scores.append(max(0.0, min(1.0, max(valid))))
        return scores


class LogisticRiskPredictor:
    """L2-regularized Logistic Regression with balanced class weights."""

    model_family = "logistic_regression"
    supports_native_nan = False

    def __init__(self, C: float = 1.0, max_iter: int = 1000) -> None:
        self.C = C
        self.max_iter = max_iter
        self._model: LogisticRegression | None = None

    def fit(self, X: list[list[float]], y: list[int], seed: int) -> "LogisticRiskPredictor":
        arr_x = np.asarray(X, dtype=np.float64)
        arr_y = np.asarray(y, dtype=np.int64)
        if np.isnan(arr_x).any():
            raise ValueError("LogisticRiskPredictor requires imputed input without NaNs.")
        self._model = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=self.max_iter,
            random_state=seed,
        )
        self._model.fit(arr_x, arr_y)
        return self

    def predict_scores(self, X: list[list[float]]) -> list[float]:
        if self._model is None:
            raise RuntimeError("LogisticRiskPredictor must be fit before predict_scores.")
        arr_x = np.asarray(X, dtype=np.float64)
        probs = self._model.predict_proba(arr_x)[:, 1]
        return [float(p) for p in probs]


class RandomForestRiskPredictor:
    """Random Forest classifier with balanced subsample weights."""

    model_family = "random_forest"
    supports_native_nan = False

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = 10,
        min_samples_leaf: int = 2,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self._model: RandomForestClassifier | None = None

    def fit(self, X: list[list[float]], y: list[int], seed: int) -> "RandomForestRiskPredictor":
        arr_x = np.asarray(X, dtype=np.float64)
        arr_y = np.asarray(y, dtype=np.int64)
        if np.isnan(arr_x).any():
            raise ValueError("RandomForestRiskPredictor requires imputed input without NaNs.")
        self._model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        )
        self._model.fit(arr_x, arr_y)
        return self

    def predict_scores(self, X: list[list[float]]) -> list[float]:
        if self._model is None:
            raise RuntimeError("RandomForestRiskPredictor must be fit before predict_scores.")
        arr_x = np.asarray(X, dtype=np.float64)
        probs = self._model.predict_proba(arr_x)[:, 1]
        return [float(p) for p in probs]


class XGBoostRiskPredictor:
    """XGBoost classifier with native NaN split routing and train-computed class weighting."""

    model_family = "xgboost"
    supports_native_nan = True

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 3,
        learning_rate: float = 0.05,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self._model: XGBClassifier | None = None

    def fit(self, X: list[list[float]], y: list[int], seed: int) -> "XGBoostRiskPredictor":
        arr_x = np.asarray(X, dtype=np.float64)
        arr_y = np.asarray(y, dtype=np.int64)
        n_pos = int(arr_y.sum())
        n_neg = int(len(arr_y) - n_pos)
        scale_pos = float(n_neg / max(n_pos, 1))

        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        self._model.fit(arr_x, arr_y)
        return self

    def predict_scores(self, X: list[list[float]]) -> list[float]:
        if self._model is None:
            raise RuntimeError("XGBoostRiskPredictor must be fit before predict_scores.")
        arr_x = np.asarray(X, dtype=np.float64)
        probs = self._model.predict_proba(arr_x)[:, 1]
        return [float(p) for p in probs]
