"""Model-specific preprocessing adapters (Native-NaN and Train-Only Imputed+Scaled)."""

import math
from dataclasses import dataclass
from statistics import fmean, median
from typing import Protocol

from app.features.extractor import FeatureMatrix

SCALED_FEATURE_TOKENS: tuple[str, ...] = (
    "__std_",
    "__diff_1",
    "__rel_change_1",
    "__roc_",
    "__slope_",
    "__volatility_ratio",
)


class PreprocessingAdapter(Protocol):
    """Protocol for train-only fit and split-isolated transform."""

    def fit(self, matrix: FeatureMatrix) -> "PreprocessingAdapter": ...

    def transform(self, matrix: FeatureMatrix) -> FeatureMatrix: ...

    def fit_transform(self, matrix: FeatureMatrix) -> FeatureMatrix: ...


@dataclass
class NativeNaNAdapter:
    """Preserves NaN values without imputation or scaling for NaN-native tree estimators."""

    supports_native_nan: bool = True

    def fit(self, matrix: FeatureMatrix) -> "NativeNaNAdapter":
        if not self.supports_native_nan:
            raise ValueError(
                "NativeNaNAdapter requires an estimator with supports_native_nan=True."
            )
        return self

    def transform(self, matrix: FeatureMatrix) -> FeatureMatrix:
        if not self.supports_native_nan:
            raise ValueError(
                "NativeNaNAdapter requires an estimator with supports_native_nan=True."
            )
        return FeatureMatrix(
            timestamps=list(matrix.timestamps),
            feature_names=list(matrix.feature_names),
            rows=[list(row) for row in matrix.rows],
        )

    def fit_transform(self, matrix: FeatureMatrix) -> FeatureMatrix:
        return self.fit(matrix).transform(matrix)


class ImputedScaledAdapter:
    """Median imputation + missingness indicator flags + StandardScaler fit on train only."""

    def __init__(self, scale_unbounded: bool = True) -> None:
        self.scale_unbounded = scale_unbounded
        self._fitted: bool = False
        self._base_names: list[str] = []
        self._medians: list[float] = []
        self._means: list[float] = []
        self._stds: list[float] = []
        self._scale_mask: list[bool] = []

    def fit(self, matrix: FeatureMatrix) -> "ImputedScaledAdapter":
        if not matrix.rows:
            raise ValueError("Cannot fit ImputedScaledAdapter on an empty FeatureMatrix.")

        num_cols = len(matrix.feature_names)
        self._base_names = list(matrix.feature_names)
        self._medians = []
        self._means = []
        self._stds = []
        self._scale_mask = [
            self.scale_unbounded and any(tok in name for tok in SCALED_FEATURE_TOKENS)
            for name in self._base_names
        ]

        for col_idx in range(num_cols):
            valid = [row[col_idx] for row in matrix.rows if not math.isnan(row[col_idx])]
            med = float(median(valid)) if valid else 0.0
            self._medians.append(med)

            imputed_col = [med if math.isnan(row[col_idx]) else row[col_idx] for row in matrix.rows]
            mean_v = fmean(imputed_col)
            var_v = sum((v - mean_v) ** 2 for v in imputed_col) / max(len(imputed_col), 1)
            std_v = math.sqrt(max(0.0, var_v))
            self._means.append(mean_v)
            self._stds.append(std_v if std_v >= 1e-12 else 1.0)

        self._fitted = True
        return self

    def transform(self, matrix: FeatureMatrix) -> FeatureMatrix:
        if not self._fitted:
            raise RuntimeError(
                "ImputedScaledAdapter must be fit on training data before transform."
            )
        if matrix.feature_names != self._base_names:
            raise ValueError("Feature names in transform() do not match fitted training schema.")

        out_names = list(self._base_names) + [f"{name}__is_missing" for name in self._base_names]
        out_rows: list[list[float]] = []

        for row in matrix.rows:
            values: list[float] = []
            missing_flags: list[float] = []
            for col_idx, raw_val in enumerate(row):
                is_miss = math.isnan(raw_val)
                missing_flags.append(1.0 if is_miss else 0.0)
                val = self._medians[col_idx] if is_miss else raw_val
                if self._scale_mask[col_idx]:
                    val = (val - self._means[col_idx]) / self._stds[col_idx]
                values.append(val)
            out_rows.append(values + missing_flags)

        return FeatureMatrix(
            timestamps=list(matrix.timestamps),
            feature_names=out_names,
            rows=out_rows,
        )

    def fit_transform(self, matrix: FeatureMatrix) -> FeatureMatrix:
        return self.fit(matrix).transform(matrix)
