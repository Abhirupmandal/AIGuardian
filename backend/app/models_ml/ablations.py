"""Controlled feature ablation configurations (A: 6, B: 66, C: 61, D: 146)."""

from enum import StrEnum

from app.features.extractor import FeatureMatrix


class AblationId(StrEnum):
    A = "A"  # Current-state only (6)
    B = "B"  # Current-state + rolling stats (66)
    C = "C"  # Current-state + temporal changes + trends (61)
    D = "D"  # Complete temporal representation (146)


def _is_current_state(name: str) -> bool:
    return name.endswith("__score_latest") and not name.startswith("quality__")


def _is_rolling(name: str) -> bool:
    return (
        any(tok in name for tok in ("__mean_", "__max_", "__min_", "__std_"))
        and not name.startswith("quality__")
        and not name.startswith("cross__")
    )


def _is_change_or_trend(name: str) -> bool:
    return (
        any(
            tok in name
            for tok in ("__diff_1", "__rel_change_1", "__roc_", "__slope_", "__trend_dir_")
        )
        and not name.startswith("quality__")
        and not name.startswith("cross__")
    )


def select_ablation_features(matrix: FeatureMatrix, ablation_id: AblationId) -> FeatureMatrix:
    """Deterministically slice FeatureMatrix columns for the given ablation configuration."""
    if ablation_id == AblationId.D:
        return FeatureMatrix(
            timestamps=list(matrix.timestamps),
            feature_names=list(matrix.feature_names),
            rows=[list(r) for r in matrix.rows],
        )

    keep_indices: list[int] = []
    keep_names: list[str] = []

    for idx, name in enumerate(matrix.feature_names):
        include = False
        if ablation_id == AblationId.A:
            include = _is_current_state(name)
        elif ablation_id == AblationId.B:
            include = _is_current_state(name) or _is_rolling(name)
        elif ablation_id == AblationId.C:
            include = _is_current_state(name) or _is_change_or_trend(name)
        if include:
            keep_indices.append(idx)
            keep_names.append(name)

    return FeatureMatrix(
        timestamps=list(matrix.timestamps),
        feature_names=keep_names,
        rows=[[row[i] for i in keep_indices] for row in matrix.rows],
    )
