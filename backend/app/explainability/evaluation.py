"""Explanation fidelity, cross-seed rank stability, and latency evaluation utilities."""

import math
import time
from collections.abc import Callable

from scipy.stats import spearmanr

from app.explainability.contracts import GlobalExplanation, LocalExplanation
from app.models_ml.base import RiskPredictor


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def verify_local_fidelity(
    local_exp: LocalExplanation,
    predictor: RiskPredictor,
    transformed_row: list[float],
    all_contributions: list[float] | None = None,
    tol: float = 1e-4,
) -> tuple[bool, float]:
    """Verify exact output-space additivity and link consistency with predict_scores()."""
    attr = local_exp.model_attribution
    if all_contributions is not None:
        reconstructed = attr.base_value + sum(all_contributions)
        additivity_err = abs(reconstructed - attr.raw_model_output)
        if additivity_err > tol:
            return False, additivity_err

    if attr.output_space in ("risk_score", "probability"):
        linked_score = attr.raw_model_output
    else:
        linked_score = _sigmoid(attr.raw_model_output)

    reported = predictor.predict_scores([transformed_row])[0]
    link_err = abs(linked_score - reported)
    return link_err <= tol, link_err


def jaccard_at_k(names_a: list[str], names_b: list[str], k: int = 10) -> float:
    """Compute Jaccard similarity of top-k feature sets."""
    set_a = set(names_a[:k])
    set_b = set(names_b[:k])
    if not set_a and not set_b:
        return 1.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union)


def compute_cross_seed_stability(
    explanations: list[GlobalExplanation], top_k: int = 10
) -> dict[str, float]:
    """Compute mean pairwise Jaccard@k and Spearman rank correlation across seeds."""
    if len(explanations) < 2:
        return {"mean_jaccard_at_k": 1.0, "mean_spearman_rho": 1.0}

    jaccards: list[float] = []
    spearmans: list[float] = []

    for i in range(len(explanations)):
        for j in range(i + 1, len(explanations)):
            ea, eb = explanations[i], explanations[j]
            names_a = [f.feature_name for f in ea.top_features]
            names_b = [f.feature_name for f in eb.top_features]
            jaccards.append(jaccard_at_k(names_a, names_b, k=top_k))

            # Align over union of top features by importance rank
            union_names = sorted(set(names_a) | set(names_b))
            map_a = {f.feature_name: f.mean_abs_contribution for f in ea.top_features}
            map_b = {f.feature_name: f.mean_abs_contribution for f in eb.top_features}
            vec_a = [map_a.get(n, 0.0) for n in union_names]
            vec_b = [map_b.get(n, 0.0) for n in union_names]
            if len(union_names) >= 2:
                rho = float(spearmanr(vec_a, vec_b).statistic)
                spearmans.append(0.0 if math.isnan(rho) else rho)

    return {
        "mean_jaccard_at_k": round(sum(jaccards) / len(jaccards), 4),
        "mean_spearman_rho": round(sum(spearmans) / len(spearmans), 4) if spearmans else 1.0,
    }


def measure_latency_ms[T](fn: Callable[[], T]) -> tuple[T, float]:
    """Execute callable and return (result, elapsed_milliseconds)."""
    t0 = time.perf_counter()
    res = fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return res, round(elapsed_ms, 3)
