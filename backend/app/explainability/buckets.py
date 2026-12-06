"""Disjoint 8-bucket feature-to-dimension taxonomy and temporal-window parser."""

from typing import Final

ATTRIBUTION_BUCKETS: Final[tuple[str, ...]] = (
    "drift",
    "performance",
    "fairness",
    "security",
    "operational_health",
    "cross_dimensional",
    "overall_composite",
    "data_reliability",
)

PRIMARY_DIMENSIONS: Final[tuple[str, ...]] = (
    "drift",
    "performance",
    "fairness",
    "security",
    "operational_health",
)


def classify_feature_bucket(feature_name: str) -> str:
    """Assign every feature to exactly one of the 8 disjoint attribution buckets."""
    if (
        feature_name.endswith("__is_missing")
        or feature_name.startswith("quality__")
        or feature_name.endswith("__coverage_latest")
    ):
        return "data_reliability"
    if feature_name.startswith("cross__"):
        return "cross_dimensional"
    if feature_name.startswith("overall__"):
        return "overall_composite"
    for dim in PRIMARY_DIMENSIONS:
        if feature_name.startswith(f"{dim}__"):
            return dim
    raise ValueError(f"Unrecognized feature bucket for '{feature_name}'.")


def extract_temporal_window(feature_name: str) -> str | None:
    """Extract temporal window tag ('300s', '900s', '1800s', 'latest', or None)."""
    base = feature_name.removesuffix("__is_missing")
    for w in ("300s", "900s", "1800s"):
        if base.endswith(f"_{w}"):
            return w
    if base.endswith("_latest"):
        return "latest"
    if "__diff_1" in base or "__rel_change_1" in base:
        return "1800s"
    if "__volatility_ratio" in base:
        return "300s/1800s"
    return None
