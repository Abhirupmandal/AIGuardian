"""Formal normalization rules and outlier clipping utilities."""

from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizationRule:
    """Documents input range, unit, transformation formula, and outlier bounds."""

    indicator: str
    unit: str
    input_range: str
    formula: str
    outlier_upper_bound: float | None = None


def clip_outliers(
    values: list[float],
    lower: float | None = None,
    upper: float | None = None,
) -> tuple[list[float], int]:
    """Winsorize extreme values to [lower, upper] and return (clipped_values, clipped_count)."""
    if not values:
        return [], 0

    clipped: list[float] = []
    count = 0
    for v in values:
        new_v = v
        if lower is not None and new_v < lower:
            new_v = lower
        if upper is not None and new_v > upper:
            new_v = upper
        if new_v != v:
            count += 1
        clipped.append(new_v)
    return clipped, count
