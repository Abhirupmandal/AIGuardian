"""Deterministic, evidence-grounded, non-causal narrative builder."""

from app.explainability.contracts import (
    DataReliabilitySection,
    ModelAttributionSection,
    MonitoringContextSection,
)


def build_narrative_summary(
    is_alert: bool,
    model_attr: ModelAttributionSection,
    monitoring_ctx: MonitoringContextSection,
    reliability: DataReliabilitySection,
) -> str:
    """Build a deterministic, non-causal risk summary strictly from observed sections."""
    status_label = "Elevated risk alert" if is_alert else "Normal risk level"
    score_pct = f"{model_attr.predicted_score:.1%}"

    parts: list[str] = [f"{status_label} (predicted score {score_pct})."]

    if monitoring_ctx.primary_dimension:
        dim_label = monitoring_ctx.primary_dimension.replace("_", " ")
        if monitoring_ctx.secondary_dimension:
            sec_label = monitoring_ctx.secondary_dimension.replace("_", " ")
            parts.append(f"Primary associated dimension: {dim_label}; secondary: {sec_label}.")
        else:
            parts.append(f"Primary associated dimension: {dim_label}.")

    positive_feats = [f for f in model_attr.top_features if f.direction == "increases_risk"]
    if positive_feats:
        top_names = ", ".join(f.feature_name for f in positive_feats[:2])
        parts.append(f"Top risk-increasing features: {top_names}.")

    if reliability.missing_dimensions or reliability.data_quality_score < 0.60:
        parts.append(
            f"Data reliability note: quality={reliability.data_quality_score:.2f}, "
            f"missing_dimensions={reliability.missing_dimensions}."
        )

    return " ".join(parts)
