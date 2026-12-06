# AI Guardian — Phase 2.4 Explainability & Risk Intelligence Architecture

**Branch:** `feat/phase-2-3-modelling-architecture`  
**Base Commit:** `8286ce21ac1c15910d6f3b185ba82eaef94ed248`  
**Implementation Status:** Architecture Proposal Only (No code or models modified)

---

## 1. Existing Architecture Assessment & Reuse

Phase 2.4 integrates directly with existing Phase 2.2 and 2.3 contracts without duplicating abstractions:
- **`RiskPredictor` & `ModelArtifactMetadata` (`app/models_ml/base.py`):** Provides `model_family`, `supports_native_nan`, `alert_threshold`, `feature_names`, `ablation_id`, and `seed`.
- **Feature Pipeline (`app/features/`):** `FeatureExtractor` (`146` deterministic features with `<dim>__<family>_<window>` naming), `NativeNaNAdapter`, and `ImputedScaledAdapter` (`292` features including `<feature>__is_missing`).
- **Snapshot Context (`MetricSnapshotResponse`):** Supplies `data_quality_score`, `missing_dimensions`, `has_degraded_dimensions`, and `dimension_scores`.

---

## 2. Explainability Architecture (`app/explainability/`)

```mermaid
flowchart LR
    ART["Trained Model + Metadata + Adapter"] --> REG["ExplainerRegistry (by model_family)"]
    X["Preprocessed Causal Features x(t)"] --> REG
    SNAP["MetricSnapshot Context (Quality & Missingness)"] --> REG
    REG -->|"Global"| GLOB["GlobalExplanation (Top-k, Dim Rollup, Seed Stability)"]
    REG -->|"Local"| LOC["LocalExplanation (Score, Attributions, Reliability Caveats)"]
    LOC --> NAR["Deterministic NarrativeBuilder (Non-Causal Summary)"]
```

- **`Explainer` Protocol:** Defines `explain_global(...) -> GlobalExplanation` and `explain_local(...) -> LocalExplanation`.
- **`ExplainerRegistry`:** Dispatches to the exact model-appropriate explainer.
- **`NarrativeBuilder`:** Maps structured `DimensionAttribution` and `FeatureAttribution` objects into deterministic, non-causal human-readable summaries.

---

## 3. Model-Specific Method Selection

| `model_family` | Selected Method | Why Appropriate | Missing-Value Handling |
|---|---|---|---|
| `rule_baseline` | **Exact Argmax / Margin Decomposition** | No ML weights; attribution is simply which current-state dimension (`drift`, `performance`, etc.) produced `max(valid_scores)` and its margin above `alert_threshold`. Zero SHAP needed. | Reports `NaN` dimensions as unavailable (`0` contribution, listed in caveats). |
| `logistic_regression` | **Exact Linear Log-Odds Attribution** | Exact additive decomposition $\phi_j(x) = w_j \cdot x_j$ in standardized space (plus intercept $\phi_0 = b$); global importance = $|w_j|$. Exact, deterministic, $O(d)$. | Aggregates `<feat>__is_missing` weight contributions under `data_reliability`. |
| `random_forest` | **TreeSHAP (`shap.TreeExplainer`)** | Exact polynomial-time Shapley values over tree ensembles (`tree_path_dependent`); global importance = mean $|\text{SHAP}|$. | Attributions for `<feat>__is_missing` surfaced explicitly as missingness signals. |
| `xgboost` | **TreeSHAP (`shap.TreeExplainer`)** | Native compatibility with `XGBClassifier` and `NativeNaNAdapter` default-direction splits without forcing imputation. | Native `NaN` split attributions preserved and flagged in `is_missing` field. |

---

## 4. Global & Local Explanation Design

### 4.1 Global Explanation (`GlobalExplanation`)
- **Top-$k$ Features:** Ranked by mean $|\phi_j|$ (or $|w_j|$ for Logistic Regression).
- **Dimension & Temporal Rollup:** Aggregates $|\phi_j|$ across the 5 primary dimensions (`drift`, `performance`, `fairness`, `security`, `operational_health`), `cross`, and `quality`, and across window families (`latest`, `300s`, `900s`, `1800s`).
- **Cross-Seed Stability:** Computes pairwise **Spearman rank correlation ($\rho$)** and **Jaccard@10** of top-10 feature sets across seeds `[101, 202, 303]`, plus comparison across ablations `A/B/C/D`.

### 4.2 Local Explanation (`LocalExplanation`)
- Identifies: `predicted_score`, `alert_threshold`, `is_alert`, `risk_level`, top-$k$ `FeatureAttribution`s (`feature_name`, `dimension`, `temporal_window`, `raw_value`, `contribution`, `direction`: `"increases_risk" | "decreases_risk"`), `DimensionAttribution` summary, and `ReliabilityContext` (`data_quality_score`, `missing_dimensions`, `has_degraded_dimensions`).
- **Non-Causality Guardrail:** Every `LocalExplanation` carries an explicit `attribution_disclaimer` stating that feature attributions measure statistical model contribution, not causal root cause.

---

## 5. Structured Explanation Contract (Frontend-Ready)

```python
class FeatureAttribution(BaseModel):
    feature_name: str
    dimension: str
    temporal_window: str | None
    raw_value: float | None          # None if NaN
    is_missing: bool
    contribution: float              # Signed contribution in model margin/score space
    direction: Literal["increases_risk", "decreases_risk", "neutral"]

class LocalExplanation(BaseModel):
    schema_version: str = "2.4.0"
    explainer_version: str
    model_family: str
    ablation_id: str
    timestamp: datetime
    predicted_score: float
    alert_threshold: float
    is_alert: bool
    primary_dimension: str | None
    secondary_dimension: str | None
    top_features: list[FeatureAttribution]
    dimension_contributions: dict[str, float]
    data_quality_score: float
    missing_dimensions: list[str]
    summary_text: str
    attribution_disclaimer: str = (
        "Feature attributions reflect model association, not causal root cause."
    )
```

---

## 6. Data Integrity & Evaluation Methodology

### 6.1 Integrity Safeguards
- Explanations use the **exact** serialized `RiskPredictor`, `PreprocessingAdapter`, and `feature_names` from `ModelArtifactMetadata`.
- Any background reference data required by `TreeExplainer` is sampled **exclusively from `train`**, never `val` or `test`.
- Zero `GroundTruthLabel` or future timestamps enter explanation inputs.
- Missing values (`NaN`) are surfaced as `raw_value=None, is_missing=True`.

### 6.2 Explanation Quality Evaluation
1. **Local Additivity / Fidelity:** Verify $|\phi_0 + \sum_j \phi_j(x) - f(x)| < 10^{-5}$ for linear and TreeSHAP explainers.
2. **Cross-Seed Stability:** Report Spearman $\rho$ and Jaccard@10 across seeds `[101, 202, 303]`.
3. **Perturbation Sensitivity:** Perturbing top positive-attributed risk indicators upward must increase predicted score (`monotonicity_pass_rate`).
4. **Computational Overhead:** Measure median/p95 latency (ms) per local and global explanation.

---

## 7. Integration Points, Testing Strategy & Limitations

- **Integration Points:** Connects to `models_ml/runner.py` (post-evaluation explanation export), future `GET /api/v1/snapshots/{id}/explain`, and React dashboard dimension cards.
- **Testing Strategy:** Unit tests for exact linear/rule additivity, TreeSHAP fidelity, deterministic output under fixed seeds, `NaN` representation (`raw_value=None`), `train`-only background isolation, and perturbation sensitivity.
- **Limitations:** TreeSHAP attributions for correlated rolling windows (`mean_300s` vs `mean_900s`) split credit across collinear features; explanations describe model behaviour on synthetic/monitored distributions, not physical system causality.

---

## 8. Proposed Implementation Milestones (Upon Approval)

1. **Milestone 2.4.1:** Add `shap` dependency, implement `Explainer` protocol, `RuleExplainer`, `LinearExplainer`, `TreeSHAPExplainer`, and `LocalExplanation` / `GlobalExplanation` schemas.
2. **Milestone 2.4.2:** Implement `NarrativeBuilder`, cross-seed stability evaluator, fidelity/perturbation tests, and benchmark explanation report on `dataset_v3_96h_predictive_multiseed`.
