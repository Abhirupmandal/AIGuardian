# AI Guardian — Phase 2.4 Explainability & Risk Intelligence Architecture (Refined)

**Branch:** `feat/phase-2-3-modelling-architecture`  
**Previous Commit:** `5493935485d5a88b878b452270f4af267b170e07`  
**Implementation Status:** Architecture Refinement Only (No code, models, or datasets modified)

---

## 1. Existing Architecture Assessment & Reuse

Phase 2.4 integrates directly with existing Phase 2.2 and 2.3 contracts:
- **`RiskPredictor` & `ModelArtifactMetadata` (`app/models_ml/base.py`):** Supplies `model_family`, `supports_native_nan`, `alert_threshold`, `feature_names`, `ablation_id`, and `seed`.
- **Feature & Preprocessing Pipeline (`app/features/`):** `FeatureExtractor` (`146` causal features), `NativeNaNAdapter`, and `ImputedScaledAdapter` (`292` transformed features including `<feature>__is_missing` flags and `StandardScaler` scaling).
- **Snapshot Context (`MetricSnapshotResponse`):** Supplies `data_quality_score`, `missing_dimensions`, `has_degraded_dimensions`, and `dimension_scores`.

---

## 2. Explainability Architecture (`app/explainability/`)

```mermaid
flowchart LR
    ART["Trained Model + Metadata + Exact PreprocessingAdapter"] --> REG["ExplainerRegistry (by model_family)"]
    X["Causal Features z(t) = Adapter.transform(x(t))"] --> REG
    SNAP["MetricSnapshot Context (Monitoring & Quality)"] --> LOC["LocalExplanation"]
    REG -->|"Global"| GLOB["GlobalExplanation (Top-k, Disjoint Buckets, Seed Stability)"]
    REG -->|"Local"| ATTR["ModelAttribution (Output Space + Exact Additivity)"]
    ATTR --> LOC
    LOC --> NAR["Deterministic NarrativeBuilder (Non-Causal Summary)"]
```

---

## 3. Model-Specific Method Selection & Output Spaces

| `model_family` | Method | Exact Output Space Explained | Link to Reported `predict_scores` | Missing-Value Attribution |
|---|---|---|---|---|
| `rule_baseline` | **Argmax / Margin Decomposition** | Risk score $\hat{s}(x) = \max_d s_d \in [0, 1]$ (`base_value = 0.0`) | Identity ($\hat{s}(x) = \text{predict\_scores}(x)$) | Missing dimensions (`NaN`) are excluded from `max`; reported in `data_reliability`. |
| `logistic_regression` | **Exact Linear Log-Odds Attribution** | Binary log-odds $g(z) = b + \sum_j w_j z_j$ (`base_value = b`) | $\hat{p} = \sigma(g(z)) = \frac{1}{1 + e^{-g(z)}}$ | Computed strictly on transformed $z$ (after median imputation, `__is_missing` flags, and `StandardScaler`). |
| `random_forest` | **TreeSHAP (`interventional`)** | Positive-class probability $\hat{p} \in [0, 1]$ (`model_output="probability"`) | Identity ($\phi_0 + \sum_j \phi_j = \hat{p}$) | Uses deterministic `train`-only background ($N=100$); `<feat>__is_missing` flags receive explicit SHAP values. |
| `xgboost` | **TreeSHAP (`tree_path_dependent`)** | Raw log-odds margin $g(x)$ (`model_output="raw"`) | $\hat{p} = \sigma(g(x)) = \frac{1}{1 + e^{-g(x)}}$ | Native `NaN` default-split routing preserved without artificial background imputation. |

### 3.1 Logistic Regression Attribution Clarification
- **Exact Transformed Representation:** Linear contributions **must** be computed on $z = \text{ImputedScaledAdapter.transform}(x)$ (never on raw untransformed $x$), because `LogisticRegression` weights $w_j$ are learned on median-imputed, missing-flagged, and standardized features.
- **Log-Odds vs. Probability:** For binary classification (`predict_proba[:, 1]`), $\phi_j^{\text{logit}}(z) = w_j z_j$ is exact and additive in **log-odds space**:
  $$g(z) = b + \sum_{j=1}^{D} w_j z_j, \qquad \hat{p}(z) = \sigma(g(z))$$
  Log-odds contributions are never misrepresented as additive probability deltas.

---

## 4. Global Feature Importance & Cross-Model Comparison

- **Logistic Regression:** Report both **standardized coefficient magnitude** $|w_j|$ (sensitivity per 1 SD in transformed space) and **mean absolute log-odds contribution** $\frac{1}{N}\sum_{i=1}^N |w_j z_{ij}|$ on the evaluation set.
- **Tree Models (`random_forest`, `xgboost`):** Report both **mean absolute SHAP** $\frac{1}{N}\sum_{i=1}^N |\phi_{ij}|$ (magnitude importance) and **signed mean SHAP** $\frac{1}{N}\sum_{i=1}^N \phi_{ij}$ (net directional bias).
- **Consistent Evaluation Population:** All cross-model, cross-seed (`[101, 202, 303]`), and cross-ablation (`A/B/C/D`) comparisons are computed on the exact same held-out evaluation population (e.g., `test` or `val`, explicitly declared in `GlobalExplanation.evaluation_split`), using normalized importance shares $|\phi_j| / \sum_k |\phi_k|$ alongside Spearman $\rho$ and Jaccard@10 rank stability.

---

## 5. Formal Dimension-Level Aggregation Policy (Zero Double-Counting)

Every feature $j$ in `feature_names` maps to **exactly one** of 8 disjoint attribution buckets (guaranteeing $\sum_{B} \text{signed}(B) = \sum_j \phi_j$ and $\sum_{B} \text{abs}(B) = \sum_j |\phi_j|$):
1. `drift` (all `drift__*` features excluding `drift__*__is_missing` and `drift__coverage_latest`)
2. `performance` (`performance__*` excluding `__is_missing` and `coverage_latest`)
3. `fairness` (`fairness__*` excluding `__is_missing` and `coverage_latest`)
4. `security` (`security__*` excluding `__is_missing` and `coverage_latest`)
5. `operational_health` (`operational_health__*` excluding `__is_missing` and `coverage_latest`)
6. `cross_dimensional` (`cross__*` interaction features — reported separately so interaction credit is never arbitrarily split or double-counted across dimensions)
7. `overall_composite` (`overall__score_latest`)
8. `data_reliability` (`quality__*`, all `<dim>__coverage_latest`, and all `*__is_missing` indicator flags)

Both **signed sum** ($\sum_{j \in B} \phi_j$) and **absolute sum** ($\sum_{j \in B} |\phi_j|$) are preserved separately for every bucket $B$.

---

## 6. Local Explanation Contract (Separated Attribution, Context & Reliability)

```python
class FeatureAttribution(BaseModel):
    feature_name: str
    bucket: str                      # One of the 8 disjoint buckets
    temporal_window: str | None      # e.g., "300s", "900s", "1800s", or None
    raw_value: float | None          # Raw untransformed value (None if NaN)
    transformed_value: float | None  # Exact value fed to model (None if NaN-native)
    is_missing: bool
    contribution: float              # Signed contribution in model's explained output_space
    direction: Literal["increases_risk", "decreases_risk", "neutral"]

class ModelAttributionSection(BaseModel):
    output_space: Literal["risk_score", "log_odds", "probability", "raw_margin"]
    base_value: float
    raw_model_output: float          # base_value + sum(all feature contributions)
    predicted_score: float           # Reported predict_scores() output in [0, 1]
    top_features: list[FeatureAttribution]
    bucket_signed_contributions: dict[str, float]
    bucket_abs_contributions: dict[str, float]

class MonitoringContextSection(BaseModel):
    primary_dimension: str | None
    secondary_dimension: str | None
    active_dimension_scores: dict[str, float | None]
    elevated_temporal_indicators: list[str]

class DataReliabilitySection(BaseModel):
    data_quality_score: float
    missing_dimensions: list[str]
    has_degraded_dimensions: bool
    missing_feature_count: int

class LocalExplanation(BaseModel):
    schema_version: str = "2.4.1"
    explainer_version: str
    model_family: str
    ablation_id: str
    timestamp: datetime
    alert_threshold: float
    is_alert: bool
    model_attribution: ModelAttributionSection
    monitoring_context: MonitoringContextSection
    data_reliability: DataReliabilitySection
    summary_text: str
    attribution_disclaimer: str = (
        "Feature attributions reflect statistical model association, not causal root cause."
    )
```

- **Strict Separation:** `data_reliability` never presents missing telemetry as a model attribution unless a `*__is_missing` or `quality__*` feature genuinely appears in `model_attribution`.
- **`NarrativeBuilder`:** Generates deterministic, evidence-grounded text strictly from `model_attribution`, `monitoring_context`, and `data_reliability`, never claiming causal relationships.

---

## 7. Fidelity & Perturbation Testing Refinement

1. **Exact Output-Space Additivity Fidelity:**
   - Verify $|\text{base\_value} + \sum_{j=1}^D \phi_j - \text{raw\_model\_output}| < 10^{-5}$ across all 4 model families, and verify the deterministic link ($\sigma(\cdot)$ or identity) matches `predict_scores(x)` within $10^{-5}$.
2. **Domain-Valid Perturbation Testing (No Universal Monotonicity Assumption):**
   - Do **not** assume every feature is universally monotonic with risk (e.g., `volatility_ratio`, `score_dispersion`, `quality__*`, or non-linear tree splits may be non-monotonic).
   - **Targeted Directional Checks:** Only impose directional expectations where domain-justified (e.g., simultaneously raising all current-state risk scores `drift__score_latest`, `performance__score_latest`, etc. from `0.05` to `0.90` must increase `rule_baseline` score).
   - **Sensitivity Checks:** For ML models (`logistic_regression`, `random_forest`, `xgboost`), verify that perturbing the top-$k$ attributed features produces a non-zero prediction shift correlated with attribution magnitude, without enforcing false universal monotonicity on individual features.

---

## 8. Data Integrity Safeguards & Next Steps

- Explanations use the exact serialized `RiskPredictor`, `PreprocessingAdapter`, and `feature_names` from `ModelArtifactMetadata`.
- `RandomForest` `TreeSHAP` background (`100` samples) is sampled deterministically **only from `train`**.
- Zero `GroundTruthLabel` or future timestamps enter explanations.
- **Ready for Implementation Approval:** Upon approval, Milestone 2.4.1 will add `shap` to `backend/pyproject.toml` and implement `backend/app/explainability/` + comprehensive fidelity, stability, and perturbation tests.
