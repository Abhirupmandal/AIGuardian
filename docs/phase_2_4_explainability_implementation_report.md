# AI Guardian — Phase 2.4 Explainability & Risk Intelligence Implementation Report

**Branch:** `feat/phase-2-3-modelling-architecture`  
**Previous Architecture Commit:** `604d940eda19bce49fe5a701597679e04be95be6`  
**Scope:** Explainability & Risk Intelligence (`backend/app/explainability/`) — No Policy Engine, Governance Workflows, Audit Storage, or New Predictive Models Added

---

## 1. Implemented Components & Architecture Mapping

| Module | Architecture Role |
|---|---|
| `backend/app/explainability/buckets.py` | Disjoint 8-bucket taxonomy (`drift`, `performance`, `fairness`, `security`, `operational_health`, `cross_dimensional`, `overall_composite`, `data_reliability`) + temporal window parser (`300s`, `900s`, `1800s`, `latest`, `300s/1800s`) |
| `backend/app/explainability/contracts.py` | Strict Pydantic v2 schemas: `GlobalExplanation`, `GlobalFeatureImportance`, `LocalExplanation`, `ModelAttributionSection`, `MonitoringContextSection`, `DataReliabilitySection`, `FeatureAttribution` |
| `backend/app/explainability/explainers.py` | `ModelExplainer` protocol + `RuleExplainer`, `LinearExplainer`, `RandomForestSHAPExplainer`, `XGBoostSHAPExplainer`, `build_explainer` |
| `backend/app/explainability/narrative.py` | Deterministic, evidence-grounded, non-causal `build_narrative_summary` |
| `backend/app/explainability/evaluation.py` | `verify_local_fidelity`, `jaccard_at_k`, `compute_cross_seed_stability`, `measure_latency_ms` |
| `backend/tests/unit/test_explainability.py` | Comprehensive fidelity, determinism, missingness, bucket-disjointness, perturbation, and cross-seed stability tests |

---

## 2. Model-Specific Explanation Methods

1. **`RuleBaselinePredictor` → `RuleExplainer`:** Explains `risk_score` (`[0, 1]`, `base_value = 0.0`) via exact argmax decomposition across valid current-state scores.
2. **`LogisticRiskPredictor` → `LinearExplainer`:** Explains binary `log_odds` (`base_value = intercept`) using exact transformed features $z = \text{ImputedScaledAdapter.transform}(x)$ ($\phi_j = w_j z_j$), linked to `predict_scores()` via $\sigma(\cdot)$; `GlobalExplanation` also reports `coefficient_abs = |w_j|`.
3. **`RandomForestRiskPredictor` → `RandomForestSHAPExplainer`:** Uses `shap.TreeExplainer(..., data=X_train_bg, model_output="probability", feature_perturbation="interventional")` with deterministic `train`-only background (`max_background=100`).
4. **`XGBoostRiskPredictor` → `XGBoostSHAPExplainer`:** Uses `shap.TreeExplainer(..., model_output="raw", feature_perturbation="tree_path_dependent")` preserving native `NaN` default-split routing.

---

## 3. Fidelity, Cross-Seed Stability & Performance on `dataset_v3_96h_predictive_multiseed`

Evaluated on `dataset_v3_96h_predictive_multiseed` across seeds `[101, 202, 303]` (Ablation **D**, `test` split):

| Model Family | Output Space | Max Fidelity Error | Cross-Seed Jaccard@10 | Cross-Seed Spearman $\rho$ | Global Latency (200 rows) | Local Latency (1 row) | Top-3 Global Features (Seed 101) |
|---|---|---:|---:|---:|---:|---:|---|
| `rule_baseline` | `risk_score` | `0.00e+00` | `1.000` | `1.000` | `4.7 ms` | `1.74 ms` | `performance__score_latest`, `drift__score_latest`, `fairness__score_latest` |
| `logistic_regression` | `log_odds` | `0.00e+00` | `0.429` | `0.364` | `12.3 ms` | `3.63 ms` | `drift__std_900s`, `drift__roc_900s`, `performance__std_300s` |
| `random_forest` | `probability` | `1.27e-08` | **`0.717`** | **`0.801`** | `2960.8 ms` | `39.02 ms` | `cross__max_dim_score`, `overall__score_latest`, `cross__score_dispersion` |
| `xgboost` | `raw_margin` | `7.06e-08` | `0.278` | `0.168` | `28.4 ms` | `3.66 ms` | `overall__score_latest`, `cross__score_dispersion`, `cross__max_dim_score` |

---

## 4. Missing-Data Handling & Separation of Concerns

- `LocalExplanation` separates `model_attribution`, `monitoring_context`, and `data_reliability` (`data_quality_score`, `missing_dimensions`, `has_degraded_dimensions`, `missing_feature_count`).
- Unavailable raw values remain `raw_value=None, is_missing=True` (never `0.0`).
- For `LogisticRiskPredictor` and `RandomForestRiskPredictor`, `<feat>__is_missing` flag attributions are grouped into the disjoint `data_reliability` bucket; for `XGBoostRiskPredictor`, native `NaN` split attributions are preserved directly.
- Every `LocalExplanation` includes `attribution_disclaimer = "Feature attributions reflect statistical model association, not causal root cause."`

---

## 5. Verification Suite Results

| Check | Command | Result |
|---|---|---|
| Backend Lint | `.\.venv\Scripts\ruff.exe check app tests` | Passed (`All checks passed!`) |
| Backend Types | `.\.venv\Scripts\mypy.exe app` | Passed (`no issues found in 67 source files`) |
| Backend Tests | `.\.venv\Scripts\pytest.exe -v` | **61 passed in 26.42s** (includes 6 new `test_explainability.py` suites + live PostgreSQL 18 persistence & concurrency) |
| Frontend Types | `npm run typecheck` | Passed |
| Frontend Tests | `npm test` | Passed (`1 passed`) |
| Frontend Build | `npm run build` | Passed (`dist/` built) |

---

## 6. Known Limitations & Remaining Work

1. **Collinearity Across Rolling Windows:** Highly correlated rolling features (`mean_300s`, `mean_900s`, `mean_1800s`) split SHAP importance across collinear indicators, lowering cross-seed rank stability for Logistic Regression (`0.429`) and XGBoost (`0.278`) compared with Random Forest (`0.717`).
2. **Interventional RF SHAP Latency:** Computing global interventional TreeSHAP over `200` test rows with `100` background samples takes `~2.96s` (`39.02 ms` per single local explanation).
3. **Remaining Work (Future Phases):** API endpoint exposure (`GET /api/v1/snapshots/{id}/explain`), frontend explanation UI, and Phase 3 Policy Engine / Governance / Audit Evidence Storage.
