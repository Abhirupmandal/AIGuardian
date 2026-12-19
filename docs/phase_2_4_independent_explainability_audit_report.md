# Phase 2.4 — Independent Explainability Integrity and Stability Audit Report

**Audit Date:** 2026-12-06  
**Audited Commit:** `721804acdf2c65ec87120041b7de2489d226b137` (`feat: implement Phase 2.4 explainability and risk intelligence layer`)  
**Branch:** `feat/phase-2-3-modelling-architecture`  
**Audit Scope:** `backend/app/explainability/`, `backend/tests/unit/test_explainability.py`, `phase_2_4_explainability_implementation_report.md`, and cross-seed verification on `dataset_v3_96h_predictive_multiseed` (seeds `101`, `202`, `303`, Ablation `D` for ML models, Ablation `A` for `rule_baseline`).

---

## Executive Conclusion

**Conclusion: `APPROVED`**

The Phase 2.4 Explainability & Risk Intelligence implementation faithfully satisfies the approved architecture, preserves all historical datasets and predictive modelling contracts, achieves exact or machine-precision local fidelity across `rule_baseline`, `logistic_regression`, `xgboost`, and `119/120` `random_forest` evaluations, enforces complete 8-bucket attribution reconciliation, produces deterministic non-causal narratives with explicit missing-data handling, and passes all 61 backend tests (including live PostgreSQL 18 integration tests), `ruff`, `mypy`, and frontend verification suites.

Two non-blocking technical observations are documented below for transparency:
1. **Random Forest `float32`/`float64` boundary (`1/120` rows):** One boundary sample (`seed=303, idx=15`) exhibited exact SHAP additivity (`add_err = 0.0`) but a `0.01` (`1/100` trees) `link_err` against `predict_scores()`, caused by scikit-learn casting inputs to `float32` inside `predict_proba` while `shap.TreeExplainer` evaluates `float64`.
2. **`compute_cross_seed_stability` top-k union Spearman artifact:** Because `compute_cross_seed_stability()` aligns only `top_k=10` lists and zero-fills non-top-10 entries, `Jaccard@10 < 1.0` induces artificially depressed/negative Spearman correlations (e.g., `-0.259` for Logistic Regression on `test` vs **`0.881`** across the full 292-feature vector).

---

## 1. Repository Verification

| Check | Result |
|---|---|
| Branch | `feat/phase-2-3-modelling-architecture` |
| HEAD Commit | `721804acdf2c65ec87120041b7de2489d226b137` |
| Working Tree (pre-audit) | Clean |
| Commit Diff Scope | 10 files (`1217 insertions`, `3 deletions`): `backend/app/explainability/*`, `backend/tests/unit/test_explainability.py`, `backend/pyproject.toml`, `phase_2_4_explainability_implementation_report.md`, and formatting-only wrap in `backend/app/synthetic_lab/scenarios.py` |
| Historical Models & Benchmarks | Unmodified (`dataset_v1_24h`, `dataset_v2_96h_multiseed`, `dataset_v3_96h_predictive_multiseed`, and `models_ml` untouched) |

---

## 2. Model-Specific Fidelity Audit

Evaluated independently across `n = 120` test rows (`40` diverse rows per seed × `3` seeds: `101`, `202`, `303`, covering normal operation, elevated risk, and cold-start/NaN rows) on `dataset_v3_96h_predictive_multiseed`:

| Model Family | Ablation | Output Space | $n$ | Max Abs Error | Mean Abs Error | Median Abs Error | Notes |
|---|---|---|---|---|---|---|---|
| `rule_baseline` | A | `risk_score` | 120 | `0.000e+00` | `0.000e+00` | `0.000e+00` | Exact max-dimension decomposition & margin |
| `logistic_regression` | D | `log_odds` | 120 | `1.665e-16` | `6.708e-18` | `0.000e+00` | Exact $\text{intercept} + \sum w_j z_j$ on `ImputedScaledAdapter` |
| `random_forest` | D | `probability` | 120 | `1.000e-02` | `8.951e-05` | `1.104e-08` | Interventional TreeSHAP (`max_background=100` from `train`); 119/120 rows $\le 10^{-7}$ |
| `xgboost` | D | `log_odds` | 120 | `6.521e-08` | `1.648e-08` | `9.260e-09` | `tree_path_dependent` TreeSHAP; $\sigma(\text{raw})$ vs `predict_scores()` max error `6.521e-08` |

### Detailed Verification
- **Rule Baseline (`RuleExplainer`):** Verified exact decomposition of `max(dimension_scores)`, selected risk dimension, margin calculation, and zero-error reconstruction (`0.000e+00`).
- **Logistic Regression (`LinearExplainer`):** Verified log-odds attribution using the exact imputed + `StandardScaler`-transformed vector $z$ consumed by `LogisticRegression`, with `raw_model_output` in `log_odds` and `predicted_score = sigmoid(raw_model_output)` in `[0, 1]`.
- **Random Forest (`RandomForestSHAPExplainer`):** Verified `feature_perturbation="interventional"`, `model_output="probability"`, `check_additivity=True`, and train-only background subsampling (`max_background=100`). On `seed=303, idx=15`, `add_err = 0.000000e+00` (`base_value=0.180332`, `raw_model_output=0.113640`), while `predict_scores()` returned `0.123640` (`diff = 9.999997e-03 = 1/100` trees) due to scikit-learn `float32` threshold casting vs `shap` `float64` evaluation.
- **XGBoost (`XGBoostSHAPExplainer`):** Verified native `NaN` preservation via `NativeNaNAdapter`, `tree_path_dependent` TreeSHAP in `log_odds` (`raw`), and sigmoid link consistency (`max_err = 6.521e-08`).

---

## 3. Cross-Seed Stability Investigation (Seeds `101`, `202`, `303`, Ablation `D`)

We audited both `compute_cross_seed_stability(top_k=10)` on the `test` split and full-vector Spearman rank correlation across all features (`292` dims for LR/RF; `146` dims for XGBoost):

| Model Family | `Jaccard@10` (`test`) | `compute_cross_seed_stability` Spearman (`top_k=10` union) | Full-Vector Spearman (all dims) | Pairwise Full-Vector Spearman |
|---|---|---|---|---|
| `logistic_regression` | `0.239` | `-0.259` | **`0.881`** | `[0.860, 0.821, 0.960]` |
| `random_forest` | `0.538` | `0.746` | **`0.967`** | `[0.965, 0.962, 0.974]` |
| `xgboost` | `0.250` | `0.200` | **`0.444`** | `[0.473, 0.480, 0.379]` |

### Root Causes of Ranking Variation
1. **Methodology Artifact in `compute_cross_seed_stability()`:** `evaluation.py` builds the Spearman comparison over `union(top_10_A, top_10_B)` and assigns `0.0` to any feature absent from a seed's top-10 list. When `Jaccard@10` is low (`0.239`–`0.250`), features sitting just outside top-10 in one seed are clamped to `0.0`, producing artificially negative (`-0.259`) or deflated (`0.200`) Spearman values compared to the full-vector correlations (`0.881` and `0.444`).
2. **Logistic Regression (`C` selection + collinearity):**
   - Seed `101` selected weak L2 regularization (`C=10.0`), producing larger weights led by `quality__score_latest` (`5.8846`), `quality__mean_900s` (`4.1270`), `drift__std_900s` (`3.8266`), `drift__roc_900s` (`3.6192`).
   - Seeds `202` and `303` selected stronger regularization, yielding smaller weights led by `drift__std_300s` (`0.9489` / `0.4261`), `drift__std_900s` (`0.9159` / `0.4228`), `fairness__std_300s`, `drift__std_1800s`, and `drift__slope_1800s`.
   - Across all 292 features, global weight ordering remains strongly correlated (`0.881`).
3. **Random Forest (high stability):**
   - Top 6 features are consistent across all three seeds: `cross__max_dim_score`, `overall__score_latest`, `cross__score_dispersion`, `cross__dims_above_med`, `cross__dims_above_high`, and `drift__score_latest` (full-vector Spearman `0.967`).
4. **XGBoost (greedy collinear tree-split substitution):**
   - Top 3 features are identical across all three seeds: `overall__score_latest`, `cross__max_dim_score`, and `cross__score_dispersion`.
   - Ranks 4–10 rotate across collinear temporal summaries (`drift__range_900s`, `operational_health__min_1800s`, `drift__slope_1800s`, `performance__min_1800s`, `drift__mean_900s`, `security__mean_1800s`, `operational_health__slope_1800s`), yielding full-vector Spearman `0.444`.

---

## 4. Attribution Aggregation Audit (8 Disjoint Buckets)

Verified across all `120` test explanations per model (`480` total):
- **Unmapped features:** `0` across all `146` raw and `292` imputed+indicator features; every feature maps uniquely to one of the 8 `ATTRIBUTION_BUCKETS` (`drift`, `performance`, `fairness`, `security`, `operational_health`, `cross_dimensional`, `overall_composite`, `data_reliability`).
- **Signed bucket reconciliation** ($\max |\sum_b \text{signed}_b - (\text{raw\_model\_output} - \text{base\_value})|$):
  - `rule_baseline`: `0.000e+00`
  - `logistic_regression`: `5.684e-14`
  - `random_forest`: `2.220e-16`
  - `xgboost`: `0.000e+00`
- **Absolute bucket reconciliation** ($\max |\sum_b \text{abs}_b - \sum_j |\phi_j||$):
  - `rule_baseline`: `0.000e+00`
  - `logistic_regression`: `5.684e-14`
  - `random_forest`: `2.220e-16`
  - `xgboost`: `0.000e+00`

---

## 5. Missing-Data and Narrative Integrity Audit

- **Native NaN vs Imputed + `__is_missing`:**
  - In XGBoost (`NativeNaNAdapter`), cold-start missing features preserve `raw_value=None` (`idx=0`, `missing_feature_count=82`, e.g., `('drift__slope_1800s', -0.9744, None)`).
  - In Random Forest (`ImputedScaledAdapter`), missing dimensions are flagged via `is_missing=True`, `raw_value=None`, and `__is_missing` indicators (verified on `test_explainability._build_fixture_data()` `idx=3`: `data_quality_score=0.55`, `missing_dimensions=['drift']`, `missing_feature_count=3`, `('drift__score_latest', None, -0.028)`).
- **Determinism & Non-Causality:** Calling `explain_local` repeatedly on identical inputs yields bit-identical `summary_text` and `model_attribution`. `attribution_disclaimer` explicitly states: `"Feature attributions reflect statistical model association, not causal root cause."`

### Representative Actual Outputs (Seed `101`, XGBoost unless noted)
1. **Normal Operation (`idx=2`, `2026-12-04T10:12:00Z`, `overall=0.053`, `quality=1.000`):**  
   - `predicted_score=0.0348`, `is_alert=False`  
   - Narrative: `Normal risk level (predicted score 3.5%). Primary associated dimension: drift; secondary: operational health. Top risk-increasing features: operational_health__diff_1, security__roc_900s.`
2. **Elevated Risk / Precursor-Incident (`idx=506`, `2026-12-04T18:36:00Z`, `overall=0.353`, `quality=1.000`):**  
   - `predicted_score=0.9961`, `is_alert=True`  
   - Narrative: `Elevated risk alert (predicted score 99.6%). Primary associated dimension: performance; secondary: operational health. Top risk-increasing features: overall__score_latest, cross__max_dim_score.`
3. **Incomplete Telemetry (Cold-Start NaNs, `idx=0`, `2026-12-04T10:10:00Z`, `missing_feature_count=82`):**  
   - `predicted_score=0.0323`, `is_alert=False`  
   - Narrative: `Normal risk level (predicted score 3.2%). Primary associated dimension: drift; secondary: operational health. Top risk-increasing features: operational_health__diff_1, fairness__diff_1.`
4. **Degraded Dimension Fixture (`test_explainability._build_fixture_data()`, `idx=3`, RF):**  
   - `data_quality_score=0.55`, `has_degraded_dimensions=True`, `missing_dimensions=['drift']`, `missing_feature_count=3`  
   - Narrative: `Normal risk level (predicted score 13.3%). Primary associated dimension: drift; secondary: performance. Data reliability note: quality=0.55, missing_dimensions=['drift'].`

---

## 6. Performance Audit (Seed `101`, 40 Warmed-Up Local Calls)

| Model Family | Init (ms) | Global Explain (ms) | Local P50 (ms) | Local P95 (ms) | Local Mean (ms) |
|---|---|---|---|---|---|
| `rule_baseline` | `0.01` | `5.43` | `0.198` | `0.266` | `0.211` |
| `logistic_regression` | `0.07` | `32.57` | `4.988` | `5.189` | `5.010` |
| `random_forest` | `119.84` | `14649.14` | `39.454` | `62.630` | `46.201` |
| `xgboost` | `37.22` | `344.18` | `5.359` | `5.834` | `5.432` |

### Random Forest Background-Size Scaling (`seed=101`, 20 warmed-up local calls)
- `bg=25`: `init=15.26ms`, `local_p50=25.374ms`, `local_p95=27.033ms`
- `bg=50`: `init=16.39ms`, `local_p50=28.222ms`, `local_p95=31.560ms`
- `bg=100`: `init=17.89ms`, `local_p50=33.829ms`, `local_p95=41.169ms`
- `bg=200`: `init=21.64ms`, `local_p50=34.056ms`, `local_p95=41.915ms`

Local explanation latency for all four models is well within interactive API budgets (`<= 62.6 ms` P95 for RF, `<= 5.8 ms` P95 for LR/XGB). Global explanation for RF (`14.65 s` over the full test split) should remain an offline/batch operation.

---

## 7. Regression & Verification Suite Results

All checks were executed cleanly at HEAD `721804acdf2c65ec87120041b7de2489d226b137`:

| Suite | Command | Outcome |
|---|---|---|
| Backend Lint | `ruff check app tests` | `All checks passed!` |
| Backend Typecheck | `mypy app` | `Success: no issues found in 67 source files` |
| Backend Tests + PostgreSQL 18 | `pytest -v` | `61 passed in 39.46s` |
| Frontend Typecheck | `npm run typecheck` | Passed (`tsc --noEmit`) |
| Frontend Unit Tests | `npm test` | `1 passed` (`App.test.tsx`) |
| Frontend Production Build | `npm run build` | Passed (`vite build`, 1577 modules) |

---

## 8. Recommendations (Non-Blocking for Phase 2.5)

1. In future cross-seed stability reporting, compute Spearman correlation over the full aligned feature vector in addition to `Jaccard@10`, rather than zero-filling outside the top-10 union.
2. In `RandomForestSHAPExplainer`, consider documenting or casting inputs to `np.float32` before TreeSHAP evaluation if strict `<= 1e-6` link parity with scikit-learn's internal `float32` tree thresholds is desired on boundary samples.
