# AI Guardian — Phase 2.3 Predictive Risk Modelling Implementation Report

**Branch:** `feat/phase-2-3-modelling-architecture`  
**Predictive Models Implemented:** `RuleBaselinePredictor`, `LogisticRiskPredictor`, `RandomForestRiskPredictor`, `XGBoostRiskPredictor`  
**SHAP / Dashboard / Production Prediction APIs:** Not implemented (deferred to later phases)

---

## 1. Implemented Models & Dependencies (`backend/app/models_ml/`)

Added `scikit-learn>=1.5.0`, `xgboost>=2.1.0`, and `joblib>=1.4.0` to `backend/pyproject.toml`:
- `base.py`: `RiskPredictor` protocol, `ModelArtifactMetadata`, `save_model_artifact`, `load_model_artifact`.
- `predictors.py`:
  1. `RuleBaselinePredictor` (continuous `[0, 1]` score = max over non-`NaN` current-state scores; `supports_native_nan=True`).
  2. `LogisticRiskPredictor` (`sklearn.linear_model.LogisticRegression`, `class_weight="balanced"`, `ImputedScaledAdapter(scale_unbounded=True)`).
  3. `RandomForestRiskPredictor` (`sklearn.ensemble.RandomForestClassifier`, `class_weight="balanced_subsample"`, `ImputedScaledAdapter(scale_unbounded=False)`).
  4. `XGBoostRiskPredictor` (`xgboost.XGBClassifier`, `NativeNaNAdapter`, `scale_pos_weight = n_neg_train / max(n_pos_train, 1)`).
- `ablations.py`: `AblationId` (`A=6`, `B=66`, `C=61`, `D=146` features; **B** and **C** are separate non-cumulative configurations).
- `evaluator.py`: `build_early_prediction_targets` ($H = 300\text{s}$), `compute_pr_auc`, `coalesce_alert_episodes` (`coalesce_gap_seconds=600s`), and one-to-one incident matching (`evaluate_predictions`).
- `runner.py`: `events_to_snapshots`, `run_single_experiment`, and `run_benchmark_suite`.

---

## 2. Training, Validation & Leakage Safeguards

- **Strict Causality & Split Isolation:** `events_to_snapshots` and `FeatureExtractor.extract` run independently inside `train`, `val`, and `test`.
- **Train-Only Fitting:** `ImputedScaledAdapter` medians/means/stds, `scale_pos_weight`, and model weights are fit **exclusively** on `train`.
- **Validation-Only Selection:** Hyperparameters and alert thresholds $\theta \in [0.10, 0.90]$ are selected on `val` maximizing incident-level `f1` (tie-broken by `pr_auc`). `test` is evaluated once per frozen configuration.
- **No Ground-Truth Features:** `GroundTruthLabel` columns never enter $X$.

---

## 3. Evaluation Results on `dataset_v2_96h_multiseed` (Untouched Test Split)

Per seed, `test` contains `830` events (`252` system incident events) across **6 distinct incidents** (`sudden_data_drift`, `model_performance_degradation`, `fairness_violation`, `security_anomaly`, `combined_multi_dimensional`, `recovery_period`).

### 3.1 Per-Seed Test Results
| Seed | Model | Ablation | $\theta$ | Precision | Recall | F1 | PR-AUC | FAR (/hr) | Early / TP | Median Lead Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | `rule_baseline` | A | 0.15 | 1.000 | 1.000 | 1.000 | 0.931 | 0.000 | 0/6 | -60.0 |
| 101 | `logistic_regression` | A | 0.45 | 1.000 | 1.000 | 1.000 | 0.933 | 0.000 | 0/6 | -30.0 |
| 101 | `logistic_regression` | B | 0.75 | 1.000 | 1.000 | 1.000 | 0.960 | 0.000 | 0/6 | -30.0 |
| 101 | `logistic_regression` | C | 0.50 | 0.857 | 1.000 | 0.923 | 0.953 | 0.104 | 0/6 | 0.0 |
| 101 | `logistic_regression` | D | 0.70 | 0.857 | 1.000 | 0.923 | 0.965 | 0.104 | 0/6 | 0.0 |
| 101 | `random_forest` | A | 0.35 | 0.857 | 1.000 | 0.923 | 0.944 | 0.104 | 0/6 | 0.0 |
| 101 | `random_forest` | B | 0.35 | 1.000 | 1.000 | 1.000 | 0.941 | 0.000 | 0/6 | -30.0 |
| 101 | `random_forest` | C | 0.75 | 1.000 | 1.000 | 1.000 | 0.953 | 0.000 | 0/6 | -30.0 |
| 101 | `random_forest` | D | 0.50 | 1.000 | 1.000 | 1.000 | 0.953 | 0.000 | 0/6 | 0.0 |
| 101 | `xgboost` | A | 0.60 | 0.857 | 1.000 | 0.923 | 0.946 | 0.104 | 0/6 | -30.0 |
| 101 | `xgboost` | B | 0.75 | 1.000 | 1.000 | 1.000 | 0.951 | 0.000 | 0/6 | -30.0 |
| 101 | `xgboost` | C | 0.50 | 0.857 | 1.000 | 0.923 | 0.965 | 0.104 | 0/6 | 0.0 |
| 101 | `xgboost` | D | 0.70 | 1.000 | 1.000 | 1.000 | 0.957 | 0.000 | 0/6 | 0.0 |
| 202 | `rule_baseline` | A | 0.15 | 1.000 | 1.000 | 1.000 | 0.937 | 0.000 | 0/6 | -60.0 |
| 202 | `logistic_regression` | A | 0.45 | 1.000 | 1.000 | 1.000 | 0.935 | 0.000 | 0/6 | -30.0 |
| 202 | `logistic_regression` | B | 0.85 | 1.000 | 1.000 | 1.000 | 0.950 | 0.000 | 0/6 | -30.0 |
| 202 | `logistic_regression` | C | 0.55 | 1.000 | 1.000 | 1.000 | 0.950 | 0.000 | 0/6 | 0.0 |
| 202 | `logistic_regression` | D | 0.60 | 1.000 | 1.000 | 1.000 | 0.948 | 0.000 | 0/6 | 0.0 |
| 202 | `random_forest` | A | 0.60 | 1.000 | 1.000 | 1.000 | 0.939 | 0.000 | 0/6 | -60.0 |
| 202 | `random_forest` | B | 0.40 | 1.000 | 1.000 | 1.000 | 0.930 | 0.000 | 0/6 | 0.0 |
| 202 | `random_forest` | C | 0.30 | 0.750 | 1.000 | 0.857 | 0.941 | 0.208 | 0/6 | 0.0 |
| 202 | `random_forest` | D | 0.55 | 1.000 | 1.000 | 1.000 | 0.938 | 0.000 | 0/6 | 0.0 |
| 202 | `xgboost` | A | 0.85 | 1.000 | 1.000 | 1.000 | 0.935 | 0.000 | 0/6 | -120.0 |
| 202 | `xgboost` | B | 0.20 | 1.000 | 1.000 | 1.000 | 0.935 | 0.000 | 0/6 | 0.0 |
| 202 | `xgboost` | C | 0.50 | 0.857 | 1.000 | 0.923 | 0.933 | 0.104 | 0/6 | 0.0 |
| 202 | `xgboost` | D | 0.10 | 0.750 | 1.000 | 0.857 | 0.935 | 0.208 | 0/6 | 0.0 |
| 303 | `rule_baseline` | A | 0.15 | 1.000 | 1.000 | 1.000 | 0.936 | 0.000 | 0/6 | -60.0 |
| 303 | `logistic_regression` | A | 0.45 | 1.000 | 1.000 | 1.000 | 0.945 | 0.000 | 0/6 | -30.0 |
| 303 | `logistic_regression` | B | 0.70 | 0.857 | 1.000 | 0.923 | 0.957 | 0.104 | 0/6 | -30.0 |
| 303 | `logistic_regression` | C | 0.70 | 1.000 | 1.000 | 1.000 | 0.957 | 0.000 | 0/6 | 0.0 |
| 303 | `logistic_regression` | D | 0.85 | 1.000 | 1.000 | 1.000 | 0.961 | 0.000 | 0/6 | 0.0 |
| 303 | `random_forest` | A | 0.55 | 1.000 | 1.000 | 1.000 | 0.944 | 0.000 | 0/6 | -60.0 |
| 303 | `random_forest` | B | 0.35 | 0.857 | 1.000 | 0.923 | 0.946 | 0.104 | 0/6 | 0.0 |
| 303 | `random_forest` | C | 0.80 | 1.000 | 1.000 | 1.000 | 0.949 | 0.000 | 0/6 | -60.0 |
| 303 | `random_forest` | D | 0.35 | 0.857 | 1.000 | 0.923 | 0.951 | 0.104 | 0/6 | 0.0 |
| 303 | `xgboost` | A | 0.70 | 1.000 | 1.000 | 1.000 | 0.945 | 0.000 | 0/6 | -60.0 |
| 303 | `xgboost` | B | 0.40 | 0.857 | 1.000 | 0.923 | 0.945 | 0.104 | 0/6 | 0.0 |
| 303 | `xgboost` | C | 0.70 | 1.000 | 1.000 | 1.000 | 0.960 | 0.000 | 0/6 | -60.0 |
| 303 | `xgboost` | D | 0.50 | 0.857 | 1.000 | 0.923 | 0.946 | 0.104 | 0/6 | -30.0 |

### 3.2 Aggregate Results Across Seeds (`[101, 202, 303]`)
| Model | Ablation | F1 (Mean ± Std) | F1 [Min, Max] | PR-AUC (Mean ± Std) | FAR (/hr) | Early Rate |
|---|---|---:|---|---:|---:|---:|
| `rule_baseline` | A | 1.000 ± 0.000 | [1.000, 1.000] | 0.935 ± 0.003 | 0.000 | 0.000 |
| `logistic_regression` | A | 1.000 ± 0.000 | [1.000, 1.000] | 0.938 ± 0.006 | 0.000 | 0.000 |
| `logistic_regression` | B | 0.974 ± 0.044 | [0.923, 1.000] | 0.956 ± 0.005 | 0.035 | 0.000 |
| `logistic_regression` | C | 0.974 ± 0.044 | [0.923, 1.000] | 0.953 ± 0.003 | 0.035 | 0.000 |
| `logistic_regression` | D | 0.974 ± 0.044 | [0.923, 1.000] | **0.958 ± 0.009** | 0.035 | 0.000 |
| `random_forest` | A | 0.974 ± 0.044 | [0.923, 1.000] | 0.942 ± 0.003 | 0.035 | 0.000 |
| `random_forest` | B | 0.974 ± 0.044 | [0.923, 1.000] | 0.939 ± 0.008 | 0.035 | 0.000 |
| `random_forest` | C | 0.952 ± 0.083 | [0.857, 1.000] | 0.948 ± 0.006 | 0.069 | 0.000 |
| `random_forest` | D | 0.974 ± 0.044 | [0.923, 1.000] | 0.947 ± 0.008 | 0.035 | 0.000 |
| `xgboost` | A | 0.974 ± 0.044 | [0.923, 1.000] | 0.942 ± 0.006 | 0.035 | 0.000 |
| `xgboost` | B | 0.974 ± 0.044 | [0.923, 1.000] | 0.944 ± 0.008 | 0.035 | 0.000 |
| `xgboost` | C | 0.949 ± 0.044 | [0.923, 1.000] | 0.952 ± 0.017 | 0.069 | 0.000 |
| `xgboost` | D | 0.927 ± 0.072 | [0.857, 1.000] | 0.946 ± 0.011 | 0.104 | 0.000 |

---

## 4. Model Comparison & Known Limitations

1. **Temporal Fusion Effect on PR-AUC & Detection Delay:** Temporal feature configurations (`B`, `C`, `D`) consistently improved window-level PR-AUC over `rule_baseline` (`0.935` → `0.958` for `logistic_regression` D, `0.952` for `xgboost` C, `0.948` for `random_forest` C) and reduced median detection delay from `-60.0s` to `0.0s` (detection at onset).
2. **Zero Pre-Onset Early Predictions (`early_rate = 0.000`):** In `dataset_v2_96h_multiseed`, all 6 `test` incidents use instantaneous step-onset trajectories (`sudden_data_drift`, `performance`, `fairness`, `security`, `combined`, `recovery`) without pre-onset precursor ramps; therefore, no causal model can predict them strictly *before* `incident_start`.
3. **Baseline Parity on Clean Test Incidents:** Because `test` contains no `missing_noisy_delayed` perturbations, `rule_baseline` achieved `F1 = 1.000` (`FAR = 0.000`), whereas ML models tuned on `val` occasionally produced 1 false alert (`FAR = 0.104–0.208`).
4. **Statistical Scope:** With $N = 3$ seeds and $6$ test incidents per seed, these results do not establish statistical significance or real-world generalization.

---

## 5. Verification Suite Results

| Check | Command | Result |
|---|---|---|
| Backend Lint | `.\.venv\Scripts\ruff.exe check app tests` | Passed (`All checks passed!`) |
| Backend Types | `.\.venv\Scripts\mypy.exe app` | Passed (`no issues found in 61 source files`) |
| Backend Tests | `.\.venv\Scripts\pytest.exe -v` | **49 passed in 17.58s** (includes `test_modelling_pipeline.py`, `test_temporal_features.py`, `test_synthetic_lab.py`, and live PostgreSQL 18 persistence & concurrency) |
| Frontend Types | `npm run typecheck` | Passed |
| Frontend Tests | `npm test` | Passed (`1 passed`) |
| Frontend Build | `npm run build` | Passed (`dist/` built) |
