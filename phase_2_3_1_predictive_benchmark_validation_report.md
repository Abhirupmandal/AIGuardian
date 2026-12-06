# AI Guardian — Phase 2.3.1 Predictive Benchmark Validation & Precursor Report

**Branch:** `feat/phase-2-3-modelling-architecture`  
**Previous Commit:** `d82c03f8e86f7c0087846d7b3a7764340e0b385a`  
**Preserved Benchmarks:** `dataset_v1_24h` and `dataset_v2_96h_multiseed` (SHA-256 checksums verified unchanged)

---

## 1. Benchmark Design (`dataset_v3_96h_predictive_multiseed`)

Implemented in `backend/app/synthetic_lab/scenarios.py`, `profiles.py`, and `benchmarks.py::build_96h_predictive_multiseed_benchmark` across seeds `[101, 202, 303]` with `derived_purge_gap_seconds = 1800s`:
- **Precursor Trajectory (`precursor_seconds`):** During $[t_{\text{onset}} - P, t_{\text{onset}})$ with $P \in \{300\text{s}, 600\text{s}, 900\text{s}\}$ (`5m`, `10m`, `15m`), affected dimensions ramp smoothly ($\alpha = 0.40 \cdot \text{frac}^{1.2}$) while `is_system_incident == False` and `incident_id is None`.
- **Incident Counts per Seed (`train` / `val` / `test`):**
  - `train`: `14` distinct system incidents (`12` with `5m/10m/15m` precursors + `2` sudden-onset `0s`) + `1` `missing_noisy_delayed` block + `1` `normal_operation` block.
  - `val`: `6` distinct system incidents (`5` precursor + `1` sudden-onset `v3-va-05-ops`) + `1` `missing_noisy_delayed` block (`v3-va-07-qual`).
  - `test`: `6` distinct system incidents (`5` precursor: `gradual_data_drift` `10m`, `performance` `15m`, `fairness` `5m`, `security` `10m`, `combined` `15m`; `1` sudden-onset `v3-te-06-sudden` `0s`) + `1` `missing_noisy_delayed` block (`v3-te-07-qual`).

---

## 2. Seed-Level Test Results (Separated Early Prediction, Detection & Quality Events)

| Seed | Model | Ablation | $\theta$ | F1 | PR-AUC | FAR (/hr) | Early Pred (lead > 0) | Early Med LT (s) | Post-Onset Det | Post Med Delay (s) | Quality FP |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | `rule_baseline` | A | 0.15 | 0.923 | 0.958 | 0.100 | 3/6 | 120.0 | 3/6 | 0.0 | 0 |
| 101 | `logistic_regression` | A | 0.40 | 1.000 | 0.971 | 0.000 | 1/6 | 300.0 | 5/6 | 0.0 | 0 |
| 101 | `logistic_regression` | D | 0.75 | 1.000 | 0.992 | 0.000 | 5/6 | 240.0 | 1/6 | 0.0 | 0 |
| 101 | `random_forest` | A | 0.90 | 1.000 | 0.971 | 0.000 | 0/6 | — | 6/6 | 30.0 | 0 |
| 101 | `random_forest` | D | 0.65 | 1.000 | 0.985 | 0.000 | 5/6 | 180.0 | 1/6 | 0.0 | 0 |
| 101 | `xgboost` | A | 0.90 | 0.923 | 0.969 | 0.100 | 2/6 | 90.0 | 4/6 | 30.0 | 0 |
| 101 | `xgboost` | C | 0.15 | 0.750 | 0.987 | 0.398 | 6/6 | 450.0 | 0/6 | — | 1 |
| 101 | `xgboost` | D | 0.90 | 1.000 | 0.989 | 0.000 | 3/6 | 60.0 | 3/6 | 0.0 | 0 |
| 202 | `rule_baseline` | A | 0.15 | 1.000 | 0.955 | 0.000 | 3/6 | 120.0 | 3/6 | 0.0 | 0 |
| 202 | `logistic_regression` | A | 0.35 | 1.000 | 0.961 | 0.000 | 3/6 | 120.0 | 3/6 | 0.0 | 0 |
| 202 | `logistic_regression` | D | 0.90 | 0.923 | 0.970 | 0.100 | 4/6 | 300.0 | 2/6 | 0.0 | 0 |
| 202 | `random_forest` | A | 0.75 | 1.000 | 0.970 | 0.000 | 3/6 | 60.0 | 3/6 | 60.0 | 0 |
| 202 | `random_forest` | D | 0.75 | 1.000 | 0.975 | 0.000 | 4/6 | 180.0 | 2/6 | 0.0 | 0 |
| 202 | `xgboost` | A | 0.85 | 1.000 | 0.967 | 0.000 | 1/6 | 240.0 | 5/6 | 60.0 | 0 |
| 202 | `xgboost` | C | 0.10 | 0.857 | 0.977 | 0.199 | 4/6 | 660.0 | 2/6 | 0.0 | 1 |
| 202 | `xgboost` | D | 0.20 | 0.857 | 0.975 | 0.199 | 4/6 | 360.0 | 2/6 | 0.0 | 2 |
| 303 | `rule_baseline` | A | 0.15 | 1.000 | 0.957 | 0.000 | 3/6 | 120.0 | 3/6 | 0.0 | 0 |
| 303 | `logistic_regression` | A | 0.35 | 1.000 | 0.965 | 0.000 | 4/6 | 120.0 | 2/6 | 0.0 | 0 |
| 303 | `logistic_regression` | D | 0.75 | 0.923 | 0.966 | 0.100 | 4/6 | 240.0 | 2/6 | 30.0 | 0 |
| 303 | `random_forest` | A | 0.55 | 1.000 | 0.972 | 0.000 | 4/6 | 210.0 | 2/6 | 0.0 | 0 |
| 303 | `random_forest` | D | 0.55 | 1.000 | 0.979 | 0.000 | 5/6 | 300.0 | 1/6 | 0.0 | 0 |
| 303 | `xgboost` | A | 0.80 | 1.000 | 0.969 | 0.000 | 4/6 | 150.0 | 2/6 | 0.0 | 0 |
| 303 | `xgboost` | C | 0.90 | 1.000 | 0.976 | 0.000 | 4/6 | 270.0 | 2/6 | 0.0 | 0 |
| 303 | `xgboost` | D | 0.65 | 1.000 | 0.974 | 0.000 | 4/6 | 240.0 | 2/6 | 0.0 | 0 |

---

## 3. Aggregate Results Across Seeds (`[101, 202, 303]`)

| Model | Ablation | F1 (Mean ± Std) | F1 [Min, Max] | PR-AUC (Mean ± Std) | FAR (/hr) | Early Pred Rate | Quality FP (Sum) |
|---|---|---:|---|---:|---:|---:|---:|
| `rule_baseline` | A | 0.974 ± 0.044 | [0.923, 1.000] | 0.956 ± 0.002 | 0.033 | 0.500 ± 0.000 | 0 |
| `logistic_regression` | A | 1.000 ± 0.000 | [1.000, 1.000] | 0.965 ± 0.005 | 0.000 | 0.444 ± 0.255 | 0 |
| `logistic_regression` | B | 0.949 ± 0.044 | [0.923, 1.000] | **0.981 ± 0.004** | 0.066 | 0.722 ± 0.096 | 0 |
| `logistic_regression` | C | 0.919 ± 0.083 | [0.833, 1.000] | 0.948 ± 0.012 | 0.066 | 0.344 ± 0.150 | 0 |
| `logistic_regression` | D | 0.949 ± 0.044 | [0.923, 1.000] | 0.976 ± 0.014 | 0.066 | 0.722 ± 0.096 | 0 |
| `random_forest` | A | 1.000 ± 0.000 | [1.000, 1.000] | 0.971 ± 0.001 | 0.000 | 0.389 ± 0.347 | 0 |
| `random_forest` | B | 1.000 ± 0.000 | [1.000, 1.000] | 0.953 ± 0.009 | 0.000 | 0.611 ± 0.192 | 0 |
| `random_forest` | C | 0.949 ± 0.044 | [0.923, 1.000] | **0.981 ± 0.004** | 0.066 | 0.667 ± 0.000 | 1 |
| `random_forest` | **D** | **1.000 ± 0.000** | **[1.000, 1.000]** | **0.980 ± 0.005** | **0.000** | **0.778 ± 0.096** | **0** |
| `xgboost` | A | 0.974 ± 0.044 | [0.923, 1.000] | 0.968 ± 0.001 | 0.033 | 0.389 ± 0.255 | 0 |
| `xgboost` | B | 0.952 ± 0.083 | [0.857, 1.000] | 0.976 ± 0.007 | 0.066 | 0.556 ± 0.192 | 1 |
| `xgboost` | C | 0.869 ± 0.125 | [0.750, 1.000] | 0.980 ± 0.006 | 0.199 | 0.778 ± 0.192 | 2 |
| `xgboost` | D | 0.952 ± 0.083 | [0.857, 1.000] | 0.979 ± 0.009 | 0.066 | 0.611 ± 0.096 | 2 |

---

## 4. Comparison with Original Benchmark (`v2`) & Key Findings

1. **Early Prediction Enabled (`v2` → `v3`):** On `v2` (step-onset only), `early_rate` was `0.000` for all models. On `v3` (with `5m/10m/15m` precursors + 1 sudden incident), temporal fusion **substantially increased pre-onset early prediction**: `random_forest` **D** reached **`0.778 ± 0.096`** (`4–5/6` incidents predicted before onset, `early_med_lt = 180s–300s`), vs `0.389 ± 0.347` for `random_forest` **A** and `0.500 ± 0.000` for `rule_baseline` **A**.
2. **Quality-Event Robustness Difference:** `random_forest` **D** (`ImputedScaledAdapter` with `__is_missing` flags) achieved `F1 = 1.000`, `FAR = 0.000`, and **`0` quality-event false alerts** across all 3 seeds, whereas `xgboost` (`NativeNaNAdapter`) produced `1–2` false alerts during `v3-te-07-qual` (`missing_noisy_delayed`), showing sensitivity to missingness when using native `NaN` routing.
3. **Sudden-Onset Detection:** Sudden-onset `v3-te-06-sudden` (`precursor=0s`) was detected at or immediately after onset (`post_del = 0.0s–60.0s`), confirming causal integrity.

---

## 5. Limitations & Verification

- **Limitations:** Synthetic precursor curves (`0.40 * frac^1.2`) are smoother than real-world production incidents; $N = 3$ seeds and $6$ test incidents per seed remain a controlled validation benchmark.
- **Verification:** `ruff check app tests` passed; `mypy app` passed (`61 source files`); `pytest -v` passed (**55 passed in 23.17s**); `run_predictive_benchmark_suite()` executed cleanly (`0` errors).
