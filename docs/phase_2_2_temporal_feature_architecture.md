# AI Guardian — Phase 2.2 Temporal Feature Engineering Architecture (Refined)

**Branch:** `feat/phase-2-2-temporal-features`  
**Base Commit:** `85976aa855a72d988d2c4fbccdd71403ac610aa` (`feat/phase-2-1-experimental-protocol`)  
**Predictive Models Implemented:** None (Architecture Refinement Only)

---

## 1. Refinement Summary (Resolved Decisions)

This refinement resolves all pre-implementation review requirements:
1. **Unambiguous Feature Catalogue:** Every feature is specified with exact concrete window suffixes (`300s`, `900s`, `1800s`), mathematical formula, $n_{\min}$, missing-data behavior, zero-denominator guard, output range, and interpretation.
2. **Complete Preprocessing Sequence:** Separates causal `NaN`-preserving feature extraction from model-specific `train`-only imputation and scaling.
3. **Explicit Temporal & Split-Boundary Rules:** Formalizes elapsed-time windows $(t - W, t]$, duplicate-timestamp policy, cold-start handling at split boundaries, and purge-gap isolation.
4. **96-Hour Multi-Seed Benchmark:** Preserves the 24h benchmark and specifies a separate 96h multi-seed suite with $\ge 6$ distinct, non-duplicated incidents across multiple categories in both `val` and `test`.

---

## 2. Input Representation

The feature extractor (`app/features/extractor.py`) consumes chronologically ordered `MetricSnapshotResponse` records **within a single split** (`train`, `val`, or `test`):
- **Five Primary Dimensions ($d \in \{\text{drift}, \text{performance}, \text{fairness}, \text{security}, \text{operational\_health}\}$):** `dimension_scores[d].risk_score`, `dimension_scores[d].indicator_coverage`, `dimension_scores[d].status`.
- **Snapshot-Level Signals:** `overall_risk_score`, `data_quality_score`, `missing_dimensions`, `has_degraded_dimensions`, `snapshot_timestamp`.
- **Missing-Data Principle:** Unavailable (`None`) scores are stored as `float("nan")` (`NaN`) and **never** converted to `0.0`.

---

## 3. Formal Feature Definitions

Let $s_d(\tau)$ be `dimension_scores[d].risk_score` at timestamp $\tau$, $W \in \{300\text{s}, 900\text{s}, 1800\text{s}\}$ be elapsed-time lookback windows, and $\mathcal{V}_d(t, W) = \{(\tau_i, s_d(\tau_i)) : \tau_i \in (t - W, t], s_d(\tau_i) \text{ is not NaN}\}$ with $n = |\mathcal{V}_d(t, W)|$.

### 3.1 Current State (`6` features)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `<dim>__score_latest` | $s_d(t)$ | `dimension_scores[d].risk_score` | Point $t$ | $1$ | `NaN` if `None` | N/A | $[0.0, 1.0]$ | Latest normalized risk for dimension $d$ |
| `overall__score_latest` | $s_{\text{overall}}(t)$ | `overall_risk_score` | Point $t$ | $1$ | `NaN` if `None` | N/A | $[0.0, 1.0]$ | Latest composite risk across available dims |

### 3.2 Rolling Statistics (`5 × 4 × 3 = 60` features for $W \in \{300\text{s}, 900\text{s}, 1800\text{s}\}$)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `<dim>__mean_<W>` | $\bar{s} = \frac{1}{n}\sum_{i=1}^n s_i$ | $\mathcal{V}_d(t, W)$ | $(t - W, t]$ | $1$ | `NaN` if $n < 1$ | N/A ($n \ge 1$) | $[0.0, 1.0]$ | Sustained risk level over $W$ |
| `<dim>__max_<W>` | $\max_{i} s_i$ | $\mathcal{V}_d(t, W)$ | $(t - W, t]$ | $1$ | `NaN` if $n < 1$ | N/A | $[0.0, 1.0]$ | Peak risk spike in $W$ |
| `<dim>__min_<W>` | $\min_{i} s_i$ | $\mathcal{V}_d(t, W)$ | $(t - W, t]$ | $1$ | `NaN` if $n < 1$ | N/A | $[0.0, 1.0]$ | Baseline floor in $W$ |
| `<dim>__std_<W>` | $\sqrt{\frac{1}{n-1}\sum_{i=1}^n (s_i - \bar{s})^2}$ | $\mathcal{V}_d(t, W)$ | $(t - W, t]$ | $2$ | `NaN` if $n < 2$ | N/A ($n - 1 \ge 1$) | $[0.0, 0.5]$ | Score dispersion / instability in $W$ |

### 3.3 Temporal Changes (`5 × 5 = 25` features)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `<dim>__diff_1` | $s_d(t) - s_d(t_{\text{prev}})$ using latest 2 valid obs in $(t - 1800\text{s}, t]$ | $\mathcal{V}_d(t, 1800\text{s})$ | $1800\text{s}$ | $2$ | `NaN` if $s_d(t)$ is `NaN` or $n < 2$ | N/A | $[-1.0, 1.0]$ | Immediate step change |
| `<dim>__rel_change_1` | $\text{clip}\!\left(\frac{s_d(t) - s_d(t_{\text{prev}})}{s_d(t_{\text{prev}})}, -5.0, 5.0\right)$ | $\mathcal{V}_d(t, 1800\text{s})$ | $1800\text{s}$ | $2$ | `NaN` if $s_d(t)$ is `NaN` or $n < 2$ | Returns `NaN` if $s_d(t_{\text{prev}}) < 0.01$ | $[-5.0, 5.0]$ | Proportional jump guarded against near-zero baseline |
| `<dim>__roc_<W>` ($W \in \{300\text{s}, 900\text{s}, 1800\text{s}\}$) | $\frac{s_d(\tau_n) - s_d(\tau_1)}{(\tau_n - \tau_1) / 60.0}$ (per minute) | $\mathcal{V}_d(t, W)$ | $(t - W, t]$ | $2$ | `NaN` if $n < 2$ | Returns `NaN` if $\tau_n - \tau_1 < 1\text{s}$ | $(-\infty, +\infty)$ | Net rate of change per minute over $W$ |

### 3.4 Trend Features (`5 × 2 × 3 = 30` features for $W \in \{300\text{s}, 900\text{s}, 1800\text{s}\}$)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `<dim>__slope_<W>` | $\beta_1 = \frac{\sum_{i=1}^n (\tau_i' - \bar{\tau}')(s_i - \bar{s})}{\sum_{i=1}^n (\tau_i' - \bar{\tau}')^2}$, $\tau_i' = \frac{\tau_i - \tau_1}{60.0}$ | $\mathcal{V}_d(t, W)$ | $(t - W, t]$ | $3$ | `NaN` if $n < 3$ | Returns `NaN` if $\sum (\tau_i' - \bar{\tau}')^2 < 10^{-9}$ | $(-\infty, +\infty)$ | Time-aware OLS risk slope per minute |
| `<dim>__trend_dir_<W>` | $+1$ if $\beta_1 > 10^{-4}$, $-1$ if $\beta_1 < -10^{-4}$, else $0$ | `<dim>__slope_<W>` | $(t - W, t]$ | $3$ | `NaN` if `slope` is `NaN` | Inherits `NaN` from `slope` | $\{-1, 0, +1\}$ | Discrete trajectory direction |

### 3.5 Volatility (`5 × 2 = 10` features)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `<dim>__range_900s` | $\max_{\mathcal{V}_d(t, 900\text{s})} s - \min_{\mathcal{V}_d(t, 900\text{s})} s$ | $\mathcal{V}_d(t, 900\text{s})$ | $900\text{s}$ | $2$ | `NaN` if $n < 2$ | N/A | $[0.0, 1.0]$ | Peak-to-trough spread over 15m |
| `<dim>__volatility_ratio` | $\frac{\text{std}_{300\text{s}}}{\max(\text{std}_{1800\text{s}}, 0.01)}$ | `<dim>__std_300s`, `<dim>__std_1800s` | $300\text{s}, 1800\text{s}$ | $2$ in $300\text{s}$ | `NaN` if either `std` is `NaN` | Floored denominator $\max(\text{std}_{1800\text{s}}, 0.01)$ prevents $\div 0$ | $[0.0, 50.0]$ | Short-term burst vs. longer-term variability |

### 3.6 Cross-Dimensional Interactions (`5` features)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `cross__dims_above_med` | $\sum_{d \in \mathcal{A}(t)} \mathbb{I}[s_d(t) \ge 0.25]$ | Available latest scores $\mathcal{A}(t)$ | Point $t$ | $1$ dim | `NaN` if $|\mathcal{A}(t)| = 0$; else counts available | N/A | $\{0..5\}$ | Count of dimensions at medium+ risk |
| `cross__dims_above_high` | $\sum_{d \in \mathcal{A}(t)} \mathbb{I}[s_d(t) \ge 0.50]$ | Available latest scores $\mathcal{A}(t)$ | Point $t$ | $1$ dim | `NaN` if $|\mathcal{A}(t)| = 0$; else counts available | N/A | $\{0..5\}$ | Count of dimensions at high+ risk |
| `cross__simultaneous_rising` | $\sum_{d} \mathbb{I}[\text{diff\_1}_d > 0.02]$ | All 5 `<dim>__diff_1` | $1800\text{s}$ | $1$ valid `diff_1` | `NaN` if all 5 `diff_1` are `NaN` | N/A | $\{0..5\}$ | Breadth of simultaneous upward risk |
| `cross__max_dim_score` | $\max_{d \in \mathcal{A}(t)} s_d(t)$ | Available latest scores $\mathcal{A}(t)$ | Point $t$ | $1$ dim | `NaN` if $|\mathcal{A}(t)| = 0$ | N/A | $[0.0, 1.0]$ | Worst single-dimension risk |
| `cross__score_dispersion` | $\sqrt{\frac{1}{k-1}\sum_{d \in \mathcal{A}(t)} (s_d(t) - \bar{s}_{\mathcal{A}})^2}$, $k=|\mathcal{A}(t)|$ | Available latest scores $\mathcal{A}(t)$ | Point $t$ | $2$ dims | `NaN` if $k < 2$ | N/A ($k - 1 \ge 1$) | $[0.0, 0.5]$ | Localized spike vs. uniform elevation |

### 3.7 Data Reliability (`10` features)
| Exact Feature Name | Mathematical Definition | Input Fields | Window | $n_{\min}$ | Missing-Data Behaviour | Zero-Denominator Behaviour | Output Range | Interpretation |
|---|---|---|---|---|---|---|---|---|
| `<dim>__coverage_latest` | `dimension_scores[d].indicator_coverage` | `dimension_scores[d]` | Point $t$ | $1$ | `0.0` if dimension absent | N/A | $[0.0, 1.0]$ | Indicator completeness in dimension $d$ |
| `quality__score_latest` | $q(t) = \text{data\_quality\_score}(t)$ | `data_quality_score` | Point $t$ | $1$ | Never `None` | N/A | $[0.0, 1.0]$ | Snapshot data quality |
| `quality__mean_900s` | $\frac{1}{n}\sum_{\tau \in (t-900\text{s}, t]} q(\tau)$ | `data_quality_score` | $900\text{s}$ | $1$ | `NaN` if $n < 1$ | N/A | $[0.0, 1.0]$ | Rolling 15m data quality |
| `quality__diff_1` | $q(t) - q(t_{\text{prev}})$ | `data_quality_score` | $1800\text{s}$ | $2$ | `NaN` if $n < 2$ | N/A | $[-1.0, 1.0]$ | Sudden quality drop |
| `quality__missing_dim_count` | `len(missing_dimensions)` | `missing_dimensions` | Point $t$ | $1$ | `0..5` | N/A | $\{0..5\}$ | Number of blind dimensions |
| `quality__degraded_flag` | `1` if `has_degraded_dimensions` else `0` | `has_degraded_dimensions` | Point $t$ | $1$ | Never `None` | N/A | $\{0, 1\}$ | Any degraded/missing dimension flag |

---

## 4. Missing Data & Preprocessing Pipeline

1. **Stage 1 — Causal Feature Extraction (`FeatureExtractor`):** Outputs raw feature matrix $X$ preserving `NaN` for all unavailable measurements and insufficient observations ($n < n_{\min}$). **Never** imputes `0.0`.
2. **Stage 2 — Model-Specific Preprocessing (`fit` on `train` ONLY):**
   - **Native-NaN Tree Pipeline (e.g., XGBoost):** Preserves `NaN` values directly without imputation or scaling.
   - **Imputed Pipeline (e.g., Random Forest / Linear / Logistic):**
     1. Adds binary `<feature>__is_missing` indicator columns for any feature with missingness.
     2. Fits `MedianImputer` on `train` only (`train_medians[col]`; fallback `0.0` only if an entire column is `NaN` in `train`, which is logged as a warning).
     3. Fits `StandardScaler` on unbounded continuous features (`std`, `diff_1`, `rel_change_1`, `roc`, `slope`, `volatility_ratio`) using `train` mean/std only.
   - `val` and `test` **never** influence `MedianImputer` or `StandardScaler` parameters (only `.transform(...)` is called).

---

## 5. Temporal & Split-Boundary Integrity

- **Elapsed-Time Windows:** All rolling windows use elapsed time $(t - W, t]$, not fixed row counts.
- **Irregular Timestamps:** `roc` and `slope` use exact elapsed minutes $(\tau_i - \tau_1) / 60.0$.
- **Duplicate Timestamps:** `FeatureExtractor` enforces strictly increasing `snapshot_timestamp` (`timestamps[i] > timestamps[i-1]`) and raises `ValueError` on duplicate or out-of-order timestamps.
- **Missing Observations in Slopes:** Only valid non-`NaN` pairs enter OLS; requires $n \ge 3$ and $\text{Var}(\tau') \ge 10^{-9}$.
- **First Observations in Each Split (Cold Start):** At split start $t_0$ (after the `1800s` purge gap), lookback is restricted strictly to `[t_0, t]` — never reaching back across the purge gap. Early rows naturally emit `NaN` for multi-sample features (`std`, `slope`, `diff_1`) until $n \ge n_{\min}$ accumulates within that split.

---

## 6. 96-Hour Multi-Seed Benchmark Design (`dataset_v2_96h_multiseed`)

- **Preservation:** The Phase 2.1 24-hour benchmark (`dataset_v1_24h`) is preserved unchanged.
- **96-Hour Multi-Seed Suite:** Generated across 3 independent seeds (`[101, 202, 303]`) with `SplitConfig(lookback_window_seconds=900, prediction_horizon_seconds=300, evaluation_window_seconds=600)` (`derived_purge_gap_seconds = 1800s`), zero artificial duplication of incidents:
  - **`train` (`0h–67.2h`, ~4032 steps):** **14 distinct incidents** covering `gradual_data_drift`, `sudden_data_drift`, `model_performance_degradation`, `fairness_violation`, `security_anomaly`, `operational_degradation`, `combined_multi_dimensional`, `recovery_period`, plus `missing_noisy_delayed` quality events.
  - **`val` (`67.7h–81.6h`):** **6 distinct incidents** across 6 categories (`gradual_data_drift`, `model_performance_degradation`, `fairness_violation`, `security_anomaly`, `operational_degradation`, `combined_multi_dimensional`).
  - **`test` (`82.1h–96.0h`):** **6 distinct incidents** across 6 categories (`sudden_data_drift`, `model_performance_degradation`, `fairness_violation`, `security_anomaly`, `combined_multi_dimensional`, `recovery_period`).
- Each seed produces an independent `manifest.json` with per-split incident counts, category distributions, and SHA-256 checksums.

---

## 7. Proposed Test Matrix (`tests/unit/test_temporal_features.py`)

| Test Case | Target Behaviour Verified |
|---|---|
| `test_rolling_and_current_state_math` | Analytical exactness of `mean`, `max`, `min`, `std` (`ddof=1`), `range` |
| `test_temporal_changes_and_zero_denominators` | `diff_1`, `rel_change_1` (`NaN` when $s_{\text{prev}} < 0.01$, clipped `[-5, 5]`), `roc` ($\Delta\tau = 0 \to \text{NaN}$) |
| `test_irregular_timestamps_ols_slope_and_trend` | Exact OLS slope & `trend_dir` under uneven spacing (`60s`, `180s`, `300s`) |
| `test_missing_values_and_min_sample_guards` | `None` stays `NaN` (never `0.0`); $n < n_{\min}$ yields `NaN` |
| `test_volatility_ratio_floor_guard` | `volatility_ratio` denominator floored at `0.01` when `std_1800s == 0.0` |
| `test_cross_dimensional_interactions` | `dims_above_med`, `dims_above_high`, `simultaneous_rising`, `max_dim_score`, `score_dispersion` |
| `test_duplicate_and_unsorted_timestamps_rejected` | `ValueError` on duplicate or non-monotonic `snapshot_timestamp` |
| `test_strict_causal_no_future_leakage` | Mutating snapshots at $\tau > t$ leaves features at $t$ bit-for-bit identical |
| `test_train_only_imputer_and_scaler_isolation` | Fitting on `train`, transforming `val`/`test`; mutating `val`/`test` does not alter fitted params |
| `test_multiseed_96h_benchmark_integrity` | $\ge 6$ distinct incidents in `val` and `test`, disjoint `incident_id`s, deterministic SHA-256 per seed |

---

## 8. Remaining Limitations & Open Questions

1. **Cold-Start NaNs at Split Boundaries:** The first 2–3 rows of `val` and `test` will have `NaN` for `slope`/`std`; evaluation scripts must either exclude the initial $W_L$ warm-up or evaluate imputed pipelines consistently.
2. **Open Question for Approval:** Should Phase 2.2 implement both the `Native-NaN` and `Imputed+Scaled` preprocessing adapters in `app/features/scaler.py` so Phase 2.3 can compare XGBoost vs. Random Forest/Logistic baselines fairly?
