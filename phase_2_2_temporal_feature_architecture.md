# AI Guardian — Phase 2.2 Temporal Feature Engineering Architecture

**Branch:** `feat/phase-2-2-temporal-features` (branched from `feat/phase-2-1-experimental-protocol` @ `85976aa`)  
**Predictive Models Implemented:** None (Architecture & Specification Phase Only)

---

## 1. Input Representation

The temporal feature pipeline (`app/features/`) consumes chronologically ordered `MetricSnapshotResponse` records **within a single temporal partition** (`train`, `val`, or `test`):
- **Five Primary Dimensions:** `drift`, `performance`, `fairness`, `security`, `operational_health` (`dimension_scores[dim].risk_score`, `indicator_coverage`, `status`).
- **Snapshot-Level Signals:** `overall_risk_score`, `data_quality_score`, `missing_dimensions`, `has_degraded_dimensions`, `snapshot_timestamp`.
- **Missing-Data Principle:** Unavailable (`None`) dimension scores are represented as `float("nan")` (`NaN`), **never** coerced to `0.0`. Explicit reliability/coverage features accompany every score so downstream models distinguish genuine zero risk from missing telemetry.

---

## 2. Temporal Windows & Irregular / Missing Observation Handling

- **Time-Based Windows (Not Fixed Row Counts):** Lookback windows are defined in seconds ($W \in \{300\text{s}, 900\text{s}, 1800\text{s}\}$ by default), configurable per dimension via `DimensionWindowConfig` so slower dimensions (e.g., `fairness`) can use longer windows than fast dimensions (e.g., `operational_health`).
- **Causal Window Slicing:** At prediction time $t$, a window $W$ includes all snapshots with $\tau \in (t - W, t]$.
- **Irregular & Duplicate Timestamps:**
  - Time-aware OLS slopes and rates of change use exact elapsed seconds $(\tau_i - \tau_0) / 60.0$ rather than assuming uniform step spacing.
  - Duplicate timestamps are resolved deterministically (retaining the latest snapshot by `id` / ingestion order or raising `ValueError` in strict mode).
- **Minimum Valid Observation Guards ($n_{\min}$):**
  - `mean`, `min`, `max`: $n \ge 1$ valid (non-`NaN`) values in $(t - W, t]$, else `NaN`.
  - `std` (`ddof=1`), `diff_1`, `range`: $n \ge 2$ valid values, else `NaN`.
  - `slope`: $n \ge 3$ valid values with $\text{Var}(\tau) > 0$, else `NaN`.

---

## 3. Feature Catalogue & Mathematical Definitions

Let $s_d(\tau)$ denote `dimension_scores[d].risk_score` at timestamp $\tau$, and $\mathcal{V}_d(t, W) = \{(\tau_i, s_d(\tau_i)) : \tau_i \in (t - W, t], s_d(\tau_i) \text{ is not None}\}$.

### 3.1 Current State (`6` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `<dim>__score_latest` | $s_d(t)$ | `dimension_scores[d].risk_score` | Point $t$ | `NaN` if `None` | Already $[0, 1]$ | Current normalized risk in dimension $d$ |
| `overall__score_latest` | $s_{\text{overall}}(t)$ | `overall_risk_score` | Point $t$ | `NaN` if `None` | Already $[0, 1]$ | Current composite risk |

### 3.2 Rolling Statistics (`5 * 4 * |W|` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `<dim>__mean_<W>` | $\frac{1}{n}\sum s_d(\tau_i)$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 1$ | $[0, 1]$ | Sustained risk level over $W$ |
| `<dim>__max_<W>` | $\max s_d(\tau_i)$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 1$ | $[0, 1]$ | Peak risk spike in $W$ |
| `<dim>__min_<W>` | $\min s_d(\tau_i)$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 1$ | $[0, 1]$ | Baseline floor in $W$ |
| `<dim>__std_<W>` | $\sqrt{\frac{1}{n-1}\sum (s_d(\tau_i) - \bar{s})^2}$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 2$ | Train-only `StandardScaler` | Score dispersion / instability |

### 3.3 Temporal Changes (`5 * 3` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `<dim>__diff_1` | $s_d(t) - s_d(t_{\text{prev}})$ | Last 2 valid obs $\le t$ | $(t - W_{\max}, t]$ | `NaN` if $<2$ obs | Train-only `StandardScaler` | Immediate step change |
| `<dim>__rel_change_1` | $\frac{s_d(t) - s_d(t_{\text{prev}})}{s_d(t_{\text{prev}})}$ | Last 2 valid obs $\le t$ | $(t - W_{\max}, t]$ | `NaN` if $s_{\text{prev}} < 0.01$ | Clipped $[-5, 5]$ + train-only scaler | Proportional jump (guarded against $\approx 0$ denom) |
| `<dim>__roc_<W>` | $\frac{s_d(t) - s_d(\tau_{\text{first}})}{(\tau_t - \tau_{\text{first}})/60}$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 2$ or $\Delta\tau = 0$ | Train-only `StandardScaler` | Risk change per minute |

### 3.4 Trend Features (`5 * 2 * |W|` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `<dim>__slope_<W>` | $\frac{\sum (\tau_i' - \bar{\tau}')(s_i - \bar{s})}{\sum (\tau_i' - \bar{\tau}')^2}$, $\tau_i' = \frac{\tau_i - \tau_0}{60}$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 3$ or $\text{Var}(\tau')=0$ | Train-only `StandardScaler` | Linear drift/escalation rate per minute |
| `<dim>__trend_dir_<W>` | $\text{sign}(\text{slope})$ ($\pm 1$ if $|\text{slope}| > 10^{-4}$, else $0$) | `<dim>__slope_<W>` | $W$ | `NaN` if slope is `NaN` | Discrete $\{-1, 0, 1\}$ | Direction of risk trajectory |

### 3.5 Volatility (`5 * 2` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `<dim>__range_<W>` | $\max s_d - \min s_d$ | $\mathcal{V}_d(t, W)$ | $W$ | `NaN` if $n < 2$ | $[0, 1]$ | Peak-to-trough spread |
| `<dim>__volatility_ratio` | $\frac{\text{std}_{W_{\text{short}}}}{\max(\text{std}_{W_{\text{long}}}, 0.01)}$ | Short & long std | $W_S, W_L$ | `NaN` if either std is `NaN` | Train-only `StandardScaler` | Sudden burst vs. long-term baseline noise |

### 3.6 Cross-Dimensional Interactions (`5` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `cross__dims_above_med` | $\sum_{d} \mathbb{I}[s_d(t) \ge 0.25]$ | All 5 latest scores | Point $t$ | Counts available dims only | $[0, 5]$ | Breadth of elevated risk |
| `cross__dims_above_high` | $\sum_{d} \mathbb{I}[s_d(t) \ge 0.50]$ | All 5 latest scores | Point $t$ | Counts available dims only | $[0, 5]$ | Multi-dimensional incident severity |
| `cross__simultaneous_rising` | $\sum_{d} \mathbb{I}[\text{diff\_1}_d > 0.02]$ | All 5 `diff_1` | $(t - W_{\max}, t]$ | Counts available dims only | $[0, 5]$ | Correlated upward movement |
| `cross__max_dim_score` | $\max_d s_d(t)$ | All 5 latest scores | Point $t$ | `NaN` if all 5 `None` | $[0, 1]$ | Worst single-dimension risk |
| `cross__score_dispersion` | $\text{std}(\{s_d(t)\})$ | Available latest scores | Point $t$ | `NaN` if $<2$ dims | $[0, 0.5]$ | Uniform vs. localized risk |

### 3.7 Data Reliability (`10` features)
| Feature Name | Formula | Inputs | Window | Missing Behavior | Normalization | Interpretation |
|---|---|---|---|---|---|---|
| `<dim>__coverage_latest` | `indicator_coverage` | `dimension_scores[d]` | Point $t$ | `0.0` if missing | $[0, 1]$ | Indicator completeness in $d$ |
| `quality__score_latest` | `data_quality_score` | `MetricSnapshot` | Point $t$ | Never `None` | $[0, 1]$ | Overall snapshot data reliability |
| `quality__mean_<W>` | $\frac{1}{n}\sum q(\tau_i)$ | `data_quality_score` | $W$ | `NaN` if $n < 1$ | $[0, 1]$ | Sustained data quality |
| `quality__diff_1` | $q(t) - q(t_{\text{prev}})$ | `data_quality_score` | $(t - W_{\max}, t]$ | `NaN` if $n < 2$ | $[-1, 1]$ | Sudden telemetry degradation |
| `quality__missing_dim_count` | `len(missing_dimensions)` | `missing_dimensions` | Point $t$ | `0..5` | $[0, 5]$ | Number of blind dimensions |
| `quality__degraded_flag` | `int(has_degraded_dimensions)` | `has_degraded_dimensions` | Point $t$ | `0` or `1` | Binary | Degraded-dimension indicator |

---

## 4. Leakage Prevention Guarantees

1. **Strict Causal Evaluation:** For snapshot $t$, only snapshots with $\tau \le t$ are visible.
2. **No Label Columns in Features:** `GroundTruthLabel` fields (`is_system_incident`, `incident_phase`, `incident_id`, `severity`) are never passed to the feature extractor.
3. **Split-Isolated Extraction & Scaling:** `FeaturePipeline.fit_transform(train_snapshots)` computes scaling parameters solely on `train`; `val` and `test` use `.transform(...)` independently so no cross-split windowing or distribution leakage can occur.

---

## 5. Multi-Seed Evaluation Dataset Proposal (Addressing Phase 2.1 Benchmark Limitation)

The Phase 2.1 24-hour benchmark contains only **1** `incident_id` in `val` and **1** in `test`, which is insufficient for statistically reliable generalization claims.
- **Proposal (`dataset_v2_multiseed`):** Preserve the 24h benchmark for regression continuity, and add a **multi-seed 96-hour benchmark suite** (across 3–5 random seeds) containing **$\ge 15$ independent incidents in `train`**, **$\ge 6$ independent incidents in `val`**, and **$\ge 6$ independent incidents in `test`** spanning all incident categories (gradual drift, sudden drift, performance, fairness, security, operational, combined, recovery, and quality-only), separated by `derived_purge_gap_seconds`.

---

## 6. Testing Strategy & Implementation Plan

### Test Coverage (`tests/unit/test_temporal_features.py`)
1. **Chronological Ordering:** Reject unsorted or duplicate-ID snapshot inputs.
2. **Irregular Timestamps:** Verify time-aware OLS slopes and ROC match analytical values under uneven gaps (e.g., 60s, 180s, 300s).
3. **Missing Observations:** Verify `None` produces `NaN` (never `0.0`) and respects $n_{\min}$ guards.
4. **Boundary & Leakage Tests:** Perturbing snapshots at $\tau > t$ must leave features at $t$ bit-for-bit identical; `FeatureScaler` fit on `train` must not change when `val`/`test` change.
5. **Reproducibility:** Identical snapshot sequences produce deterministic feature matrices and SHA-256 hashes.

### Phase 2.2 Implementation Milestones (Upon Approval)
1. Implement `app/features/config.py` (`FeatureConfig`, `DimensionWindowConfig`).
2. Implement `app/features/extractor.py` (causal window slicing + all 7 feature families).
3. Implement `app/features/scaler.py` (train-only `StandardScaler` with `NaN`-safe passthrough).
4. Add unit/leakage tests and generate the multi-seed benchmark dataset manifest.
