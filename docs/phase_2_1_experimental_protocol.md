# AI Guardian — Phase 2.1 Dataset Validation & Experimental Protocol

**Branch:** `feat/phase-2-1-experimental-protocol` (branched from `fix/phase-1-4-dataset-integrity` @ `9271563`)  
**Predictive Models Implemented:** None (Protocol & Validation Phase Only)

---

## 1. Empirical Dataset Validation Results

A 24-hour chronological benchmark dataset (`1440` 1-minute steps) spanning all 10 `IncidentCategory` types (`s01-norm` through `s10-rec`) was generated using `DatasetBuilder` with `SplitConfig(lookback_window_seconds=900, prediction_horizon_seconds=300, evaluation_window_seconds=600)` (`derived_purge_gap_seconds = 1800s`):

| Partition | Events | System Incident Events | Quality-Only Events | Distinct `incident_id`s | SHA-256 Prefix (Events) |
|---|---:|---:|---:|---|---|
| `train` | 1008 | 292 | 31 | `s02-gdrift`, `s03-sdrift`, `s04-perf`, `s05-fair`, `s06-sec`, `s07-ops` | `d208da94f6ec` |
| `val` | 186 | 62 | 0 | `s09-comb` | `895795c6d7df` |
| `test` | 186 | 23 | 0 | `s10-rec` | `8eb7276de5b7` |

**Verified Properties:**
- **Purge-Gap Enforcement:** Actual inter-split gaps observed were `1860.0s` (Train→Val) and `1860.0s` (Val→Test), both `>= 1800s`.
- **Quality vs. System Incident Separation:** `s08-qual` (`missing_noisy_delayed`) produced `31` quality events without creating any false `incident_id`.
- **Incident Isolation:** `distinct_incident_ids` are strictly disjoint across `train`, `val`, and `test`.
- **Determinism:** Two independent runs with identical `ScenarioConfig`s and seeds produced byte-identical SHA-256 checksums across all partitions.

---

## 2. Formal Prediction Problem Definition

### 2.1 Core Definitions
- **AI-System Incident:** A contiguous time interval $[t_{\text{onset}}, t_{\text{recover}}]$ during which `is_system_incident == True` (`incident_phase in {"onset", "active", "recovery"}` while residual intensity $\alpha > \text{recovery\_completion\_threshold}$), identified by a unique `incident_id`. Telemetry-quality-only degradations (`is_telemetry_quality_event == True, is_system_incident == False`) are **not** system incidents.
- **Incident Onset ($t_{\text{onset}}$):** The first timestamp $t$ for an `incident_id` where `incident_phase in {"onset", "active"}`.
- **Incident Recovery:** The post-`incident_end` decay interval (`incident_phase == "recovery"`) ending when $\alpha \le \text{recovery\_completion\_threshold}$ (default `0.10`), transitioning back to `normal`.

### 2.2 Information Available at Prediction Time $t$
At prediction timestamp $t$, a model may **only** observe:
1. Telemetry events and `MetricSnapshot`s with $\tau \in [t - W_L, t]$ (where $W_L$ is the **feature lookback window**, e.g. `900s`).
2. Static system metadata (`baseline_config`, `thresholds_config`, `dimension_weights`).
3. No telemetry, snapshot, or ground-truth label with $\tau > t$ may be accessed.

### 2.3 Prediction Target & Early Prediction vs. Post-Onset Detection
Let $H$ be the **prediction horizon** (e.g., `300s` = 5 minutes).
- **Early Incident Prediction Target ($y_{\text{early}}(t)$):**
  $$y_{\text{early}}(t) = \mathbb{I}\left[\exists \tau \in (t, t + H] : \text{is\_system\_incident}(\tau) = \text{True}\right] \quad \text{evaluated at } t < t_{\text{onset}}$$
  A true **early prediction** fires an alert at $t_{\text{alert}} \in [t_{\text{onset}} - H, t_{\text{onset}})$ — **before** the incident has started.
- **Post-Onset Detection:** An alert firing at $t_{\text{alert}} \in [t_{\text{onset}}, t_{\text{end}}]$ detects an **already active** incident. Both are tracked, but early-prediction lead time ($t_{\text{onset}} - t_{\text{alert}} > 0$) is explicitly reported separately from post-onset detection.

---

## 3. Incident & Prediction-Window Timeline

```mermaid
flowchart LR
    LB["Lookback Window [t - W_L, t] (Observed Features)"] --> T["Prediction Time t"]
    T --> HOR["Prediction Horizon (t, t + H] (Target Window)"]
    HOR --> ON["Incident Onset t_onset"]
    ON --> ACT["Active Incident [t_onset, t_end]"]
    ACT --> REC["Recovery (alpha > threshold)"]
```

- **Feature Lookback Window ($W_L$):** `900s` (15 minutes of trailing telemetry/snapshots).
- **Prediction Horizon ($H$):** `300s` (5 minutes ahead) for primary early-prediction evaluation; configurable (`300s`, `900s`).
- **Evaluation Window ($W_E$):** `600s` (10 minutes) used by monitoring engines to aggregate `MetricSnapshot` indicators.

---

## 4. Alert-to-Incident Matching Strategy

**Rule:** Do **not** treat every timestamp inside an incident as an independent incident. Evaluation operates at **two levels**:
1. **Window-Level Ranking (PR-AUC):** Computed over continuous risk probabilities $\hat{p}(t) \in [0, 1]$ vs. binary target $y(t)$ across all valid non-embargoed evaluation timestamps.
2. **Incident-Level Event Matching (Precision, Recall, F1, Lead Time, False-Alert Rate):**
   - Consecutive alerts $\hat{p}(t) \ge \theta$ within a cooldown/coalescing gap (default `W_E = 600s`) are merged into a single **Alert Episode** $[a_{\text{start}}, a_{\text{end}}]$.
   - An Alert Episode **matches** a ground-truth incident $[t_{\text{onset}}, t_{\text{recover}}]$ if $a_{\text{start}} \in [t_{\text{onset}} - H, t_{\text{recover}}]$ (for general detection) or $a_{\text{start}} \in [t_{\text{onset}} - H, t_{\text{onset}})$ (for strict early prediction).
   - **One-to-One Matching:** Multiple alerts during the same incident count as **1 TP** (not multiple TPs). An unmatched alert outside any incident's $[t_{\text{onset}} - H, t_{\text{recover}}]$ window counts as **1 FP**.

---

## 5. Evaluation Metrics & Formulas

- **True Positive (TP):** Ground-truth incident matched by $\ge 1$ Alert Episode.
- **False Negative (FN):** Ground-truth incident with $0$ matching Alert Episodes.
- **False Positive (FP):** Alert Episode not overlapping any $[t_{\text{onset}} - H, t_{\text{recover}}]$.
- **True Negative (TN):** Normal non-incident windows with no Alert Episode.
- **Precision:** $\frac{\text{TP}}{\text{TP} + \text{FP}}$
- **Recall:** $\frac{\text{TP}}{\text{TP} + \text{FN}}$
- **F1 Score:** $\frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **PR-AUC:** Area under the Precision-Recall curve across thresholds $\theta \in [0, 1]$ at the window level.
- **False-Alert Rate (FAR):** $\frac{\text{FP}}{\text{Total Normal Hours}}$ (false alerts per monitored normal hour).
- **Incident Detection Lead Time:**
  $$\text{Lead Time} = t_{\text{onset}} - a_{\text{start}}$$
  Positive lead time ($> 0$) indicates **early prediction before onset**; negative lead time ($\le 0$) indicates **post-onset detection**. Reported as median and IQR across matched incidents.

---

## 6. Temporal Leakage Prevention Strategy

1. **Strict Causal Lookback:** Feature extraction at time $t$ queries only $\tau \in [t - W_L, t]$.
2. **Derived Purge Gap:** `SplitConfig.derived_purge_gap_seconds` $= W_L + H + W_E$ (`1800s` in default config), ensuring no lookback window, prediction horizon, or evaluation window in `val`/`test` overlaps any event in `train`/`val`.
3. **Incident Interval Isolation:** `DatasetBuilder.build` excludes any `incident_id` straddling a split boundary (`train_incident_ids`, `val_incident_ids`, `test_incident_ids` are pairwise disjoint).
4. **In-Split Windowing:** Phase 2 feature-window builders must construct sliding windows strictly within `train_events`, `val_events`, and `test_events` independently.
5. **Scaler/Normalizer Fit Isolation:** Any feature scaling or model calibration must be fit **exclusively** on `train`, never on `val` or `test`.

---

## 7. Experimental Configuration & Result Schemas

```python
class ExperimentConfig(BaseModel):
    experiment_id: str
    dataset_manifest_sha256: str
    split_config: SplitConfig
    model_family: str                 # e.g., "threshold_baseline", "random_forest", "xgboost"
    random_seed: int
    alert_threshold: float            # theta in [0, 1]
    coalesce_gap_seconds: int = 600
    calculation_version: str = "1.4.3"

class EvaluationResult(BaseModel):
    experiment_id: str
    split_name: Literal["val", "test"]
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    pr_auc: float
    false_alert_rate_per_hour: float
    early_prediction_rate: float      # fraction of matched incidents with lead_time > 0
    median_lead_time_seconds: float | None
```

---

## 8. Reproducibility Requirements

Every experiment run must persist:
1. `ExperimentConfig` JSON with `random_seed` and `calculation_version`.
2. Reference to `manifest.json` (`generator_version`, `scenario_configs`, per-split `sha256_events` and `sha256_labels`).
3. Git commit hash and `EvaluationResult` JSON.

---

## 9. Known Limitations

1. **Synthetic Trajectory Assumption:** Synthetic incidents use parameterized mathematical curves; real production telemetry may exhibit non-stationary seasonality not yet modeled.
2. **Threshold-to-ML Baseline Comparison:** Single-dimension threshold baselines will be evaluated alongside multi-dimensional temporal fusion models in Phase 2.2+ to test whether temporal fusion improves early prediction.
3. **Quality-Event Stratification:** `missing_noisy_delayed` events must be evaluated both for robustness (no false alarms) and for graceful degradation under missingness.

---

## 10. Phase 2.2 Implementation Plan (Upon Approval)

1. Implement `app/experiments/config.py` (`ExperimentConfig`, `EvaluationResult`).
2. Implement causal sliding-window feature builder (`app/experiments/windowing.py`) operating strictly within each split (`train`, `val`, `test`).
3. Implement baseline rule/threshold predictor + incident-level matcher & metrics evaluator (`app/experiments/evaluator.py`).
4. Validate end-to-end evaluation pipeline on the 24-hour benchmark dataset before introducing ML fusion models (Random Forest / XGBoost) in Phase 2.3.
