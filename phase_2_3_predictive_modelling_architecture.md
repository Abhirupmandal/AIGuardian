# AI Guardian — Phase 2.3 Predictive Risk Modelling Architecture

**Branch:** `feat/phase-2-3-modelling-architecture` (branched from `feat/phase-2-2-temporal-features` @ `66bb616`)  
**Predictive Models Implemented:** None (Architecture Design Only)  
**Research Question:** *"Can temporal fusion of multiple post-deployment AI risk indicators improve early prediction of AI-system incidents compared with rule-based and simpler monitoring approaches?"*

---

## 1. Model Architecture (`app/models_ml/`)

All candidate models implement a unified `RiskPredictor` protocol:
```python
class RiskPredictor(Protocol):
    model_family: str
    supports_native_nan: bool
    def fit(self, X: list[list[float]], y: list[int], seed: int) -> "RiskPredictor": ...
    def predict_scores(self, X: list[list[float]]) -> list[float]: ...
```
**Score Calibration Note:** Output scores $\hat{s}(t) \in [0.0, 1.0]$ are **uncalibrated risk/decision scores** (e.g., RF vote fractions or XGBoost logistic margins), not calibrated posterior probabilities. Any threshold $\theta$ is tuned on `val` for decision-making, not probability interpretation.

| Model | Feature Input | Preprocessing Adapter | Hyperparameter Tuning (on `val` only) | Missing-Data Behaviour | Reproducibility | Key Limitations |
|---|---|---|---|---|---|---|
| **1. Rule-Based Baseline** | `overall__score_latest` or `cross__max_dim_score` | None (passthrough) | Alert threshold $\theta \in [0.15, 0.85]$ | Uses available scores; `NaN` if all dims missing | Deterministic | No temporal memory; reacts only after risk rises |
| **2. Logistic Regression** | Ablation feature subset | `ImputedScaledAdapter(scale_unbounded=True)` | `C in {0.01, 0.1, 1.0, 10.0}`, `class_weight="balanced"`, L2 | Median-imputed + `__is_missing` flags | `random_state=seed`, `max_iter=1000` | Linear decision boundary; cannot model non-linear cross-dim interactions |
| **3. Random Forest** | Ablation feature subset | `ImputedScaledAdapter(scale_unbounded=False)` | `n_estimators in {100, 200}`, `max_depth in {6, 10, None}`, `min_samples_leaf in {2, 5}`, `class_weight="balanced_subsample"` | Median-imputed + `__is_missing` flags (no unnecessary scaling) | `random_state=seed`, `n_jobs=1` (for determinism) | Requires imputation; may struggle with sharp extrapolations |
| **4. XGBoost** | Ablation feature subset | `NativeNaNAdapter(supports_native_nan=True)` | `max_depth in {3, 5}`, `learning_rate in {0.05, 0.1}`, `n_estimators in {100, 200}`, `subsample=0.8`, `colsample_bytree=0.8` | Native `NaN` default split routing (no imputation/scaling) | `random_state=seed`, `nthread=1`, `scale_pos_weight` from `train` | Sensitive to small positive sample counts; requires careful depth regularization |

---

## 2. Feature Ablation Plan

To isolate the contribution of temporal feature engineering, all four models are evaluated across four **separate, controlled** feature configurations (note: **B** and **C** are distinct non-cumulative configurations) under identical splits, targets, and seeds (`[101, 202, 303]`):

| Ablation ID | Description | Exact Included Feature Names | Feature Count |
|---|---|---|---:|
| **A** | Current-State Only | `<dim>__score_latest` for all 5 dims + `overall__score_latest` | 6 |
| **B** | Current-State + Rolling Stats | **A** + `<dim>__mean_<W>s`, `<dim>__max_<W>s`, `<dim>__min_<W>s`, `<dim>__std_<W>s` ($W \in \{300, 900, 1800\}$) | 66 |
| **C** | Current-State + Temporal Changes + Trends | **A** + `<dim>__diff_1`, `<dim>__rel_change_1`, `<dim>__roc_<W>s`, `<dim>__slope_<W>s`, `<dim>__trend_dir_<W>s` ($W \in \{300, 900, 1800\}$) | 61 |
| **D** | Complete Temporal Representation | Full `FeatureExtractor` output (**A** + Rolling Stats + Temporal Changes + Trends + Volatility + Cross-Dim + Data Reliability) | 146 |

Feature ordering is strictly deterministic (`FeatureExtractor.feature_names()` order filtered by configuration), and zero ground-truth or target fields ever enter the feature matrix $X$.

---

## 3. Prediction-Target Definitions & Leakage Prevention

### 3.1 Target Formulation
- **Primary Early-Prediction Target ($H = 300\text{s}$):**
  $$y_{\text{early}}(t) = \mathbb{I}\left[\exists \tau \in (t, t + H] : \text{is\_system\_incident}(\tau) = \text{True}\right]$$
- **Regime Stratification in Evaluation:**
  1. **Early Prediction (Pre-Onset):** Predictions at $t \in [t_{\text{onset}} - H, t_{\text{onset}})$ ($\text{lead\_time} > 0$).
  2. **Post-Onset Detection:** Predictions at $t \in [t_{\text{onset}}, t_{\text{end}}]$.
  3. **Recovery Monitoring:** Predictions during `incident_phase == "recovery"`.
  4. **Telemetry-Quality Events:** `is_telemetry_quality_event == True` with `is_system_incident == False` remain negative targets ($y = 0$) to test false-alarm resistance under noisy/missing data.

### 3.2 Leakage Safeguards
- **Input Exclusion:** `GroundTruthLabel` fields (`incident_id`, `scenario_id`, `source_scenario_ids`, `is_system_incident`, `is_telemetry_quality_event`, `incident_phase`, `severity`) are **never** included in $X$.
- **Strict Causality:** `FeatureExtractor` uses only $\tau \le t$ within the current split.
- **Train-Only Fitting:** `ImputedScaledAdapter`, `scale_pos_weight`, and model weights are fit **exclusively** on `train`.
- **Untouched Test Split:** Hyperparameters and alert thresholds $\theta$ are selected on `val` only; `test` is evaluated once per frozen model configuration.

---

## 4. Training, Validation & Reproducibility Procedure

```mermaid
flowchart LR
    DS["dataset_v2_96h_multiseed (Seeds 101, 202, 303)"] --> SNAP["Generate MetricSnapshots per Split"]
    SNAP --> FEAT["FeatureExtractor.extract() per Split"]
    FEAT --> PREP["Adapter.fit(train) -> transform(val, test)"]
    PREP --> TUNE["Train Candidates & Select (hyperparams, theta) on val"]
    TUNE --> TEST["Single Frozen Evaluation on test"]
    TEST --> ART["Save Model Artifact + ExperimentResult + Manifest SHA-256"]
```

- **Class Imbalance:** Handled via `class_weight="balanced"` (Logistic), `"balanced_subsample"` (RF), and `scale_pos_weight = n_neg_train / max(n_pos_train, 1)` (XGBoost).
- **Threshold Selection:** $\theta \in \{0.10, 0.15, \dots, 0.90\}$ selected on `val` maximizing **incident-level F1** (tie-broken by `val` PR-AUC).
- **Serialization:** Persist `ModelArtifact` (`model.joblib` + `metadata.json` containing `model_family`, `ablation_id`, `seed`, `hyperparameters`, `alert_threshold`, `feature_names`, `manifest_sha256`, `git_commit`).

---

## 5. Evaluation Methodology & Statistical Reporting

Following [`phase_2_1_experimental_protocol.md`](file:///F:/Github/AIGuardian/phase_2_1_experimental_protocol.md):
- **Time-Step Metrics:** Window-level PR-AUC across $\theta \in [0, 1]$ (note: correlated time steps within one incident are **never** counted as independent incidents for P/R/F1).
- **Incident-Level Metrics:** Consecutive alerts $\hat{s}(t) \ge \theta$ within `coalesce_gap_seconds = 600s` merge into one **Alert Episode**, matched one-to-one against ground-truth incidents:
  - Precision, Recall, F1, False-Alert Rate (`FP / normal_hours`), Early Prediction Rate (`fraction with lead_time > 0`), and Median/IQR Incident Detection Lead Time ($t_{\text{onset}} - a_{\text{start}}$).
- **Multi-Seed Aggregation (`[101, 202, 303]`):**
  - Report per-seed tables, `mean ± std` across seeds, exact incident counts (`14` train / `6` val / `6` test per seed), and category breakdowns.
  - **Statistical Caution:** With $N = 3$ seeds and $6$ test incidents per seed, parametric Gaussian confidence intervals are **not** statistically justified; paired per-seed comparisons and non-parametric ranges (`min–max` / IQR) will be reported honestly without over-claiming superiority.

---

## 6. Testing Strategy & Known Limitations

### Testing Strategy (`tests/unit/test_modelling_pipeline.py`)
1. **Contract & Leakage Tests:** Assert `GroundTruthLabel` columns are absent from $X$; verify `test` data is never passed to `fit()` or threshold tuning.
2. **Ablation Integrity:** Verify exact feature counts (`6`, `66`, `61`, `146`) and determinism under fixed seeds.
3. **Evaluator Correctness:** Verify one-to-one Alert Episode matching (10 consecutive alerts during 1 incident = `1 TP`, not `10 TP`), FAR math, and positive vs. negative lead-time calculation.

### Known Limitations
1. **Synthetic Evaluation:** Results on `dataset_v2_96h_multiseed` validate temporal fusion under controlled synthetic dynamics and do not yet prove generalization to real production telemetry.
2. **Dependency Additions Needed in Phase 2.3 Implementation:** `scikit-learn` and `xgboost` (and `joblib`) will need to be added to `backend/pyproject.toml` once this architecture is approved.
