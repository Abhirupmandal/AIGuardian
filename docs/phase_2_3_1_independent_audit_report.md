# AI Guardian — Phase 2.3.1 Independent Research Integrity & Benchmark Audit Report

**Branch:** `feat/phase-2-3-modelling-architecture`  
**Audited Commit:** `00ad1d6a4af3859c1fbfd9184f0d1c61d6a38573`  
**Conclusion:** **APPROVED WITH MINOR CORRECTIONS**

---

## 1. Audit Scope & Files Inspected

- **Git Verification:** Confirmed branch `feat/phase-2-3-modelling-architecture`, clean working tree at audit start, and commit `00ad1d6a4af3859c1fbfd9184f0d1c61d6a38573` containing all 7 intended files (`scenarios.py`, `profiles.py`, `benchmarks.py`, `evaluator.py`, `runner.py`, `test_predictive_benchmark.py`, `phase_2_3_1_predictive_benchmark_validation_report.md`).
- **Files Inspected:** `backend/app/synthetic_lab/{scenarios.py,profiles.py,benchmarks.py,dataset_builder.py}`, `backend/app/features/{extractor.py,scaler.py}`, `backend/app/models_ml/{ablations.py,predictors.py,evaluator.py,runner.py,base.py}`, and `backend/tests/unit/test_predictive_benchmark.py`.

---

## 2. Leakage & Ground-Truth Integrity Findings

1. **Zero Ground-Truth Leakage into Features:** Confirmed that `FeatureExtractor` (`146` features) and `select_ablation_features` (`A=6`, `B=66`, `C=61`, `D=146`) operate solely on `MetricSnapshotResponse` risk scores, `indicator_coverage`, and `data_quality_score`. None of `incident_id`, `source_scenario_ids`, `is_system_incident`, `incident_phase`, `precursor_seconds`, or future onset timestamps appear in $X$.
2. **Causal Lookback & Split Isolation:** `FeatureExtractor.extract` slices `snapshots[:idx+1]` ($\tau \le t$). `events_to_snapshots` runs strictly within each split (`train`, `val`, `test`), separated by `derived_purge_gap_seconds = 1800s`, with pairwise disjoint `distinct_incident_ids`. `ImputedScaledAdapter` fits medians/means/stds exclusively on `train`.
3. **Precursor Label Integrity:** During $[t_{\text{onset}} - P, t_{\text{onset}})$ ($P \in \{300\text{s}, 600\text{s}, 900\text{s}\}$), `is_system_incident == False` and `incident_id is None`. `is_system_incident == True` begins strictly at `incident_start`. Quality-only `missing_noisy_delayed` blocks emit `is_telemetry_quality_event=True, is_system_incident=False`.

---

## 3. Evaluation-Metric Verification & Worked Example

- **Formulas Verified:**
  - `y_early(t) = 1` iff $\exists \tau \in (t, t + 300\text{s}]$ with `is_system_incident(tau) == True`.
  - **One-to-One Matching:** `coalesce_alert_episodes` merges alerts $\ge \theta$ within `600s`; each incident matches at most 1 `AlertEpisode` (`tp`, `fp`, `fn`), `lead_time = (onset_ts - ep.start_time).total_seconds()`. `lead_time > 0` is strictly early prediction; `lead_time <= 0` is post-onset detection.
- **Worked Example (`v3` Seed 101 `v3-te-01-gdrift` vs `v3-te-06-sudden`):**
  - `v3-te-01-gdrift` (`P=600s` precursor) ramps smoothly before onset; `random_forest` **D** ($\theta=0.65$) crosses threshold before `incident_start`, recording `lead_time > 0` (`early_prediction_count += 1`, median `180.0s`).
  - `v3-te-06-sudden` (`P=0s`) has flat baseline telemetry before onset; no causal alert fires before onset (`post_onset_detection_count += 1`, `post_del = 0.0s`).

---

## 4. Paired Random Forest (A vs. D) Per-Seed Comparison

| Seed | RF Ablation A (`6` feats) | RF Ablation D (`146` feats) | Early Pred Delta |
|---|---|---|---|
| `101` | F1=`1.000`, PR-AUC=`0.971`, Early=`0/6`, FAR=`0.000` | F1=`1.000`, PR-AUC=`0.985`, Early=`5/6` (med `180s`), FAR=`0.000` | **+5/6** |
| `202` | F1=`1.000`, PR-AUC=`0.970`, Early=`3/6` (med `60s`), FAR=`0.000` | F1=`1.000`, PR-AUC=`0.975`, Early=`4/6` (med `180s`), FAR=`0.000` | **+1/6** |
| `303` | F1=`1.000`, PR-AUC=`0.972`, Early=`4/6` (med `210s`), FAR=`0.000` | F1=`1.000`, PR-AUC=`0.979`, Early=`5/6` (med `300s`), FAR=`0.000` | **+1/6** |
| **Mean ± Std** | F1=`1.000 ± 0.000`, PR-AUC=`0.971 ± 0.001`, Early=`0.389 ± 0.347` | F1=`1.000 ± 0.000`, PR-AUC=`0.980 ± 0.005`, Early=`0.778 ± 0.096` | **+0.389** |

*Statistical Note:* With $N=3$ seeds and $6$ test incidents per seed, these paired gains are **descriptive**; formal statistical significance testing requires larger multi-seed / real-world cohorts.

---

## 5. Reproducibility & Test Results

- **`v2` Preservation Verified:** `dataset_v2_96h_multiseed` SHA-256 prefixes (`fe429adf2634`, `7d4e5369b108`, `44db254437f5`) are bit-for-bit unchanged.
- **`v3` Determinism Verified:** `dataset_v3_96h_predictive_multiseed` SHA-256 prefixes (`90861cb254a0`, `7300cf63d997`, `9ff11b1201e3`) are reproducible with `6` `val` and `6` `test` incidents per seed.
- **Suite Results:** `ruff check app tests` passed; `mypy app` passed (`61 source files`); `pytest -v` passed (**55 passed** including live PostgreSQL 18 persistence & concurrency tests); frontend `typecheck`, `vitest` (`1 passed`), and `vite build` passed.

---

## 6. Findings by Severity

- **Critical / High:** None.
- **Medium (Fixed in Audit):**
  - `evaluator.py::evaluate_predictions` previously computed `early_prediction_rate = early_count / tp` instead of `early_count / len(incidents)`. When `Recall < 1.0` (e.g., `logistic_regression` C seed `101` with `5/6` recall), dividing by `tp` inflated `early_prediction_rate` (`1/5 = 0.200` vs `1/6 = 0.167`). Corrected to `early_count / len(incidents)`.
- **Low / Informational:**
  - An `AlertEpisode` that begins earlier than `onset_ts - H` (e.g., at `-450s` during a `900s` precursor) and continues into `[onset_ts - H, recover_ts]` matches that incident with `lead_time > H`. This is genuinely pre-onset, but Phase 2.4+ should distinguish *in-horizon* (`0 < lt <= H`) vs *pre-horizon* (`lt > H`) alerts if strict horizon-bounded attribution is desired.

---

## 7. Final Recommendation

**APPROVED WITH MINOR CORRECTIONS** — `evaluator.py` denominator corrected and verified (`55/55` tests passing). Ready for Phase 2.4 upon user review.
