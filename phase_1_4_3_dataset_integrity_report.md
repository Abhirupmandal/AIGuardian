# AI Guardian — Milestone 1.4.3 Dataset Integrity & Ground-Truth Corrections Report

**Branch:** `fix/phase-1-4-dataset-integrity` (branched from `feat/phase-1-4-synthetic-data` @ `39b3325`)  
**Predictive Models:** None implemented (deferred to Phase 2)

---

## 1. Defects Corrected

1. **Scenario Overlap Validation & Deterministic Composition (`dataset_builder.py`):**
   - `DatasetBuilder.build` now validates all scenario pairs sharing a `system_id`. By default (`allow_scenario_composition=False`), overlapping timestamps raise `ValueError`.
   - When `allow_scenario_composition=True`, overlapping events at matching `(system_id, timestamp)` are merged deterministically (worst-case indicator merge, union of `affected_dimensions`, `source_scenario_ids` provenance, max `severity`, and combined `incident_id`).
   - Contradictory overlaps (`normal_operation` overlapping an active incident for the same system/timestamp) are rejected with `ValueError`.

2. **Dataset Split Validation (`dataset_builder.py`):**
   - Replaced silent empty/undersized splits with explicit `SplitConfig` validation (`min_train_samples`, `min_val_samples`, `min_test_samples`). Short datasets or extreme purge configurations raise descriptive `ValueError`s.

3. **Leakage-Safe Chronological Splitting & Derived Purge Gap (`dataset_builder.py`):**
   - `SplitConfig.derived_purge_gap_seconds` is computed directly from experiment parameters:
     `lookback_window_seconds + prediction_horizon_seconds + evaluation_window_seconds`.
   - Any `incident_id` interval `[min_ts, max_ts]` that straddles a `train/val` or `val/test` boundary is excluded from both sides so `train`, `val`, and `test` have strictly disjoint `distinct_incident_ids`.

4. **Ground-Truth Label Corrections (`scenarios.py`, `profiles.py`):**
   - Updated `GroundTruthLabel` with `is_system_incident`, `is_telemetry_quality_event`, `incident_phase`, `incident_id`, `source_scenario_ids`, and `severity`.
   - `missing_noisy_delayed` sets `is_telemetry_quality_event=True`, `is_system_incident=False`, `incident_phase="quality_degraded"`, `incident_id=None`.
   - Recovery scenarios maintain `incident_id` and `is_system_incident=True` during `incident_phase="recovery"` until exponential decay reaches `alpha <= recovery_completion_threshold` (default `0.10`), at which point they transition back to `normal` (`incident_id=None`, `is_system_incident=False`).

---

## 2. Dataset Split Mathematics & Assumptions

- Let $T_{\min}$ and $T_{\max}$ be the earliest and latest timestamps across all composed events, and $\Delta = T_{\max} - T_{\min}$.
- `train_cutoff` $= T_{\min} + 0.70 \Delta$, `val_cutoff` $= T_{\min} + 0.85 \Delta$.
- `purge_gap` $= W_{\text{lookback}} + H_{\text{prediction}} + W_{\text{eval}}$.
- `val_start` $= \text{train\_cutoff} + \text{purge\_gap}$, `test_start` $= \text{val\_cutoff} + \text{purge\_gap}$.
- **Assumption:** Scenarios span sufficient duration such that `val_start < val_cutoff` and each partition meets `min_*_samples`; otherwise `DatasetBuilder.build` fails fast with `ValueError`.
- **Limitation:** Downstream Phase 2 feature-windowing must still construct lookback sequences within each split independently.

---

## 3. Verification Suite Results

| Check | Command | Result |
|---|---|---|
| Backend Lint | `ruff check app tests` | Passed (`All checks passed!`) |
| Backend Types | `mypy app` | Passed (`no issues found in 50 source files`) |
| Backend Tests | `pytest -v` | **40 passed in 4.67s** (includes overlap/composition, contradiction guard, short-dataset/extreme-purge, straddling-incident isolation, separated quality vs system labels, recovery completion, SHA-256 reproducibility, and live PostgreSQL 18 persistence & concurrency) |
| Frontend Types | `npm run typecheck` | Passed |
| Frontend Tests | `npm test` | Passed (`1 passed`) |
| Frontend Build | `npm run build` | Passed (`dist/` built) |
