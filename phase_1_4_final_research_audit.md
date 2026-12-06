# AI Guardian — Milestone 1.4 Final Research Audit

**Repository:** `https://github.com/Abhirupmandal/AIGuardian.git`  
**Audited Commits:**
- Monitoring Integrity (Milestone 1.4.1): `e39b9bce863f09ca21aa02453b96d223917fda31` (`fix/phase-1-3-monitoring-integrity`)
- Synthetic Data Generator (Milestone 1.4.2): `ec42128db74afd70f25d405a8ba5c72e044c9dc4` (`feat/phase-1-4-synthetic-data`)

---

## 1. Confirmed Findings

### 1.1 Monitoring Integrity (Milestone 1.4.1)
1. **Confidence vs. Measurement Availability:** Confirmed fixed across all 5 primary monitoring engines (`DriftEngine`, `PerformanceEngine`, `FairnessEngine`, `SecurityEngine`, `OperationalHealthEngine`). Every engine exposes `indicator_coverage = availability_ratio` (`[0.0, 1.0]`) and sets `confidence = None` when statistical sample-size certainty cannot be justified.
2. **Duplicate Exclusion & Concurrency:** Confirmed fixed. `0003_monitoring_integrity` enforces a partial unique index `uq_telemetry_system_client_event_id` on `(system_id, client_event_id) WHERE client_event_id IS NOT NULL`. `TelemetryRepository.insert_idempotent` uses `ON CONFLICT ... DO NOTHING RETURNING id`. `test_live_postgres_concurrent_duplicate_idempotency` verified 5 concurrent `POST /api/v1/telemetry/ingest` requests against PostgreSQL 18 resulted in `1` persisted row and `4` rejected duplicates. `SnapshotService` excludes `is_duplicate=True` events from all calculations.
3. **Configurable Clipping & Reproducibility:** Confirmed fixed. `drift_psi_outlier_upper` and `performance_latency_outlier_upper_ms` are configurable via `thresholds_config`, validated (`> 0.0`, finite), and persisted inside `normalization_metadata` on every `MetricSnapshot`.

### 1.2 Synthetic Scenario Realism (Milestone 1.4.2)
Empirical execution of all 10 `IncidentCategory` scenarios (`seed=42`, `30` events, `incident=[10m, 20m]`, `severity=high`) confirmed:
- `normal_operation`: `inc=0, rec=0, psi_norm=0.052` (stationary baseline).
- `gradual_data_drift`: `inc=11, rec=9, psi_norm=0.044 -> psi_act=0.220` (linear ramp).
- `sudden_data_drift`: `inc=11, rec=9, psi_norm=0.039 -> psi_act=0.401` (step jump).
- `combined_multi_dimensional`: `inc=11, rec=9, psi_norm=0.049 -> psi_act=0.379` (cascading onset across `drift`, `performance`, `operational_health`).
- `recovery_period`: `inc=11, rec=9, psi_norm=0.048 -> psi_act=0.406` followed by exponential half-life decay.
- `model_performance_degradation`, `fairness_violation`, `security_anomaly`, `operational_degradation`: each elevates only its targeted dimension(s) while keeping `drift` near baseline (`0.043–0.048`).
- `missing_noisy_delayed`: applies MCAR indicator dropout, Gaussian noise (`psi_norm=0.087`), and arrival delay metadata (`context.tags["arrival_delay_seconds"]`).

### 1.3 Ground-Truth Integrity
- `GroundTruthLabel` is strictly separated from `TelemetryIngestItem.metrics` (no label fields appear in `raw_metrics`).
- `is_incident` is `True` exclusively during `phase in ("onset", "active")` and `False` during `normal` and `recovery`.

### 1.4 Reproducibility
- `DatasetBuilder.build` with identical `ScenarioConfig` + `seed` produces byte-identical JSONL outputs and identical `sha256_events` / `sha256_labels` checksums across `train`, `val`, and `test` splits (`test_dataset_builder_determinism_and_purge_gap_anti_leakage`).
- `manifest.json` records `generator_version`, `generated_at`, `purge_gap_seconds`, `split_ratios`, full `scenario_configs`, and per-split SHA-256 checksums.

---

## 2. Identified Defects & Edge Cases

1. **Defect — Multi-Scenario Overlapping Events for Same `system_id` (`dataset_builder.py`):**
   - When `DatasetBuilder.build([cfg1, cfg2])` receives two scenarios sharing the same `system_id` and overlapping timestamps, it concatenates and sorts them without deduplicating or composing them, producing two events at the same timestamp with potentially contradictory `is_incident` labels.
2. **Defect — Empty Validation Split Without Error (`dataset_builder.py`):**
   - If `total_span * 0.15 < purge_gap_seconds`, `val_cutoff < val_start`, silently producing an empty `val_events == []` split instead of raising a `ValueError`.
3. **Minor Edge Case — `MISSING_NOISY_DELAYED` Incident Labeling (`profiles.py`):**
   - `MISSING_NOISY_DELAYED` marks `is_incident=True` during `[incident_start, incident_end]` even though only quality perturbations (not risk-dimension degradation) are applied, which could confuse risk-detection models if mixed with risk-incident labels without filtering by `affected_dimensions`.

---

## 3. Leakage Audit & Research Limitations

1. **Purge Gap Not Automatically Derived from Experimental Horizon:**
   - `purge_gap_seconds` (default `3600s`) is a caller-supplied parameter rather than computed automatically from `evaluation_window_seconds + prediction_horizon_seconds`.
2. **Incident Intervals Straddling Split Cutoffs:**
   - If a single long incident `[incident_start, incident_end]` spans across `train_cutoff` into `val_start` (wider than `purge_gap_seconds`), `train` and `val` could observe different portions of the same incident regime.
3. **Downstream Windowing Responsibility:**
   - `DatasetBuilder` splits raw event sequences. Phase 2 feature-window builders must construct lookback windows and prediction horizons **within each split independently** so no lookback window crosses a split boundary.
4. **Recovery Labeling Threshold:**
   - Immediately after `incident_end`, `phase="recovery"` sets `is_incident=False` and `true_severity=LOW` even while exponential decay still leaves elevated metric values; Phase 2 evaluation should optionally mask or separately stratify `phase == "recovery"` windows.
5. **Simulated Delay Representation:**
   - `missing_noisy_delayed` records `arrival_delay_seconds` in `context.tags` rather than shifting a separate `ingested_at` field on `TelemetryIngestItem`.

---

## 4. Recommended Corrections (Before Phase 2 Model Training)

1. **Enforce Split Non-Emptiness & Incident Isolation in `DatasetBuilder`:** Raise `ValueError` if `val_events` or `test_events` is empty, and add a helper `derive_purge_gap(window_seconds, horizon_seconds)` plus a check rejecting overlapping same-`system_id` scenarios with conflicting labels.
2. **Stratify Recovery & Quality-Only Scenarios in Evaluation:** Exclude or separately tag `recovery` and `missing_noisy_delayed` events when computing Precision, Recall, F1, PR-AUC, False-Alert Rate, and Lead Time in Phase 2.
3. **Merge `fix/phase-1-3-monitoring-integrity` and `feat/phase-1-4-synthetic-data`:** Consolidate Phase 1.4 branches cleanly before branching for Phase 2.

---

## 5. Phase 2 Readiness Assessment

**Verdict: READY FOR PHASE 2 (with minor `DatasetBuilder` guardrails recommended above).**

- **Monitoring Foundation:** All 5 primary dimensions, PostgreSQL 18 persistence, atomic concurrent idempotency, configurable outlier clipping, and reproducible `MetricSnapshot` (`1.3.0`) contracts are verified (`38` backend tests + `1` frontend test passing).
- **Synthetic Data Foundation:** Deterministic, checksummed, chronologically ordered `70/15/15` datasets with `GroundTruthLabel` separation are operational and verified across all 10 incident categories.

Awaiting your approval before beginning Phase 2 implementation.
