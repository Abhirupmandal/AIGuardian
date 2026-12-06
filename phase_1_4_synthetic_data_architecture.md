# AI Guardian — Phase 1.3 Architecture Review & Phase 1.4 Synthetic Data Architecture

**Reviewed Branch:** `feat/phase-1-3-telemetry-contracts`  
**Reviewed Commit:** `a0af6ffcae9616808768f42226037dec989da8a9`

---

## PART A — Phase 1.3 Architecture Audit

### A.1 Audit Findings by Criterion

#### 1. Measurement Availability vs. Statistical Confidence
- **Status:** **Confirmed Defect (Semantic Conflation)**
- **Observation:** In `drift.py`, `performance.py`, `fairness.py`, `security.py`, and `operational_health.py`, each engine sets `confidence = float(availability["availability_ratio"])`.
- **Issue:** `availability_ratio` (`available_indicators / expected_indicators`) measures **indicator completeness**, not statistical confidence. A window with `sample_count = 1` or `low_quality_warning = True` still reports `confidence = 1.0` if all 3–4 indicator fields are present.
- **Remediation:** Rename/expose `indicator_coverage = availability_ratio` explicitly, and compute `confidence` as a function of sample count, indicator coverage, and `avg_quality_score` (or set `confidence` to `None` until statistical sample-size bounds are defined).

#### 2. Outlier Clipping Configurability & Traceability
- **Status:** **Confirmed Minor Defect (Hardcoded Bounds)** + **Recommendation**
- **Observation:** `DriftEngine` hardcodes `upper=2.0` on `feature_psi` and `PerformanceEngine` hardcodes `upper=latency_sla_ms * 10.0`. `outliers_clipped` is recorded in `dimension_details[dim]["outliers_clipped"]`, and `psi_outlier_upper` is recorded in `normalization_metadata["drift"]`.
- **Issue:** Bounds are not configurable per AI system in `thresholds_config`, and `PerformanceEngine` does not record `latency_outlier_upper` in `normalization_metadata["performance"]`.

#### 3. Duplicate-Event Idempotency & Concurrency
- **Status:** **Confirmed Defect (TOCTOU Race & Mean Skew)**
- **Observation:** `TelemetryEvent` defines non-unique indexes (`idx_telemetry_client_event_id`, `idx_telemetry_payload_hash`). `_persist_batch` in `api/v1/telemetry.py` queries existing duplicates (`SELECT`) before `add_many` (`INSERT`), still inserts duplicate rows with `is_duplicate=True`, and `SnapshotService` passes all rows (including duplicates) into engine mean calculations.
- **Issue:**
  1. Concurrent requests with the same `client_event_id` can both pass the `SELECT` check before either commits (TOCTOU race).
  2. Duplicate events remain in the evaluated window and skew arithmetic means in the five engines.
- **Remediation:** Add a partial unique index on `(system_id, client_event_id) WHERE client_event_id IS NOT NULL` (or `ON CONFLICT DO NOTHING` / `409`), and filter out `is_duplicate=True` events when `SnapshotService` builds `raw_events`.

#### 4. Historical Snapshot Reproducibility
- **Status:** **Verified with Minor Gap**
- **Observation:** `MetricSnapshot` persists `schema_version`, `calculation_version`, `dimension_weights`, `normalization_metadata`, `engine_versions`, and `source_event_ids`. `TelemetryEvent.raw_metrics` is immutable.
- **Recommendation:** Add a `replay_snapshot(snapshot_id)` service method and persist `baseline_config` / `thresholds_config` at the top level of `normalization_metadata` even when a dimension has `insufficient_data`.

#### 5. Missing Dimensions & Low-Quality Telemetry Handling
- **Status:** **Verified Safe**
- **Observation:** Missing dimensions return `risk_score=None`, `status="insufficient_data"`, and populate `missing_dimensions`; they are never coerced to `0.0` risk. `low_quality_warning=True` is propagated when `avg_quality_score < 0.60`, `has_degraded_dimensions=True`, or `duplicate_events > 0`.

#### 6. Five Monitoring Engine Calculations
- **Status:** **Verified Meaningful (No Placeholders)**
- **Observation:** All five engines (`DriftEngine`, `PerformanceEngine`, `FairnessEngine`, `SecurityEngine`, `OperationalHealthEngine`) implement domain-specific normalization formulas against configurable baselines/thresholds with zero hardcoded mock outputs.

---

## PART B — Phase 1.4 Synthetic Telemetry & Incident-Generation Architecture

### B.1 Generator Architecture (`backend/app/synthetic_lab/`)
To avoid polluting production ingestion code while remaining reusable by tests and APIs, Phase 1.4 will introduce a deterministic `synthetic_lab` package:
- `scenarios.py`: `ScenarioConfig` Pydantic v2 contract and validation.
- `profiles.py`: Mathematical trajectory generators (stationary baseline, linear/sigmoid drift, step shift, correlated performance/operational degradation, Poisson security bursts, exponential recovery, MCAR/MAR missingness, Gaussian noise, and delayed timestamps).
- `labeling.py`: Ground-truth interval & per-event label emitter.
- `dataset_builder.py`: Chronological sequence assembler, leakage-free train/val/test splitter, and `DatasetManifest` exporter.

```mermaid
flowchart LR
    CFG["ScenarioConfig (Seed, System, Window, Taxonomy)"] --> PROF["Trajectory & Noise Generators"]
    PROF --> SEQ["Chronological Telemetry Sequence"]
    CFG --> LBL["Ground-Truth Interval & Event Labeler"]
    SEQ --> SPLIT["Temporal Splitter (Train / Purge / Val / Purge / Test)"]
    LBL --> SPLIT
    SPLIT --> MAN["DatasetManifest + Checksums (JSONL / CSV)"]
    SEQ -->|"Optional Integration"| API["POST /api/v1/telemetry/ingest"]
```

### B.2 Incident Taxonomy (All 10 Required Categories)

| # | Category | Affected Dimensions | Trajectory Shape | Default Recovery |
|---|---|---|---|---|
| 1 | `normal_operation` | None | Stationary bounded noise around healthy baselines | N/A |
| 2 | `gradual_data_drift` | `drift` | Linear/sigmoid ramp of `feature_psi` & `covariate_shift` | Step or gradual decay |
| 3 | `sudden_data_drift` | `drift` | Step-function jump at `incident_start` | Step or exponential decay |
| 4 | `model_performance_degradation` | `performance` | Correlated `accuracy` drop, `latency_p95_ms` tail spike, `error_rate` rise | Exponential decay |
| 5 | `fairness_violation` | `fairness` | `demographic_parity_diff` & `equalized_odds_diff` rise; `disparate_impact_ratio < 0.80` | Gradual policy/retrain recovery |
| 6 | `security_anomaly` | `security` | Bursty Poisson spikes in `prompt_injection_rate`, `evasion`, `exfiltration` | Rapid mitigation drop |
| 7 | `operational_degradation` | `operational_health` | `cpu/memory_saturation` ramp, `availability_ratio` dip, `dependency_timeout_rate` spike | Exponential decay |
| 8 | `combined_multi_dimensional` | `drift` + `performance` + `operational_health` (configurable) | Cascading onset (e.g., drift at `t0`, performance at `t0 + lag`, saturation at `t0 + 2*lag`) | Staggered recovery |
| 9 | `recovery_period` | Any active incident dimension | Exponential decay `v(t) = baseline + (peak - baseline) * exp(-dt / half_life)` | Configurable `half_life_seconds` |
| 10 | `missing_noisy_delayed` | Any / All | MCAR/MAR indicator dropout, additive Gaussian noise, timestamp delay/jitter | Restored completeness |

### B.3 Scenario Configuration Schema (`ScenarioConfig`)
```python
class ScenarioConfig(BaseModel):
    scenario_id: str                       # Unique scenario identifier
    category: IncidentCategory             # Enum of the 10 taxonomy categories
    seed: int                              # Deterministic RNG seed
    system_id: uuid.UUID                   # Target AI system UUID
    start_time: datetime                   # Sequence start (UTC)
    end_time: datetime                     # Sequence end (UTC)
    step_seconds: int = 60                 # Sampling cadence
    incident_start: datetime | None        # Ground-truth onset timestamp
    incident_end: datetime | None          # Ground-truth end of active incident
    affected_dimensions: list[DimensionName]
    severity: RiskLevel                    # Expected peak severity (low|medium|high|critical)
    ground_truth_labels: GroundTruthSpec   # Expected incident_type & threshold expectations
    expected_monitoring_behavior: str      # Expected engine findings & alert behavior
    recovery_characteristics: RecoverySpec | None  # type (none|step|exponential), half_life_seconds
    quality_perturbation: QualityPerturbationSpec | None  # dropout_rate, noise_std, max_delay_seconds
```

### B.4 Ground-Truth Labeling Design
Each generated telemetry event `t` carries an accompanying `GroundTruthLabel` record (kept separate from `raw_metrics` so no label leaks into telemetry inputs):
- `event_index`, `timestamp`, `scenario_id`, `system_id`
- `is_incident: bool` (`True` during `[incident_start, incident_end]`)
- `phase: Literal["normal", "onset", "active", "recovery"]`
- `incident_category: str | None`
- `affected_dimensions: list[DimensionName]`
- `true_severity: RiskLevel`

**Future Evaluation Metrics Enabled:**
- **Classification / Detection:** Precision, Recall, F1, PR-AUC (comparing predicted snapshot `risk_level >= high` or risk score against `is_incident`).
- **Operational:** False-Alert Rate (`false_positives / normal_windows`) and **Incident Detection Lead Time** (`first_detected_alert_timestamp - incident_start`).

---

## PART C — Research Dataset & Anti-Leakage Strategy

1. **Chronological Sequencing:** All sequences are strictly monotonic (`t_0 < t_1 < ... < t_n`) per `system_id` (unless `missing_noisy_delayed` explicitly tests delayed arrival).
2. **Temporal Train / Validation / Test Splitting:**
   - Default chronological split: **70% Train / 15% Validation / 15% Test** by time.
   - **Purge / Embargo Gap (`purge_gap_seconds`):** A mandatory gap (e.g., `>= 2 * evaluation_window_minutes`) between `train_end` and `val_start`, and between `val_end` and `test_start`. Any incident interval straddling a boundary is excluded or shifted so zero incident correlation leaks across splits.
   - **Independent RNG Streams:** Each split/scenario uses `SeedSequence([global_seed, split_index, scenario_hash])` so modifying test scenarios never alters training sequences.
3. **Reproducibility Manifest (`DatasetManifest`):** Persists `generator_version`, `seed`, `split_boundaries`, `purge_gap_seconds`, `scenario_configs`, and SHA-256 checksums of output files.

---

## PART D — Testing Strategy & Implementation Milestones

### Testing Strategy
- **Determinism:** Same `ScenarioConfig` + `seed` produces byte-identical telemetry and labels.
- **Taxonomy Fidelity:** All 10 categories produce expected metric trajectories and trigger expected monitoring engines.
- **Anti-Leakage:** Automated assertions verifying `max(train.ts) + purge_gap <= min(val.ts)`, `max(val.ts) + purge_gap <= min(test.ts)`, and zero shared `incident_id` across splits.
- **Label Separation:** Ground-truth labels never appear inside `TelemetryIngestItem.metrics`.

### Proposed Phase 1.4 Implementation Milestones
1. **Milestone 1.4.1 (Audit Defect Fixes):** Fix `confidence` vs `indicator_coverage`, configurable outlier bounds, and concurrent duplicate idempotency (`feat/phase-1-4-synthetic-data`).
2. **Milestone 1.4.2 (Core Synthetic Lab):** Implement `ScenarioConfig`, all 10 trajectory profiles, and `GroundTruthLabel` emitter.
3. **Milestone 1.4.3 (Dataset Builder & Anti-Leakage Splitter):** Implement chronological `DatasetBuilder`, purge-gap splitter, and `DatasetManifest` export.
4. **Milestone 1.4.4 (Verification & Report):** Add unit + PostgreSQL integration tests and deliver `phase_1_4_verification_report.md`.
