# AI Guardian — Phase 1.3 Telemetry Contracts & Metric Snapshot Engineering Report

**Branch:** `feat/phase-1-3-telemetry-contracts` (branched from `feat/phase-1-2-foundation` @ `0dccc8d`)  
**PostgreSQL Migration:** `0002_phase_1_3_contracts` (applied on live PostgreSQL 18 Alpine)

---

## 1. Architecture Preservation
The five primary monitoring dimensions remain unchanged:
1. `drift` — `DriftEngine`
2. `performance` — `PerformanceEngine`
3. `fairness` — `FairnessEngine`
4. `security` — `SecurityEngine`
5. `operational_health` — `OperationalHealthEngine`

`SafetyEngine` remains an optional auxiliary capability (`app/engines/safety.py`), and governance policy evaluation remains separated in `app/governance/policy.py`. No predictive ML models (XGBoost, Random Forest) or SHAP modules were introduced.

---

## 2. Telemetry Data Contract (`schema_version = "1.1.0"`)
Implemented in `backend/app/schemas/telemetry.py` and `backend/app/services/batch_adapter.py`:
- **Required:** `system_id` (UUID), `timestamp` (UTC; rejects future timestamps `> now + 300s`), `schema_version` (semver `^\d+\.\d+\.\d+$`), `source` (`live|synthetic|csv_batch|json_batch`), `metrics` (≥ 1 dimension).
- **Optional / Provenance:** `event_id` (client UUID for idempotency), `model_info` (`model_id`, `model_version`), `source_info` (`source_type`, `collector_id`, `channel`), `context` (`environment`, `region`, `deployment_id`, `tags`).
- **Batch Compatibility:** `parse_flat_record` in `app/services/batch_adapter.py` maps flat CSV/JSON rows into `TelemetryIngestItem` for future batch pipelines.

---

## 3. Five Monitoring Engine Contracts & Normalization Specification
Implemented in `backend/app/engines/normalization.py`, `base.py`, and each engine (`v1.1.0`):
- **Drift (`drift`):** `feature_psi` (`≥0`, Winsorized at `2.0`), `prediction_drift_js` (`[0,1]`), `covariate_shift_score` (`[0,1]`). Formula: `mean(clip01(psi/psi_crit), clip01(js/0.50), clip01(cov/0.60))`.
- **Performance (`performance`):** `accuracy` (`[0,1]`), `latency_p95_ms` (`≥0` ms, Winsorized at `10x SLA`), `error_rate` (`[0,1]`), `avg_confidence` (`[0,1]`).
- **Fairness (`fairness`):** `demographic_parity_diff` (`[0,1]`), `equalized_odds_diff` (`[0,1]`), `disparate_impact_ratio` (`[0,2]`, four-fifths rule `<0.80` flagged).
- **Security (`security`):** `prompt_injection_rate`, `adversarial_evasion_rate`, `data_exfiltration_attempt_rate`, `unauthorized_access_rate` (`[0,1]`).
- **Operational Health (`operational_health`):** `availability_ratio`, `cpu_saturation_ratio`, `memory_saturation_ratio`, `dependency_timeout_rate` (`[0,1]`).

Each engine outputs `measurement_availability` (`available_indicators`, `expected_indicators`, `availability_ratio`, `missing_indicators`), `outliers_clipped`, `confidence = availability_ratio`, and `normalization_metadata`. Missing measurements are never coerced to `0.0`.

---

## 4. Metric Snapshot Schema (`schema_version = "1.3.0"`) & Migration `0002`
Implemented in `backend/app/models/snapshot.py`, `backend/app/schemas/snapshot.py`, `backend/app/services/snapshot_service.py`, and `backend/alembic/versions/0002_phase_1_3_contracts.py`:
- **Reproducibility Fields:** `schema_version`, `calculation_version`, `dimension_weights`, `data_quality_score`, `missing_dimensions`, `measurement_availability`, `normalization_metadata`, `source_event_ids`, `engine_versions`.
- **Weighting Policy:** Default equal weights (`0.20` each) serve as an uncalibrated baseline assumption—not a claim of domain optimality—and per-system overrides in `thresholds_config` are validated (`[0.0, 1.0]`, sum `1.0 ± 0.01` when all 5 weights are provided).

---

## 5. Data Quality & Reliability Framework
Implemented in `backend/app/services/quality_scorer.py` and `backend/app/repositories/telemetry_repo.py`:
- Detects missing measurements (`missing_fields`), non-finite/out-of-range values (`422`), stale telemetry (`> 3600s`), duplicate events (`client_event_id` or SHA-256 `payload_hash` across batch and DB), inconsistent/non-monotonic batch timestamps, and incomplete dimension coverage (`covered_dimensions / 5`).
- `SnapshotService` propagates `low_quality_warning=True` whenever `avg_quality_score < 0.60`, `has_degraded_dimensions=True`, or `duplicate_events > 0`.

---

## 6. Verification Results

| Check | Command | Result |
|---|---|---|
| Alembic Migration | `alembic upgrade head` | Applied `0002_phase_1_3_contracts` on live PostgreSQL 18 |
| Backend Lint | `ruff check app tests` | Passed (`All checks passed!`) |
| Backend Types | `mypy app` | Passed (`no issues found in 46 source files`) |
| Backend Tests | `pytest -v` | **25 passed in 1.36s** (includes `test_live_postgres_telemetry_and_snapshot_reproducibility`) |
| Frontend Types | `npm run typecheck` | Passed |
| Frontend Tests | `npm test` | Passed (`1 passed`) |
| Frontend Build | `npm run build` | Passed (`dist/` built) |
