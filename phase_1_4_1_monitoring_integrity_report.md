# AI Guardian — Milestone 1.4.1 Monitoring Integrity Report

**Branch:** `fix/phase-1-3-monitoring-integrity` (branched from `feat/phase-1-3-telemetry-contracts` @ `a0af6ff`)  
**Alembic Migration:** `0003_monitoring_integrity` (applied on live PostgreSQL 18 Alpine)

---

## 1. Measurement Availability vs. Statistical Confidence

- **Fix Applied:** Removed `confidence = availability_ratio` across all five primary monitoring engines (`DriftEngine`, `PerformanceEngine`, `FairnessEngine`, `SecurityEngine`, `OperationalHealthEngine`) and `DimensionEvaluation` / `DimensionScoreSummary`.
- **Reliability Field Semantics:**
  - `measurement_availability`: Per-dimension coverage object (`available_indicators`, `expected_indicators`, `availability_ratio`, `missing_indicators`).
  - `indicator_coverage` (`float`, `[0.0, 1.0]`): Explicit ratio of available indicators to expected indicators in the dimension.
  - `confidence` (`float | None`): Exposed as `None` (unavailable) because deterministic threshold-based engines without distributional sample-size models cannot justify statistical certainty.
  - `data_quality_score` (`float`, `[0.0, 1.0]`): Event/window reliability score combining completeness, dimension coverage, validity, freshness, and timestamp consistency.

---

## 2. Concurrent Duplicate Idempotency

- **Idempotency Scope:** `(system_id, client_event_id)` where `client_event_id IS NOT NULL`.
- **Why Not `payload_hash` Uniqueness:** Identical metric payloads emitted at different times or without a client-supplied `event_id` are valid telemetry and are no longer falsely flagged as duplicates.
- **Atomic Enforcement:**
  - Migration `0003_monitoring_integrity` replaced the non-unique `idx_telemetry_client_event_id` index with partial unique index `uq_telemetry_system_client_event_id` on `(system_id, client_event_id) WHERE client_event_id IS NOT NULL`.
  - `TelemetryRepository.insert_idempotent` uses `ON CONFLICT (system_id, client_event_id) WHERE client_event_id IS NOT NULL DO NOTHING RETURNING id` (PostgreSQL and SQLite).
  - Duplicate attempts are rejected atomically, never persisted as accepted events, excluded from all engine/snapshot calculations (`SnapshotService` also filters `is_duplicate=True` as defense-in-depth), and preserved in `TelemetryIngestResponse` (`duplicate_count`, `is_duplicate=True`) and structured warning logs.
- **Concurrency Verification:** `test_live_postgres_concurrent_duplicate_idempotency` fired 5 concurrent `POST /api/v1/telemetry/ingest` requests with the same `(system_id, client_event_id)` against PostgreSQL 18 and verified `total_accepted == 1`, `total_dups == 4`, and `persisted_count == 1`.

---

## 3. Configurable Outlier Clipping

- **Fix Applied:**
  - `DriftEngine`: Reads `drift_psi_outlier_upper` from `thresholds_config` (default `2.0`).
  - `PerformanceEngine`: Reads `performance_latency_outlier_upper_ms` from `thresholds_config` (default `10.0 * latency_sla_ms`).
- **Validation & Reproducibility:** `SystemCreate` rejects non-finite or `<= 0.0` threshold values with `422`. Both applied bounds are recorded in `normalization_metadata[dimension]["thresholds"]` and `normalization_metadata["_config_snapshot"]` on every `MetricSnapshot`.

---

## 4. Verification Suite Results

| Check | Command | Result |
|---|---|---|
| Alembic Migration | `alembic upgrade head` | Applied `0003_monitoring_integrity` on live PostgreSQL 18 |
| Backend Lint | `ruff check app tests` | Passed (`All checks passed!`) |
| Backend Types | `mypy app` | Passed (`no issues found in 46 source files`) |
| Backend Tests | `pytest -v` | **26 passed in 1.43s** (includes live PostgreSQL persistence & 5-way concurrency tests) |
| Frontend Types | `npm run typecheck` | Passed |
| Frontend Tests | `npm test` | Passed (`1 passed`) |
| Frontend Build | `npm run build` | Passed (`dist/` built) |
