# AI Guardian — Phase 1.2 Architecture Correction & Verification Report

**Branch:** `feat/phase-1-2-foundation`  
**Verified Code Commit:** `4c0fa7bb60d513b6c7eb6682173c560917d51628` (`4c0fa7b`)  
**Previous Foundation Commit:** `314314d` (from `main` bootstrap `7fa6c4c`)

---

## 1. Corrected Architecture

### Five Primary Monitoring Dimensions
The monitoring registry (`backend/app/engines/base.py::build_default_registry`) now registers the exact five primary dimensions:

| # | Dimension Key | Engine Class | Responsibility |
|---|---|---|---|
| 1 | `drift` | `DriftEngine` | Input feature PSI, prediction JS divergence, covariate shift |
| 2 | `performance` | `PerformanceEngine` | Accuracy drop vs baseline, p95 latency vs SLA, error rate, confidence |
| 3 | `fairness` | `FairnessEngine` | Demographic parity diff, equalized odds diff, disparate impact (0.80 rule) |
| 4 | `security` | `SecurityEngine` | Prompt injection rate, adversarial evasion, data exfiltration attempts, unauthorized access |
| 5 | `operational_health` | `OperationalHealthEngine` | Service availability ratio, CPU saturation, memory saturation, dependency timeout rate |

### Separated Capabilities
- **Governance / Policy Layer (`backend/app/governance/policy.py`):** Removed `GovernanceEngine` from `app/engines/`. Organizational policy checks (`evaluate_snapshot_policy`) now run as an explicit post-evaluation policy layer against the completed `MetricSnapshot` (`CRITICAL_TIER_RISK_THRESHOLD_EXCEEDED`, `MANDATORY_INCIDENT_REVIEW_REQUIRED`, `DEGRADED_TELEMETRY_AUDIT_FLAG`) and are recorded in `data_quality_summary`.
- **Auxiliary Safety Capability (`backend/app/engines/safety.py`):** Retained as an optional standalone monitor (`SafetyEngine`) outside the 5 primary `DimensionName` engines for toxicity, hallucination, guardrail trigger, and OOD anomaly tracking.

---

## 2. Files Changed (Correction Pass)

- **Added:**
  - `backend/app/engines/security.py`
  - `backend/app/engines/operational_health.py`
  - `backend/app/governance/__init__.py`
  - `backend/app/governance/policy.py`
- **Removed:**
  - `backend/app/engines/governance.py`
- **Modified:**
  - `backend/app/core/exceptions.py` (JSON-safe `RequestValidationError` serialization via `jsonable_encoder`, `HTTP_422_UNPROCESSABLE_CONTENT`)
  - `backend/app/engines/base.py`, `backend/app/engines/safety.py`
  - `backend/app/schemas/common.py`, `backend/app/schemas/system.py`, `backend/app/schemas/telemetry.py`
  - `backend/app/services/quality_scorer.py`, `backend/app/services/synthetic_service.py`, `backend/app/services/snapshot_service.py`
  - `backend/tests/unit/test_engines.py`, `backend/tests/integration/test_api_workflow.py`
  - `frontend/src/types/api.ts`, `frontend/src/App.tsx`, `frontend/src/tests/App.test.tsx`

---

## 3. Monitoring Engine Implementation Details

All five engines implement `MonitoringEngine` (`Protocol`) in `app/engines/base.py` as stateless, side-effect-free evaluators:
- **Validation & Non-Placeholder Math:** Each engine extracts non-null numeric observations from `raw_events`, computes arithmetic means (`mean_or_none`), normalizes sub-indicators against baseline/critical thresholds via `clamp01(...)`, and derives `severity` (`low` `<0.25`, `medium` `<0.50`, `high` `<0.75`, `critical` `>=0.75`).
- **Missing-Value Handling:** Missing sub-metrics are excluded from the denominator rather than coerced to `0.0`. If some sub-metrics are absent, `status="degraded"` and `confidence = present_submetrics / total_submetrics`. If all sub-metrics for a dimension are absent, the engine returns `status="insufficient_data"`, `risk_score=None`, `severity="unknown"`, and `confidence=0.0`.

---

## 4. Metric Snapshot Schema & Weighting

- **Table (`metric_snapshots`) & Response (`MetricSnapshotResponse`):**
  - `id` (UUID), `system_id` (UUID), `snapshot_timestamp` (UTC), `window_start`, `window_end`, `sample_count` (int)
  - `overall_risk_score` (`float | None`, `[0.0, 1.0]`), `risk_level` (`low|medium|high|critical|unknown`), `has_degraded_dimensions` (bool)
  - `dimension_scores`: `{drift, performance, fairness, security, operational_health}` → `{risk_score, severity, status, confidence, engine_version}`
  - `dimension_details`: per-dimension `{indicators, findings}`
  - `data_quality_summary`: `{avg_quality_score, min_quality_score, missing_field_occurrences, policy_compliant, triggered_policies}`
  - `engine_versions`: `{dimension: version}`
- **Data-Quality Scoring (`assess_telemetry_quality`):**
  - `overall_quality_score = 0.60 * completeness_ratio + 0.25 * validity_ratio + 0.15 * freshness_score` across 18 expected sub-metrics (`3 + 4 + 3 + 4 + 4`).
- **Dimension Weights:**
  - **Default Equal Weights:** `0.20` for each of the 5 primary dimensions (`DEFAULT_DIMENSION_WEIGHTS`).
  - **Per-System Configurable Weights:** `thresholds_config` accepts `weight_drift`, `weight_performance`, `weight_fairness`, `weight_security`, `weight_operational_health`.
  - **Weight Validation (`SystemCreate`):** Rejects non-finite values, weights `< 0.0` or `> 1.0`, non-positive total weight, and full 5-weight sets not summing to `1.0 ± 0.01` (`422`).
  - **Composite Score Formula:** Weighted average over non-null dimensions (`sum(score_i * weight_i) / sum(weight_i)`), re-normalizing only over available dimensions while setting `has_degraded_dimensions=True`.

---

## 5. API Authentication Audit

| Route | Auth Dependency | Verified Behavior |
|---|---|---|
| `GET /api/v1/health` | None (Public) | Returns `200 OK` with empty/no `X-API-Key` |
| `POST /api/v1/systems` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `GET /api/v1/systems` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `GET /api/v1/systems/{system_id}` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `POST /api/v1/telemetry/ingest` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `POST /api/v1/telemetry/synthetic` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `POST /api/v1/snapshots/evaluate/{system_id}` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `GET /api/v1/snapshots/{system_id}/latest` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |
| `GET /api/v1/snapshots/{system_id}/history` | `verify_api_key` | `401` on missing/invalid `X-API-Key` |

All 8 protected routes and the 1 public health route are covered by parametrized tests in `backend/tests/integration/test_api_workflow.py`.

---

## 6. Database Verification Results

- **Docker & Existing Resources:**
  - `docker info` confirmed `ServerVersion=29.9.2`, `OSType=linux`, active context `desktop-linux` (`npipe:////./pipe/dockerDesktopLinuxEngine`).
  - Existing containers (`votex-postgres` on `0.0.0.0:5432->5432/tcp`, `netbox-redis`, `netbox-postgres`) and their volumes were preserved untouched. Local `.env` was configured with `POSTGRES_PORT=5433` to avoid conflicting with `votex-postgres` on port `5432`.
- **PostgreSQL 18 Compatibility Fixes Applied:**
  - `infra/docker-compose.yml`: Updated volume mount from `/var/lib/postgresql/data` to `/var/lib/postgresql` (required by `postgres:18-alpine` image layout).
  - `backend/alembic.ini`: Added missing `qualname = sqlalchemy.engine` and `qualname = alembic` to logger sections.
- **Container Health & Migrations:**
  - `aiguardian-postgres` (`postgres:18-alpine`) reached `Up (healthy)` on `0.0.0.0:5433->5432/tcp`; `pg_isready -U aiguardian -d aiguardian` returned `accepting connections`.
  - `alembic upgrade head` applied `0001_initial_schema` cleanly (`PostgresqlImpl`).
  - `psql` `\dt` and `\di` verified 4 tables (`ai_systems`, `telemetry_events`, `metric_snapshots`, `alembic_version`) and 8 indexes (`idx_telemetry_system_time`, `idx_snapshots_system_time`, `ix_ai_systems_slug`, primary/unique keys).
- **Live API Persistence & Container Restart:**
  - Created system `pg18-verify-sys` (`9955811b-e4b5-4a97-a049-c7633a8935bf`), ingested telemetry across all 5 dimensions, evaluated and retrieved snapshot `8be4b7b3-89fa-424b-a816-b17ea29b8b93` (`overall_risk_score=0.1073`, `risk_level=low`).
  - Restarted `aiguardian-postgres` via `docker compose restart postgres`; post-restart `psql` queries and `GET /api/v1/systems` + `GET /api/v1/snapshots/{id}/latest` confirmed full data persistence.
- **Unit & Integration Test Suite:**
  - `pytest -v` (`21 passed in 0.74s`) verified API auth, weights validation, and end-to-end flows (using `aiosqlite` in-memory fixtures).

---

## 7. Verification Suite Results

| Check | Command | Result |
|---|---|---|
| Backend Lint | `ruff check app tests` | Passed (`All checks passed!`) |
| Backend Types | `mypy app` | Passed (`no issues found in 44 source files`) |
| Backend Tests | `pytest -v` | Passed (`21 passed in 1.24s`) |
| Frontend Types | `npm run typecheck` (`tsc --noEmit`) | Passed |
| Frontend Tests | `npm test` (`vitest run`) | Passed (`1 passed`) |
| Frontend Build | `npm run build` (`tsc -b && vite build`) | Passed (`dist/` built) |

---

## 8. Known Limitations

1. **Threshold-Based Engines:** Current 5 engines use deterministic threshold/ratio normalization; ML-based anomaly detection, predictive Risk Intelligence Model, and SHAP explainability are deferred to Phase 1.3 / Phase 2+.
2. **Single-Key Auth:** `X-API-Key` uses a single configured key in `.env` behind `verify_api_key`; multi-tenant RBAC / OIDC is deferred to Phase 2.
3. **Pytest Fixture DB:** The automated `pytest` suite uses `aiosqlite` for fast isolated test execution, while live PostgreSQL 18 persistence was verified separately via Alembic + live FastAPI/HTTPX + `psql`.
