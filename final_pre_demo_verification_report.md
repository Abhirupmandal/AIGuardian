# AI Guardian — Final Pre-Demonstration Verification Report

**Date:** 2026-12-07  
**Target Demonstration:** University Project Judges' Demonstration — December 8, 2026  
**Branch:** `feat/phase-2-3-modelling-architecture`  
**Decision:** **`DEMONSTRATION READY WITH MINOR LIMITATIONS`**

---

## 1. PostgreSQL 18 Verification

- **Docker Container:** `aiguardian-postgres` (`postgres:18-alpine`) verified `Up` and `(healthy)` on `0.0.0.0:5433->5432/tcp`.
- **Migrations:** `alembic current` and `alembic upgrade head` verified against `PostgresqlImpl` at `0003_monitoring_integrity (head)`.
- **Persistence & Concurrency Tests:** `pytest tests/integration/test_postgres_persistence.py -v` -> **`2 passed in 0.80s`** (`test_live_postgres_telemetry_and_snapshot_reproducibility`, `test_live_postgres_concurrent_duplicate_idempotency`).
- **Demo Script Policy:** Hardened [demo_synthetic_pipeline.py](file:///f:/Github/AIGuardian/backend/scripts/demo_synthetic_pipeline.py) to **require live PostgreSQL by default** (failing explicitly on connection error; SQLite fallback is only enabled when `--allow-sqlite-fallback` is explicitly passed) and to dispose SQLAlchemy async engines in a `try ... finally` block.

---

## 2. Synthetic Dataset Integrity

Historical datasets (`dataset_v2_96h_multiseed` and `dataset_v3_96h_predictive_multiseed`, seeds `101`, `202`, `303`) were preserved unmodified and verified via unit/benchmark tests (`test_synthetic_lab.py`, `test_predictive_benchmark.py`, `test_temporal_features.py`, `test_modelling_pipeline.py`) and the readiness audit:
- All 18 split partitions (`v2` and `v3` × `3` seeds × `train/val/test`) match their `DatasetManifest` SHA-256 checksums (`sha256_events`, `sha256_labels`).
- Derived purge gaps (`1800s` required; `2760s` train→val, `2460s` val→test observed) and disjoint incident IDs (`14 / 6 / 6`) prevent cross-split leakage.
- System incidents (`is_system_incident=True`), telemetry-quality events (`is_telemetry_quality_event=True`, `incident_id=None`), and recovery phases (`incident_phase="recovery"`, retaining `incident_id`) remain cleanly separated.

---

## 3. Five-Scenario Demonstration Results (Live PostgreSQL 18)

Executed `cd backend; .\.venv\Scripts\python.exe scripts\demo_synthetic_pipeline.py` connected to live PostgreSQL 18 (`46` events ingested and `46` 1-minute sliding-window snapshots evaluated per scenario):

| Scenario | Ground Truth (`phase` / `incident` / `severity` / `affected`) | 5D Snapshot (`overall` / `quality`) | XGBoost Score / Alert |
|---|---|---|---|
| `normal_operation` | `normal` / `False` / `low` / `[]` | `0.045 (low)` / `1.000` | `0.0107` / `False` |
| `gradual_data_drift` | `active` / `True` / `high` / `['drift']` | `0.101 (low)` / `1.000` | `0.9946` / `True` |
| `security_anomaly` | `active` / `True` / `high` / `['security']` | `0.172 (low)` / `1.000` | `0.9930` / `True` |
| `combined_multi_dimensional` | `active` / `True` / `high` / `['drift', 'performance', 'operational_health']` | `0.266 (medium)` / `1.000` | `0.9949` / `True` |
| `recovery_period` | `recovery` / `True` / `high` / `['drift', 'performance', 'operational_health']` | `0.421 (medium)` / `1.000` | `0.9947` / `True` |

---

## 4. Predictive Modelling and Explainability Outputs

XGBoost (Ablation `D`, trained deterministically on `dataset_v3_96h_predictive_multiseed` `seed=101` train split) and `XGBoostSHAPExplainer` produced the following top-3 log-odds SHAP attributions and deterministic non-causal narratives on the live PostgreSQL run:

1. **`normal_operation`:** `overall__score_latest (-1.9097)`, `cross__score_dispersion (-0.8052)`, `cross__max_dim_score (-0.5153)` — `"Normal risk level (predicted score 1.1%). Primary associated dimension: drift; secondary: security."`
2. **`gradual_data_drift`:** `overall__score_latest (2.1574)`, `cross__max_dim_score (1.0911)`, `cross__score_dispersion (1.0456)` — `"Elevated risk alert (predicted score 99.5%). Primary associated dimension: drift; secondary: security. Top risk-increasing features: overall__score_latest, cross__max_dim_score."`
3. **`security_anomaly`:** `overall__score_latest (2.6090)`, `cross__max_dim_score (1.1268)`, `cross__score_dispersion (0.9865)` — `"Elevated risk alert (predicted score 99.3%). Primary associated dimension: security; secondary: drift. Top risk-increasing features: overall__score_latest, cross__max_dim_score."`
4. **`combined_multi_dimensional`:** `overall__score_latest (1.9220)`, `cross__max_dim_score (0.9973)`, `cross__score_dispersion (0.7336)` — `"Elevated risk alert (predicted score 99.5%). Primary associated dimension: performance; secondary: drift. Top risk-increasing features: overall__score_latest, cross__max_dim_score."`
5. **`recovery_period`:** `overall__score_latest (2.2585)`, `cross__max_dim_score (1.0919)`, `cross__score_dispersion (0.8282)` — `"Elevated risk alert (predicted score 99.5%). Primary associated dimension: performance; secondary: drift. Top risk-increasing features: overall__score_latest, cross__max_dim_score."`

---

## 5. Independent Review Findings & Capability Scope

### Independent Reviews Executed
- **Dataset Integrity & Demo Reviewer** (read-only subagent `ba0bf728`): Confirmed `benchmarks.py`, `dataset_builder.py`, and `FeatureExtractor` prevent temporal leakage (`derived_purge_gap_seconds=1800s`, straddling-ID exclusion, causal `snapshots[:idx+1]` slicing). Flagged silent `except Exception` DB fallback, missing `try/finally` engine disposal, and 2-minute vs 1-minute cadence mismatch in `demo_synthetic_pipeline.py` — **all fixed** in `demo_synthetic_pipeline.py`.
- **Scenario & Reliability Reviewer** (read-only subagent `e50fa4c9`): Confirmed all 10 `IncidentCategory` scenarios and `SEVERITY_SCALE`/recovery mechanics are implemented. Noted latent non-blocking model-generator edge cases (precursor-to-onset alpha discontinuity when `precursor_seconds > 0` in `profiles.py`, `arrival_delay_seconds` stored in `context.tags` without affecting `quality_scorer`, and `allow_scenario_composition` straddling-ID suffix edge case in `dataset_builder.py`) — preserved untouched so historical benchmark manifests remain unchanged.
- **External CLIs:** `opencode` is installed (`C:\Users\Abhirup\AppData\Roaming\npm\opencode.ps1`); `freebuff` and `codex` are not installed in this environment.

### Capability Scope (API vs Python Modules vs Demo Script vs React UI)
- **FastAPI HTTP Endpoints (`backend/app/api/v1/`):** Health (`GET /health`), System CRUD (`/systems`), Telemetry Ingestion & Synthetic Burst (`/telemetry/ingest`, `/telemetry/synthetic`), 5D Snapshot Evaluation & History (`/snapshots/evaluate/{system_id}`, `/snapshots/{system_id}/latest`, `/history`).
- **Python Modules (`app.features`, `app.models_ml`, `app.explainability`):** Temporal Feature Engineering (`FeatureExtractor`, 146 features), 4 Predictive Risk Models (`RuleBaselinePredictor`, `LogisticRiskPredictor`, `RandomForestRiskPredictor`, `XGBoostRiskPredictor`), and SHAP/Linear/Rule Explainability (`build_explainer`). Not yet exposed as FastAPI HTTP routes.
- **Demonstration Script (`backend/scripts/demo_synthetic_pipeline.py`):** Connects HTTP ingestion/snapshot endpoints with live PostgreSQL 18, `FeatureExtractor`, `XGBoostRiskPredictor`, and `XGBoostSHAPExplainer`.
- **React Frontend (`frontend/src/App.tsx`):** Supports system listing/seeding, triggering 7 synthetic presets via `/telemetry/synthetic`, and viewing latest 5D `MetricSnapshot` scores, quality score, and snapshot history. **Does not** display Phase 2.2–2.4 predictive risk scores or SHAP explanations.

---

## 6. Regression Test Results

| Suite | Command | Passed | Failed | Skipped |
|---|---|---|---|---|
| Backend Lint | `cd backend; .\.venv\Scripts\ruff.exe check app tests scripts` | All | 0 | 0 |
| Backend Typecheck | `cd backend; .\.venv\Scripts\mypy.exe app scripts` | 68 files | 0 | 0 |
| Backend Pytest (incl. PostgreSQL 18) | `cd backend; .\.venv\Scripts\pytest.exe -v` | **61** | **0** | **0** |
| Frontend Typecheck | `cd frontend; npm run typecheck` | Passed | 0 | 0 |
| Frontend Unit Tests | `cd frontend; npm test` | **1** | **0** | **0** |
| Frontend Production Build | `cd frontend; npm run build` | Built (1577 modules) | 0 | 0 |

*(Note: an earlier concurrent frontend run failed transiently with Node `uv_thread_create` / `spawn UNKNOWN` while the backend suite was running; re-running the frontend suite standalone passed cleanly.)*

---

## 7. Exact Demonstration Commands

```powershell
# 1. Verify PostgreSQL 18 container is healthy (port 5433)
docker ps --filter "name=aiguardian-postgres"

# 2. Run the 5-scenario End-to-End Demo against live PostgreSQL 18:
cd f:\Github\AIGuardian\backend
.\.venv\Scripts\python.exe scripts\demo_synthetic_pipeline.py

# 3. Run full backend + live PostgreSQL test suite:
.\.venv\Scripts\ruff.exe check app tests scripts
.\.venv\Scripts\mypy.exe app scripts
.\.venv\Scripts\pytest.exe -v

# 4. Run frontend verification (or `npm run dev` for live UI):
cd f:\Github\AIGuardian\frontend
npm run typecheck
npm test
npm run build
```

---

## 8. Known Limitations and Contingency Instructions

1. **Predictive ML & SHAP not in React UI:** Show the React dashboard for live 5D monitoring (`POST /telemetry/synthetic` → `MetricSnapshot` cards + history), and run `scripts/demo_synthetic_pipeline.py` in the terminal for the temporal feature + XGBoost + SHAP explainability walkthrough.
2. **Demo script uses live `datetime.now(UTC)` and new `system_id`s:** Required so `POST /api/v1/snapshots/evaluate/{system_id}` captures the trailing 10 minutes via HTTP; repeated runs add `demo-*` rows in PostgreSQL.
3. **Contingency if Docker/PostgreSQL fails during the demo:** Start Docker Desktop and run `docker start aiguardian-postgres`. If Docker cannot start on the presentation machine, run `.\.venv\Scripts\python.exe scripts\demo_synthetic_pipeline.py --allow-sqlite-fallback` (explicitly labeled as SQLite fallback).
