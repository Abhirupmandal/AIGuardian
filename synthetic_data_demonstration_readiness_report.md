# AI Guardian — Synthetic Data Demonstration Readiness Report

**Date:** 2026-12-07  
**Target Milestone:** University Project Judges' Demonstration (December 8, 2026)  
**Branch:** `feat/phase-2-3-modelling-architecture` (HEAD prior to readiness additions: `50025146bd480caac14144987a2c15aaaec2ea7a`)  
**Decision:** **`DEMONSTRATION READY WITH MINOR LIMITATIONS`**

---

## 1. Executive Summary

AI Guardian's synthetic-data generation, ground-truth labelling, leakage-free splitting, five-dimensional monitoring, temporal feature engineering, predictive risk modelling, and explainability components are verified and ready for the December 8, 2026 demonstration.

- **Verified during this task:**
  - Full repository discovery confirming datasets are generated deterministically in Python (`benchmarks.py` + `DatasetBuilder`) with in-memory `DatasetManifest` SHA-256 checksums and on-demand JSONL export.
  - Complete integrity, split-boundary, purge-gap, zero-leakage, label-consistency, and repeated-seed SHA-256 reproducibility audit across `dataset_v2_96h_multiseed` and `dataset_v3_96h_predictive_multiseed` (seeds `101`, `202`, `303`).
  - Execution and monitoring verification of all **10** `IncidentCategory` synthetic scenarios.
  - End-to-end execution of the full pipeline across **5** representative demonstration scenarios via the new reproducible runner [demo_synthetic_pipeline.py](file:///f:/Github/AIGuardian/backend/scripts/demo_synthetic_pipeline.py).
  - Backend lint (`ruff`), static typecheck (`mypy`), backend tests (`59 passed, 2 skipped`), and frontend `typecheck`, `vitest` (`1 passed`), and `vite build`.
- **Minor limitations before the judges' demo:**
  1. Docker Desktop / `com.docker.service` was stopped after host restart, so live PostgreSQL 18 (`aiguardian-postgres` on port `5433`) was unreachable during this run (`2` live Postgres integration tests skipped; E2E demo runner fell back to isolated SQLite in-memory).
  2. Temporal features, predictive ML models, and SHAP explainers operate as verified Python modules orchestrated via [demo_synthetic_pipeline.py](file:///f:/Github/AIGuardian/backend/scripts/demo_synthetic_pipeline.py) and are not yet exposed as FastAPI HTTP routes or React UI panels.

---

## 2. Dataset Inventory and Exact File Locations

No pre-exported `.jsonl` or `.csv` files are committed in the repository. All synthetic datasets are generated deterministically in Python and exported on demand via `DatasetBuilder.export_jsonl()`.

| Component | Relative Path | Format | Size (bytes) | Purpose | Status |
|---|---|---|---|---|---|
| Scenario contracts | `backend/app/synthetic_lab/scenarios.py` | Python | 4,526 | `IncidentCategory` (10), `ScenarioConfig`, `GroundTruthLabel`, `RecoverySpec`, `QualityPerturbationSpec` | Already implemented |
| Scenario profiles | `backend/app/synthetic_lab/profiles.py` | Python | 12,821 | `generate_scenario_sequence()` chronological telemetry + label generator | Already implemented |
| Dataset builder & export | `backend/app/synthetic_lab/dataset_builder.py` | Python | 15,542 | `DatasetBuilder.build()`, `SplitConfig`, `DatasetManifest`, SHA-256 `_sha256_lines()`, `export_jsonl()` | Already implemented |
| Benchmark suites | `backend/app/synthetic_lab/benchmarks.py` | Python | 22,359 | `build_96h_multiseed_benchmark()` (`v2`), `build_96h_predictive_multiseed_benchmark()` (`v3`) | Already implemented |
| Synthetic API service | `backend/app/services/synthetic_service.py` | Python | 4,994 | `POST /api/v1/telemetry/synthetic` generator | Already implemented |
| Demo runner script | `backend/scripts/demo_synthetic_pipeline.py` | Python | ~7,500 | Reproducible 5-scenario E2E judges' demonstration script | **Added during this task** |
| Synthetic lab unit tests | `backend/tests/unit/test_synthetic_lab.py` | Python | 11,675 | 10-category, composition, purge, isolation, JSONL export tests | Already implemented |
| Quality & seed tests | `backend/tests/unit/test_quality_and_synthetic.py` | Python | 4,141 | Quality scorer, outlier, duplicate hash, seed determinism tests | Already implemented |
| Predictive benchmark tests | `backend/tests/unit/test_predictive_benchmark.py` | Python | — | Precursor ramp & `v3` integrity tests | Already implemented |
| Phase reports (`1.2`–`2.4`) | `phase_*.md` (12 files at repo root) | Markdown | 2,597–13,136 | Architecture, implementation, and independent audit reports | Already implemented |

---

## 3. Dataset Versions and Scenario Coverage

- **`dataset_v1_24h` (Initial 24h synthetic dataset, Phase 1.4.2):** Superseded in `benchmarks.py` by the 96-hour multi-seed suites (`v2` and `v3`).
- **`dataset_v2_96h_multiseed` (Phase 2.2/2.3):** 96-hour multi-seed benchmark (`seeds=(101, 202, 303)`) with step-onset incidents (`train=4020`, `val=825`, `test=830` events per seed; `14/6/6` disjoint incident IDs). Preserved unmodified.
- **`dataset_v3_96h_predictive_multiseed` (Phase 2.3.1):** 96-hour multi-seed predictive benchmark (`seeds=(101, 202, 303)`) adding 5m/10m/15m precursor ramps prior to incident onset (`train=4020`, `val=825`, `test=825` events per seed; `14/6/6` disjoint incident IDs). Preserved unmodified.

### Verified Ten-Scenario Coverage (`generate_scenario_sequence` + 5D Monitoring)

All 10 `IncidentCategory` scenarios (`n=61` events each, `step_seconds=60`, `seed=77`) were executed and verified:

| # | Scenario (`IncidentCategory`) | `sys_inc` | `qual` | Phases Observed | Max Severity | Affected Dimensions | Snapshot Overall / Quality | Peak Target Dimension Score |
|---|---|---|---|---|---|---|---|---|
| 1 | `normal_operation` | 0 | 0 | `['normal']` | `low` | `[]` | `0.048` / `1.000` | all `<= 0.093` |
| 2 | `gradual_data_drift` | 37 | 0 | `['active', 'normal', 'onset', 'recovery']` | `high` | `['drift']` | `0.141` / `1.000` | `drift = 0.555` |
| 3 | `sudden_data_drift` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['drift']` | `0.181` / `1.000` | `drift = 0.741` |
| 4 | `model_performance_degradation` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['performance']` | `0.180` / `1.000` | `performance = 0.676` |
| 5 | `fairness_violation` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['fairness']` | `0.181` / `1.000` | `fairness = 0.771` |
| 6 | `security_anomaly` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['security']` | `0.197` / `1.000` | `security = 0.785` |
| 7 | `operational_degradation` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['operational_health']` | `0.180` / `1.000` | `operational_health = 0.689` |
| 8 | `combined_multi_dimensional` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['drift', 'operational_health', 'performance']` | `0.330` / `1.000` | `drift=0.660`, `perf=0.448`, `op=0.430` |
| 9 | `recovery_period` | 37 | 0 | `['active', 'normal', 'recovery']` | `high` | `['drift', 'performance']` | `0.300` / `1.000` | `drift=0.707`, `perf=0.651` |
| 10 | `missing_noisy_delayed` | 0 | 21 | `['normal', 'quality_degraded']` | `low` | `[]` | `0.056` / `0.780` | all `<= 0.115` |

---

## 4. Integrity and Reproducibility Findings

Verified directly against `build_96h_multiseed_benchmark` (`v2`) and `build_96h_predictive_multiseed_benchmark` (`v3`) across seeds `101`, `202`, `303`:

- **SHA-256 Checksums:** Re-computed `sha256_events` and `sha256_labels` matched `DatasetManifest.splits[s]` across all 18 split partitions (`2` benchmarks × `3` seeds × `3` splits).
- **Reproducibility:** Repeated generation of `seed=101` for both `v2` and `v3` produced **identical** SHA-256 checksums for `train`, `val`, and `test`.
- **Quality vs System Separation:** All `is_telemetry_quality_event=True` rows had `is_system_incident=False` and `incident_id=None`.
- **Recovery Identity:** All `incident_phase == "recovery"` rows retained `is_system_incident=True` and a non-null `incident_id`.

---

## 5. Ground-Truth and Split Validation

| Benchmark | Seed | Train / Val / Test Counts | `train -> val` Purge Gap | `val -> test` Purge Gap | Required Gap | Disjoint Incident IDs (`tr/va/te`) | Leakage |
|---|---|---|---|---|---|---|---|
| `v2` | `101` | `4020 / 825 / 830` | `2760s` | `2460s` | `>= 1800s` | `14 / 6 / 6` | `0` |
| `v2` | `202` | `4020 / 825 / 830` | `2760s` | `2460s` | `>= 1800s` | `14 / 6 / 6` | `0` |
| `v2` | `303` | `4020 / 825 / 830` | `2760s` | `2460s` | `>= 1800s` | `14 / 6 / 6` | `0` |
| `v3` | `101` | `4020 / 825 / 825` | `2760s` | `2460s` | `>= 1800s` | `14 / 6 / 6` | `0` |
| `v3` | `202` | `4020 / 825 / 825` | `2760s` | `2460s` | `>= 1800s` | `14 / 6 / 6` | `0` |
| `v3` | `303` | `4020 / 825 / 825` | `2760s` | `2460s` | `>= 1800s` | `14 / 6 / 6` | `0` |

---

## 6. End-to-End Demonstration Results

Pipeline connectivity audit:
- **Connected via FastAPI HTTP API:** System Registration (`POST /api/v1/systems`) → Telemetry Ingestion (`POST /api/v1/telemetry/ingest`) → 5-Dimensional Monitoring & `MetricSnapshot` Persistence (`POST /api/v1/snapshots/evaluate/{system_id}`) → Snapshot Retrieval (`GET /api/v1/snapshots/{system_id}/latest`, `/history`).
- **Connected via Python Library Orchestration ([demo_synthetic_pipeline.py](file:///f:/Github/AIGuardian/backend/scripts/demo_synthetic_pipeline.py)):** Sliding-window `MetricSnapshotResponse` sequence → `FeatureExtractor` (Phase 2.2) → `NativeNaNAdapter` → `XGBoostRiskPredictor` (Ablation `D`, trained on `v3` `seed=101`) → `XGBoostSHAPExplainer` (Phase 2.4) + `GroundTruthLabel` comparison.
- **Not implemented (integration gap):** Dedicated HTTP endpoints and React UI views for Phase 2.2–2.4 (`FeatureExtractor`, `models_ml`, `explainability`).

---

## 7. Representative Scenario Outputs

Executed via `backend/.venv/Scripts/python.exe scripts/demo_synthetic_pipeline.py` (31 telemetry events ingested, 16 sliding-window snapshots evaluated per scenario):

| Scenario | Ground Truth (`phase` / `incident` / `severity` / `affected`) | 5D Snapshot (`overall` / `quality`) | XGBoost Score / Alert | Top Attributions & Narrative Summary |
|---|---|---|---|---|
| `normal_operation` | `normal` / `False` / `low` / `[]` | `0.045 (low)` / `1.000` | `0.1327` / `False` | `overall__score_latest (-1.7154)`, `cross__score_dispersion (-0.7671)`, `drift__range_900s (0.4225)` — `"Normal risk level (predicted score 13.3%). Primary associated dimension: drift; secondary: operational health."` |
| `gradual_data_drift` | `active` / `True` / `high` / `['drift']` | `0.108 (low)` / `1.000` | `0.9939` / `True` | `overall__score_latest (2.3464)`, `cross__max_dim_score (1.1173)`, `cross__score_dispersion (1.0813)` — `"Elevated risk alert (predicted score 99.4%). Primary associated dimension: drift; secondary: performance."` |
| `security_anomaly` | `active` / `True` / `high` / `['security']` | `0.165 (low)` / `1.000` | `0.9937` / `True` | `overall__score_latest (2.3854)`, `cross__max_dim_score (1.0982)`, `cross__score_dispersion (0.8598)` — `"Elevated risk alert (predicted score 99.4%). Primary associated dimension: security; secondary: performance."` |
| `combined_multi_dimensional` | `active` / `True` / `high` / `['drift', 'performance', 'operational_health']` | `0.290 (medium)` / `1.000` | `0.9951` / `True` | `overall__score_latest (1.7628)`, `cross__max_dim_score (0.8462)`, `cross__score_dispersion (0.6631)` — `"Elevated risk alert (predicted score 99.5%). Primary associated dimension: performance; secondary: drift."` |
| `recovery_period` | `recovery` / `True` / `high` / `['drift', 'performance', 'operational_health']` | `0.424 (medium)` / `1.000` | `0.9950` / `True` | `overall__score_latest (2.1630)`, `cross__max_dim_score (1.0224)`, `cross__score_dispersion (0.8369)` — `"Elevated risk alert (predicted score 99.5%). Primary associated dimension: performance; secondary: drift."` |

---

## 8. Regression Test Results

| Suite | Command | Exact Result |
|---|---|---|
| Backend Lint | `cd backend; .\.venv\Scripts\ruff.exe check app tests scripts` | `All checks passed!` |
| Backend Typecheck | `cd backend; .\.venv\Scripts\mypy.exe app scripts` | `Success: no issues found in 68 source files` |
| Backend Pytest | `cd backend; .\.venv\Scripts\pytest.exe -v` | **`59 passed, 2 skipped in 45.54s`** (`test_postgres_persistence.py` skipped `2` tests because PostgreSQL on port `5433` was offline after host restart) |
| Frontend Typecheck | `cd frontend; npm run typecheck` | Passed (`tsc --noEmit`) |
| Frontend Tests | `cd frontend; npm test` | `1 passed` (`src/tests/App.test.tsx`) |
| Frontend Build | `cd frontend; npm run build` | Passed (`tsc -b && vite build`, 1577 modules) |

---

## 9. Known Limitations & Status Breakdown

- **Already implemented:** Synthetic scenario generator (`v2`, `v3`), 5 monitoring engines, FastAPI ingestion/snapshot endpoints, temporal `FeatureExtractor`, 4 predictive models, SHAP/linear/rule explainability, React monitoring shell.
- **Verified during this task:** All 10 scenarios, `v2`/`v3` checksums & leakage-free splits, seed reproducibility, E2E 5-scenario pipeline, and regression suites.
- **Fixed / added during this task:** Added [demo_synthetic_pipeline.py](file:///f:/Github/AIGuardian/backend/scripts/demo_synthetic_pipeline.py) for single-command judges' demonstration without altering historical benchmarks or models.
- **Not implemented (out of scope before Dec 8):** HTTP routes and frontend dashboard panels for Phase 2.2–2.4 predictive risk & SHAP explainability; `EvaluateSnapshotRequest` historical `window_end` parameter.
- **Planned for after December 8:** Open-source dataset research, ingestion adapters, and validation.

---

## 10. Remaining Work Before Judges' Demonstration (December 8, 2026)

1. Start **Docker Desktop** and ensure container `aiguardian-postgres` (PostgreSQL 18 on port `5433`) is running (`docker start aiguardian-postgres`), then re-run `cd backend; .\.venv\Scripts\pytest.exe tests/integration/test_postgres_persistence.py -v` so both live PostgreSQL tests pass (`61 passed, 0 skipped`).
2. Optionally export a static JSONL snapshot bundle via `DatasetBuilder.export_jsonl()` if judges request raw `.jsonl` / `manifest.json` inspection on disk.

---

## 11. Exact Commands to Reproduce the Demonstration

```powershell
# 1. (Optional, for live PostgreSQL persistence) Start Docker Desktop, then:
docker start aiguardian-postgres

# 2. Run the 5-scenario End-to-End Synthetic Data Demonstration:
cd f:\Github\AIGuardian\backend
.\.venv\Scripts\python.exe scripts\demo_synthetic_pipeline.py

# 3. Run full backend verification:
.\.venv\Scripts\ruff.exe check app tests scripts
.\.venv\Scripts\mypy.exe app scripts
.\.venv\Scripts\pytest.exe -v

# 4. Run full frontend verification:
cd f:\Github\AIGuardian\frontend
npm run typecheck
npm test
npm run build
```
