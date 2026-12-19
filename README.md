# AI Guardian

**Continuous Risk Intelligence for Post-Deployment AI Systems — Multi-Dimensional Monitoring, Causal Temporal Feature Engineering, Early Incident Prediction, and Model-Specific SHAP Explainability.**

AI Guardian investigates whether temporal fusion of post-deployment AI risk indicators improves early prediction of system incidents compared to static rule-based thresholds, while keeping data quality, predictive risk attribution, and governance strictly separated.

---

## Architecture Overview

```mermaid
flowchart LR
    T["Telemetry Ingestion / Synthetic Lab<br/>(10 Scenario Categories, Quality Scorer)"] --> DB[("PostgreSQL 18<br/>(Async SQLAlchemy 2.0 + Alembic)")]
    DB --> E["5 Monitoring Engines<br/>(Drift, Performance, Fairness, Security, Operational Health)"]
    E --> S["MetricSnapshot v1.3.0<br/>(Risk Scores, Quality, Missingness)"]
    S --> FE["Temporal FeatureExtractor<br/>(146 Features, 300s/900s/1800s Windows)"]
    FE --> ML["Predictive Risk Models<br/>(Rule, Logistic Regression, Random Forest, XGBoost)"]
    ML --> X["Explainability Layer<br/>(Exact Linear, Interventional/Path SHAP, 8 Disjoint Buckets)"]
    S --> UI["React + TypeScript + Vite Dashboard"]
```

### Core Capabilities

| Layer | Module / Path | Key Capabilities |
|---|---|---|
| **5D Monitoring Engines** | `backend/app/engines/` | Independent `drift`, `performance`, `fairness`, `security`, and `operational_health` engines (`score_to_severity`, `EngineRegistry`) plus separated `governance/policy.py` |
| **Telemetry & Quality** | `backend/app/services/quality_scorer.py` | Non-finite/out-of-range rejection, duplicate payload hashing, missingness/staleness tracking, and `MetricSnapshot` persistence (`SnapshotService`) |
| **Synthetic Benchmark Lab** | `backend/app/synthetic_lab/` | 10 `IncidentCategory` scenarios, exponential recovery curves, separated quality vs. system-incident labels, derived purge gaps (`1800s`), SHA-256 `DatasetManifest`, and `v2`/`v3` 96h multi-seed suites (`seeds: 101, 202, 303`) |
| **Temporal Feature Engineering** | `backend/app/features/` | Strictly causal `FeatureExtractor` (146 features across 7 families and `300s`/`900s`/`1800s` windows) with `NativeNaNAdapter` and train-only `ImputedScaledAdapter` |
| **Predictive Risk Modelling** | `backend/app/models_ml/` | `RuleBaselinePredictor`, `LogisticRiskPredictor`, `RandomForestRiskPredictor`, and `XGBoostRiskPredictor` evaluated across 4 controlled ablations (`A: 6`, `B: 66`, `C: 61`, `D: 146`) with validation-only tuning and 1-to-1 alert-episode matching |
| **Explainability & Attribution** | `backend/app/explainability/` | Model-specific explainers (`RuleExplainer`, `LinearExplainer`, `RandomForestSHAPExplainer`, `XGBoostSHAPExplainer`), 8 disjoint attribution buckets, `LocalExplanation` / `GlobalExplanation` Pydantic v2 contracts, and deterministic non-causal narratives |
| **REST API & Dashboard** | `backend/app/api/v1/`, `frontend/` | FastAPI endpoints (`/health`, `/systems`, `/telemetry/ingest`, `/telemetry/synthetic`, `/snapshots/evaluate/{system_id}`, `/latest`, `/history`) and React + Vite monitoring UI |

---

## Repository Layout

```text
AIGuardian/
├── backend/
│   ├── alembic/                      # Database migrations (0003_monitoring_integrity head)
│   ├── app/
│   │   ├── api/v1/                   # FastAPI routers (API-key protected)
│   │   ├── engines/                  # 5 primary monitoring engines + registry
│   │   ├── explainability/           # Model-specific SHAP/linear/rule explainers & 8 buckets
│   │   ├── features/                 # Causal temporal FeatureExtractor & preprocessing adapters
│   │   ├── governance/               # Separated policy evaluation
│   │   ├── models/                   # SQLAlchemy 2.0 ORM models
│   │   ├── models_ml/                # RiskPredictor models, ablations, evaluator, runner
│   │   ├── services/                 # Quality scorer, snapshot service, synthetic service
│   │   └── synthetic_lab/            # 10 scenarios, profiles, DatasetBuilder, v2/v3 benchmarks
│   ├── scripts/
│   │   └── demo_synthetic_pipeline.py # 5-scenario E2E PostgreSQL + ML + SHAP demo runner
│   └── tests/                        # Unit + API integration + live PostgreSQL 18 tests
├── frontend/                         # React 18 + TypeScript + Vite monitoring dashboard
└── infra/
    └── docker-compose.yml            # PostgreSQL 18 service (port 5433)
```

---

## Quickstart

### 1. Start PostgreSQL 18

```powershell
docker compose -f infra/docker-compose.yml up -d
```

### 2. Backend Setup & Migrations

```powershell
cd backend
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -e ".[dev]"
alembic upgrade head
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

API interactive docs: `http://127.0.0.1:8000/docs`

### 3. Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

Dashboard URL: `http://localhost:5173/` (proxies `/api` to `http://localhost:8000`)

---

## End-to-End Synthetic Pipeline Demo

Run the 5-scenario live PostgreSQL 18 → 5D Monitoring → Temporal Features → XGBoost → SHAP Explainability demonstration (`normal_operation`, `gradual_data_drift`, `security_anomaly`, `combined_multi_dimensional`, `recovery_period`):

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\demo_synthetic_pipeline.py
```

*(Pass `--allow-sqlite-fallback` if running without Docker/PostgreSQL.)*

---

## Verification & Quality Checks

### Backend (`ruff`, `mypy`, `pytest` incl. live PostgreSQL 18)

```powershell
cd backend
.\.venv\Scripts\ruff.exe check app tests scripts
.\.venv\Scripts\mypy.exe app scripts
.\.venv\Scripts\pytest.exe -v
```

### Frontend (`tsc`, `vitest`, `vite build`)

```powershell
cd frontend
npm run typecheck
npm test
npm run build
```

---

## Documentation & Audit Trail

Detailed phase architecture, implementation, and independent audit reports are tracked in the repository root (`phase_1_2_verification_report.md` through `phase_2_4_independent_explainability_audit_report.md`, `synthetic_data_demonstration_readiness_report.md`, and `final_pre_demo_verification_report.md`).
