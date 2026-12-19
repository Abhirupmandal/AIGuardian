<div align="center">

# AI Guardian

**Continuous Risk Intelligence for Post-Deployment AI Systems**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Async%20API-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-336791?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![React + Vite](https://img.shields.io/badge/Frontend-React%2018%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![Tests](https://img.shields.io/badge/Backend%20Tests-61%20Passed-2ea44f)](#verification--quality-checks)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

*Multi-Dimensional Monitoring • Causal Temporal Feature Engineering • Early Incident Prediction • Model-Specific SHAP Explainability*

</div>

---

## Why AI Guardian?

Static threshold monitors miss gradual, multi-signal post-deployment failures—especially when an equal-weight composite score dilutes a severe single-dimension anomaly (for example, `gradual_data_drift` registering `overall = 0.101 (low)` while drift itself is escalating).

AI Guardian investigates a core research question:

> **Can causal temporal fusion of multiple post-deployment AI risk indicators improve early prediction of AI-system incidents compared with static rule-based monitoring, while preserving strict data-quality separation and transparent attribution?**

### Design Principles

- **Strict Temporal Causality:** `FeatureExtractor` slices strictly `snapshots[:idx + 1]` over elapsed-time windows (`300s`, `900s`, `1800s`), rejects duplicate or non-monotonic timestamps, and enforces a derived `1800s` purge gap with zero incident-ID overlap across `train` / `val` / `test`.
- **Honest Missingness:** Unavailable telemetry is preserved as `NaN` (`NativeNaNAdapter`) or paired with explicit `__is_missing` flags via train-only `ImputedScaledAdapter`—never silently zero-filled.
- **Separated Concerns:** Telemetry quality degradation (`is_telemetry_quality_event`), predictive risk (`models_ml`), attribution (`explainability`), and governance policy (`governance/policy.py`) are decoupled by schema and contract.
- **Model-Specific Explainability:** Exact linear decomposition (`LogisticRegression`), interventional probability-space TreeSHAP (`RandomForest`), `tree_path_dependent` log-odds TreeSHAP (`XGBoost`), and max-dimension margin decomposition (`RuleBaseline`), reconciled into **8 disjoint attribution buckets** with non-causal summaries.

---

## System Architecture

```mermaid
flowchart LR
    T["Telemetry Ingestion / Synthetic Lab<br/>(10 Scenario Categories, Quality Scorer)"] --> DB[("PostgreSQL 18<br/>(Async SQLAlchemy 2.0 + Alembic)")]
    DB --> E["5 Monitoring Engines<br/>(Drift, Performance, Fairness, Security, Operational Health)"]
    E --> S["MetricSnapshot v1.3.0<br/>(Risk Scores, Quality, Missingness)"]
    S --> FE["Causal FeatureExtractor<br/>(146 Features: 300s / 900s / 1800s)"]
    FE --> ML["Predictive Risk Models<br/>(Rule, Logistic, Random Forest, XGBoost)"]
    ML --> X["Explainability Layer<br/>(Exact Linear, Interventional/Path SHAP, 8 Buckets)"]
    S --> UI["React + TypeScript + Vite Dashboard"]
```

---

## Verified Experimental Highlights

Evaluated on `dataset_v3_96h_predictive_multiseed` (seeds `101, 202, 303`, `4020 / 825 / 825` events per seed, `14 / 6 / 6` disjoint incidents including `5m / 10m / 15m` precursor ramps, sudden-onset incidents, and telemetry-quality perturbations):

| Model | Ablation | Features | F1 (Mean ± Std) | PR-AUC (Mean ± Std) | FAR (/hr) | Early Pred Rate | Quality FP (Sum) |
|---|---|---:|---:|---:|---:|---:|---:|
| `rule_baseline` | A | 6 | 0.974 ± 0.044 | 0.956 ± 0.002 | 0.033 | 0.500 ± 0.000 | 0 |
| `logistic_regression` | A | 6 | 1.000 ± 0.000 | 0.965 ± 0.005 | 0.000 | 0.444 ± 0.255 | 0 |
| `logistic_regression` | D | 146 | 0.949 ± 0.044 | 0.976 ± 0.014 | 0.066 | 0.722 ± 0.096 | 0 |
| `random_forest` | A | 6 | 1.000 ± 0.000 | 0.971 ± 0.001 | 0.000 | 0.389 ± 0.347 | 0 |
| **`random_forest`** | **D** | **146** | **1.000 ± 0.000** | **0.980 ± 0.005** | **0.000** | **0.778 ± 0.096** | **0** |
| `xgboost` | A | 6 | 0.974 ± 0.044 | 0.968 ± 0.001 | 0.033 | 0.389 ± 0.255 | 0 |
| `xgboost` | D | 146 | 0.952 ± 0.083 | 0.979 ± 0.009 | 0.066 | 0.611 ± 0.096 | 2 |

> **Key Takeaway:** Adding full causal temporal features (Ablation **D**, 146 features) lifted Random Forest's early pre-onset prediction rate from `0.389` (Ablation **A**) to **`0.778`** (`180s–300s` median lead time) with `0.000` false-alert rate and `0` quality-event false positives across all three seeds.

<details>
<summary><strong>Explainability Fidelity & Latency Audit (Phase 2.4 Independent Audit)</strong></summary>

| Model Family | Output Space | Max / Median Local Fidelity Error ($n=120$) | Warmed Local P50 / P95 | Full-Vector Cross-Seed Spearman |
|---|---|---:|---:|---:|
| `rule_baseline` | `risk_score` | `0.000e+00` / `0.000e+00` | `0.198 ms` / `0.266 ms` | — |
| `logistic_regression` | `log_odds` | `1.665e-16` / `0.000e+00` | `4.988 ms` / `5.189 ms` | `0.881` (292 dims) |
| `random_forest` | `probability` | `1.000e-02` / `1.104e-08` | `39.454 ms` / `62.630 ms` | `0.967` (292 dims) |
| `xgboost` | `log_odds` | `6.521e-08` / `9.260e-09` | `5.359 ms` / `5.834 ms` | `0.444` (146 dims) |

- **8 Disjoint Buckets:** `drift`, `performance`, `fairness`, `security`, `operational_health`, `cross_dimensional`, `overall_composite`, `data_reliability` (`0` unmapped features; bucket reconciliation $\le 5.684 \times 10^{-14}$).

</details>

---

## Core Modules & API Surface

| Layer | Location | Capabilities |
|---|---|---|
| **5D Monitoring Engines** | `backend/app/engines/` | `drift`, `performance`, `fairness`, `security`, `operational_health` + `governance/policy.py` |
| **Synthetic Benchmark Lab** | `backend/app/synthetic_lab/` | 10 `IncidentCategory` profiles, exponential recovery, `DatasetBuilder` with SHA-256 `DatasetManifest` & JSONL export, `v2` & `v3` 96h multi-seed suites |
| **Temporal Features** | `backend/app/features/` | `FeatureExtractor` (146 causal features across 7 families), `NativeNaNAdapter`, `ImputedScaledAdapter` |
| **Predictive Models** | `backend/app/models_ml/` | `RuleBaselinePredictor`, `LogisticRiskPredictor`, `RandomForestRiskPredictor`, `XGBoostRiskPredictor`, non-cumulative ablations `A`/`B`/`C`/`D` |
| **Explainability** | `backend/app/explainability/` | `RuleExplainer`, `LinearExplainer`, `RandomForestSHAPExplainer`, `XGBoostSHAPExplainer`, `LocalExplanation` / `GlobalExplanation` Pydantic v2 contracts |
| **REST API** | `backend/app/api/v1/` | `GET /health`, `/systems`, `POST /telemetry/ingest`, `POST /telemetry/synthetic`, `POST /snapshots/evaluate/{system_id}`, `GET /latest`, `GET /history` |
| **Dashboard UI** | `frontend/src/` | React 18 + TypeScript + Vite monitoring console (system registration, 7 synthetic burst presets, 5D snapshot cards, quality & history views) |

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

- Interactive API docs: `http://127.0.0.1:8000/docs`

### 3. Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

- Dashboard UI: `http://localhost:5173/` (proxies `/api` to `http://127.0.0.1:8000`)

---

## Live End-to-End Synthetic Demo

Run the 5-scenario live **PostgreSQL 18 → 5D Monitoring → Temporal Features → XGBoost → SHAP Explainability** demonstration (`normal_operation`, `gradual_data_drift`, `security_anomaly`, `combined_multi_dimensional`, `recovery_period`):

```powershell
cd backend
.\.venv\Scripts\python.exe scripts\demo_synthetic_pipeline.py
```

*(Pass `--allow-sqlite-fallback` if running without Docker/PostgreSQL.)*

<details>
<summary><strong>Sample Live PostgreSQL 18 Output (Observed)</strong></summary>

```text
1. Training XGBoost (Ablation D) on dataset_v3_96h_predictive_multiseed (seed=101)...
2. Connected to live PostgreSQL 18 database.

=== NORMAL_OPERATION ===
  Ingested: 46 events | Snapshots: 46
  Ground Truth: phase=normal, incident=False, severity=low, affected=[]
  5D Snapshot:  overall=0.049 (low), quality=1.000
  XGBoost Risk: score=0.0321, is_alert=False
  Explanation:  Normal risk level (predicted score 3.2%). Primary associated dimension: drift; secondary: performance.

=== GRADUAL_DATA_DRIFT ===
  Ingested: 46 events | Snapshots: 46
  Ground Truth: phase=active, incident=True, severity=high, affected=['drift']
  5D Snapshot:  overall=0.096 (low), quality=1.000
  XGBoost Risk: score=0.9942, is_alert=True
  Explanation:  Elevated risk alert (predicted score 99.4%). Primary associated dimension: drift; secondary: performance. Top risk-increasing features: overall__score_latest, cross__score_dispersion.
```

</details>

---

## Verification & Quality Checks

### Backend (`ruff`, `mypy`, `pytest` incl. live PostgreSQL 18)

```powershell
cd backend
.\.venv\Scripts\ruff.exe check app tests scripts
.\.venv\Scripts\mypy.exe app scripts
.\.venv\Scripts\pytest.exe -v
```

*Latest verified result: `ruff` clean, `mypy` clean across `68` source files, `pytest` **`61 passed, 0 failed, 0 skipped`**.*

### Frontend (`tsc`, `vitest`, `vite build`)

```powershell
cd frontend
npm run typecheck
npm test
npm run build
```

*Latest verified result: `tsc --noEmit` clean, `vitest` **`1 passed`**, `vite build` clean (`1577` modules).*

---

## Documentation & Audit Trail

All architecture blueprints, implementation reports, and independent audits live in [`docs/`](docs/):

- [`docs/phase_1_2_verification_report.md`](docs/phase_1_2_verification_report.md) → [`docs/phase_1_4_3_dataset_integrity_report.md`](docs/phase_1_4_3_dataset_integrity_report.md)
- [`docs/phase_2_1_experimental_protocol.md`](docs/phase_2_1_experimental_protocol.md) & [`docs/phase_2_2_temporal_feature_implementation_report.md`](docs/phase_2_2_temporal_feature_implementation_report.md)
- [`docs/phase_2_3_predictive_modelling_implementation_report.md`](docs/phase_2_3_predictive_modelling_implementation_report.md), [`docs/phase_2_3_1_predictive_benchmark_validation_report.md`](docs/phase_2_3_1_predictive_benchmark_validation_report.md) & [`docs/phase_2_3_1_independent_audit_report.md`](docs/phase_2_3_1_independent_audit_report.md)
- [`docs/phase_2_4_explainability_implementation_report.md`](docs/phase_2_4_explainability_implementation_report.md) & [`docs/phase_2_4_independent_explainability_audit_report.md`](docs/phase_2_4_independent_explainability_audit_report.md)
- [`docs/synthetic_data_demonstration_readiness_report.md`](docs/synthetic_data_demonstration_readiness_report.md) & [`docs/final_pre_demo_verification_report.md`](docs/final_pre_demo_verification_report.md)

---

## License

Copyright 2026 Abhirup Mandal. Licensed under the [Apache License, Version 2.0](LICENSE).
