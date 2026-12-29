# AIGuardian Tier 1 Open Source Telemetry & Risk Normalization Stack

## 1. Overview

The Tier 1 Telemetry and Risk Normalization layer monitors registered post-deployment AI systems (`AISystem`) across five dimensions using CPU-efficient open-source libraries suitable for an 8 GB RAM development environment:

| Dimension | Libraries | Key Capabilities |
| :--- | :--- | :--- |
| **Data Drift** | `evidently`, `scipy` | Tabular drift via Evidently `DataDriftPreset`; SciPy `ks_2samp`, `wasserstein_distance` (numerical), and `jensenshannon` (categorical). |
| **Performance Degradation** | `nannyml`, `scikit-learn` | Scikit-learn (`roc_auc`, `accuracy`, `f1`, `log_loss`, `brier_score`, `error_rate`) when `y_true` is present; NannyML `CBPE` when labels are delayed/unavailable. |
| **Fairness Issues** | `fairlearn` | `demographic_parity_difference`, `equalized_odds_difference`, `demographic_parity_ratio`, and per-group `MetricFrame` selection rates. |
| **Security Anomalies** | `pyod` | Lightweight unsupervised anomaly detection with `ECOD` and `IForest`, supporting model fitting/caching and `decision_function` / `predict`. |
| **Operational Health** | `psutil`, `prometheus-fastapi-instrumentator` | FastAPI HTTP 5xx error rate, P95 request latency, Prometheus `/metrics` exposure, and `psutil` CPU/RAM utilization. |

## 2. Reusable Risk Normalization Architecture

All normalization logic is centralized in [`normalization.py`](../backend/app/engines/normalization.py):

- **Bounded Scores**: Every completed assessment produces a finite score clipped to `[0.0, 1.0]` via `validate_and_clip_score`.
- **Explicit Statuses** (`AssessmentStatus`):
  - `completed`: Assessment succeeded with valid normalized `risk_score` in `[0.0, 1.0]`.
  - `insufficient_data`: Missing required columns, labels, sensitive attributes, or fewer rows than `min_samples` (`risk_score = None`, never silently `0.0`).
  - `unavailable`: Monitoring dependency or data source unavailable.
  - `failed`: Execution or validation error (`risk_score = None`).
- **Metric-Aware Normalization**:
  - Higher-is-better (`roc_auc`, `accuracy`, `f1`): `clip((baseline - current) / max_drop_tolerance, 0, 1)`
  - Lower-is-better (`log_loss`, `brier_score`, `error_rate`): `clip((current - baseline) / max_increase_tolerance, 0, 1)`
  - Fairness magnitude: `clip(abs(disparity) / max_tolerance, 0, 1)`
  - Security anomaly rate: `anomalous_requests / total_monitored_requests`
  - Operational risk: `0.5 * error_rate + 0.5 * clip(p95_ms / sla_ms, 0, 1)` (with optional `psutil` CPU/RAM policy via `operational_include_resource_policy`).

## 3. Configuration Parameters

Default thresholds, tolerances, and resource limits are configured in [`config.py`](../backend/app/core/config.py) (`Settings`) and can be overridden per registered `AISystem` via `baseline_config` and `thresholds_config`:

- `monitoring_max_batch_rows` (default `5000`): Caps tabular batch rows per evaluation for 8 GB RAM efficiency.
- `drift_ks_alpha` (`0.05`), `drift_max_wasserstein` (`1.0`), `drift_js_max` (`1.0`), `drift_min_samples` (`10`)
- `performance_max_drop_tolerance` (`0.25`), `performance_min_samples` (`20`)
- `fairness_max_dp_diff_tolerance` (`0.25`), `fairness_max_eo_diff_tolerance` (`0.25`), `fairness_min_samples` (`20`)
- `security_default_algorithm` (`"ecod"`), `security_contamination` (`0.05`), `security_min_samples` (`10`)
- `operational_sla_ms` (`250.0`), `operational_include_resource_policy` (`False`), `operational_cpu_threshold` (`0.85`), `operational_ram_threshold` (`0.85`), `operational_resource_weight` (`0.20`), `prometheus_enabled` (`True`)

## 4. Dependency Requirements

Declared in [`pyproject.toml`](../backend/pyproject.toml):

- `evidently>=0.7.0`
- `pandas>=2.2.0,<3.0.0` (pinned `<3.0.0` because `evidently==0.7.23` uses `pandas.core.dtypes.common.infer_dtype_from_object`, which was removed in pandas 3.x)
- `scipy>=1.14.0`
- `nannyml>=0.13.0`
- `scikit-learn>=1.5.0`
- `fairlearn>=0.12.0`
- `pyod>=2.0.0`
- `psutil>=6.0.0`
- `prometheus-fastapi-instrumentator>=7.0.0`

## 5. FastAPI Endpoints

- `POST /api/v1/monitoring/assess/{system_id}` (API key required): Runs Tier 1 monitors for a registered `AISystem`, optionally persists a `MetricSnapshot` and evaluates governance policies (`evaluate_snapshot_policy`), and supports `run_in_background=True` via FastAPI `BackgroundTasks`.
- `GET /api/v1/monitoring/operational` (API key required): Returns live FastAPI HTTP 5xx rate, P95 latency, `psutil` CPU/RAM utilization, and normalized operational risk.
- `GET /metrics`: Prometheus metrics exposed via `prometheus-fastapi-instrumentator`.

### Relationship to Legacy Scalar Telemetry (`app/engines/` & `/api/v1/telemetry/ingest`)

AIGuardian intentionally maintains two complementary evaluation paths that converge on the same `MetricSnapshot` and `evaluate_snapshot_policy` governance workflow:

1. **Scalar Telemetry Path** (`POST /api/v1/telemetry/ingest` → `POST /api/v1/snapshots/evaluate/{system_id}`): Ingests pre-aggregated scalar indicators (`feature_psi`, `accuracy`, `demographic_parity_diff`, etc.) and evaluates them via the five scalar engines in `backend/app/engines/`.
2. **Tier 1 Tabular/Raw Telemetry Path** (`POST /api/v1/monitoring/assess/{system_id}`): Evaluates raw tabular datasets and live HTTP/system telemetry via the open-source monitors in `backend/app/monitoring/` (`evidently`, `scipy`, `nannyml`, `scikit-learn`, `fairlearn`, `pyod`, `psutil`) and converts results via `StructuredRiskAssessment.to_dimension_evaluation()`.

## 6. Running Tests

From `backend/`:

```bash
uv sync --extra dev
uv run --no-sync pytest tests/unit/test_tier1_monitoring.py tests/integration/test_tier1_api.py tests/unit/test_engines.py tests/integration/test_api_workflow.py
```
