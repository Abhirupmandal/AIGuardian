"""Integration tests for end-to-end API and snapshot workflow."""

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint_is_public(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/health", headers={"X-API-Key": ""})
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
async def test_auth_rejects_invalid_api_key(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/systems", headers={"X-API-Key": "wrong-key"})
    assert resp.status_code == 401
    assert resp.json()["error"]["code"] == "AUTHENTICATION_ERROR"


@pytest.mark.asyncio
async def test_full_telemetry_to_snapshot_history_workflow(client: AsyncClient) -> None:
    # 1. Register AI System
    sys_resp = await client.post(
        "/api/v1/systems",
        json={
            "slug": "fraud-detector-v1",
            "name": "Fraud Detector v1",
            "model_version": "1.2.0",
            "environment": "prod",
            "risk_tier": "critical",
            "baseline_config": {"baseline_accuracy": 0.94, "latency_sla_ms": 200.0},
            "thresholds_config": {"drift_psi_critical": 0.5},
        },
    )
    assert sys_resp.status_code == 201
    system_id = sys_resp.json()["id"]

    # 2. Generate & ingest synthetic data-drift scenario + auto-evaluate
    syn_resp = await client.post(
        "/api/v1/telemetry/synthetic",
        json={
            "system_id": system_id,
            "scenario": "data_drift",
            "count": 8,
            "seed": 7,
            "evaluate_after_ingest": True,
        },
    )
    assert syn_resp.status_code == 201
    body = syn_resp.json()
    assert body["ingest"]["ingested_count"] == 8
    assert body["snapshot_id"] is not None

    # 3. Fetch latest snapshot
    latest_resp = await client.get(f"/api/v1/snapshots/{system_id}/latest")
    assert latest_resp.status_code == 200
    latest = latest_resp.json()
    assert latest["sample_count"] == 8
    assert latest["dimension_scores"]["drift"]["risk_score"] >= 0.50

    # 4. Ingest degraded telemetry and re-evaluate
    ingest_resp = await client.post(
        "/api/v1/telemetry/ingest",
        json={
            "events": [
                {
                    "system_id": system_id,
                    "metrics": {"drift": {"feature_psi": 0.04}},
                }
            ]
        },
    )
    assert ingest_resp.status_code == 201
    assert ingest_resp.json()["events"][0]["missing_fields"]

    eval_resp = await client.post(f"/api/v1/snapshots/evaluate/{system_id}")
    assert eval_resp.status_code == 201

    # 5. Query historical snapshots
    hist_resp = await client.get(f"/api/v1/snapshots/{system_id}/history")
    assert hist_resp.status_code == 200
    assert hist_resp.json()["total"] == 2
