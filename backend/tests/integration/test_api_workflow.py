"""Integration tests for auth enforcement, weight validation, and snapshot workflow."""

import uuid

import pytest
from httpx import AsyncClient


@pytest.mark.asyncio
async def test_health_endpoint_is_public(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/health", headers={"X-API-Key": ""})
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/systems"),
        ("POST", "/api/v1/systems"),
        ("GET", f"/api/v1/systems/{uuid.uuid4()}"),
        ("POST", "/api/v1/telemetry/ingest"),
        ("POST", "/api/v1/telemetry/synthetic"),
        ("POST", f"/api/v1/snapshots/evaluate/{uuid.uuid4()}"),
        ("GET", f"/api/v1/snapshots/{uuid.uuid4()}/latest"),
        ("GET", f"/api/v1/snapshots/{uuid.uuid4()}/history"),
    ],
)
async def test_all_protected_routes_reject_missing_and_invalid_api_key(
    client: AsyncClient, method: str, path: str
) -> None:
    missing = await client.request(method, path, headers={"X-API-Key": ""})
    assert missing.status_code == 401
    assert missing.json()["error"]["code"] == "AUTHENTICATION_ERROR"

    invalid = await client.request(method, path, headers={"X-API-Key": "invalid-key"})
    assert invalid.status_code == 401
    assert invalid.json()["error"]["code"] == "AUTHENTICATION_ERROR"


@pytest.mark.asyncio
async def test_per_system_weight_validation(client: AsyncClient) -> None:
    bad_sum = await client.post(
        "/api/v1/systems",
        json={
            "slug": "bad-weights-sys",
            "name": "Bad Weights",
            "model_version": "1.0.0",
            "thresholds_config": {
                "weight_drift": 0.5,
                "weight_performance": 0.5,
                "weight_fairness": 0.5,
                "weight_security": 0.0,
                "weight_operational_health": 0.0,
            },
        },
    )
    assert bad_sum.status_code == 422

    neg_weight = await client.post(
        "/api/v1/systems",
        json={
            "slug": "neg-weight-sys",
            "name": "Negative Weight",
            "model_version": "1.0.0",
            "thresholds_config": {"weight_security": -0.1},
        },
    )
    assert neg_weight.status_code == 422


@pytest.mark.asyncio
async def test_full_telemetry_to_snapshot_history_workflow(client: AsyncClient) -> None:
    sys_resp = await client.post(
        "/api/v1/systems",
        json={
            "slug": "fraud-detector-v1",
            "name": "Fraud Detector v1",
            "model_version": "1.2.0",
            "environment": "prod",
            "risk_tier": "critical",
            "baseline_config": {"baseline_accuracy": 0.94, "latency_sla_ms": 200.0},
            "thresholds_config": {
                "drift_psi_critical": 0.5,
                "weight_drift": 0.30,
                "weight_performance": 0.25,
                "weight_fairness": 0.15,
                "weight_security": 0.20,
                "weight_operational_health": 0.10,
            },
        },
    )
    assert sys_resp.status_code == 201
    system_id = sys_resp.json()["id"]

    syn_resp = await client.post(
        "/api/v1/telemetry/synthetic",
        json={
            "system_id": system_id,
            "scenario": "security_incident",
            "count": 8,
            "seed": 7,
            "evaluate_after_ingest": True,
        },
    )
    assert syn_resp.status_code == 201
    body = syn_resp.json()
    assert body["ingest"]["ingested_count"] == 8
    assert body["snapshot_id"] is not None

    latest_resp = await client.get(f"/api/v1/snapshots/{system_id}/latest")
    assert latest_resp.status_code == 200
    latest = latest_resp.json()
    assert latest["sample_count"] == 8
    assert set(latest["dimension_scores"].keys()) == {
        "drift",
        "performance",
        "fairness",
        "security",
        "operational_health",
    }
    assert latest["dimension_scores"]["security"]["risk_score"] >= 0.75

    # Ingest partial telemetry (missing 4 dimensions -> must NOT be treated as 0 risk)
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
    assert len(ingest_resp.json()["events"][0]["missing_fields"]) > 0

    eval_resp = await client.post(f"/api/v1/snapshots/evaluate/{system_id}")
    assert eval_resp.status_code == 201

    hist_resp = await client.get(f"/api/v1/snapshots/{system_id}/history")
    assert hist_resp.status_code == 200
    assert hist_resp.json()["total"] == 2
