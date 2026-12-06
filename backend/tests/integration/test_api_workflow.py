"""Integration tests for auth enforcement, duplicates, weights, and reproducibility."""

import uuid
from datetime import UTC, datetime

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

    bad_outlier = await client.post(
        "/api/v1/systems",
        json={
            "slug": "bad-outlier-sys",
            "name": "Bad Outlier",
            "model_version": "1.0.0",
            "thresholds_config": {"drift_psi_outlier_upper": 0.0},
        },
    )
    assert bad_outlier.status_code == 422


@pytest.mark.asyncio
async def test_duplicate_detection_and_snapshot_reproducibility(client: AsyncClient) -> None:
    sys_resp = await client.post(
        "/api/v1/systems",
        json={
            "slug": "repro-detector-v1",
            "name": "Reproducibility Detector",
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

    ts = datetime.now(UTC).isoformat()
    client_event_id = str(uuid.uuid4())
    dup_resp = await client.post(
        "/api/v1/telemetry/ingest",
        json={
            "events": [
                {
                    "event_id": client_event_id,
                    "system_id": system_id,
                    "timestamp": ts,
                    "metrics": {"drift": {"feature_psi": 0.08}},
                },
                {
                    "event_id": client_event_id,
                    "system_id": system_id,
                    "timestamp": ts,
                    "metrics": {"drift": {"feature_psi": 0.08}},
                },
            ]
        },
    )
    assert dup_resp.status_code == 201
    dup_body = dup_resp.json()
    assert dup_body["ingested_count"] == 1
    assert dup_body["duplicate_count"] == 1
    assert dup_body["events"][1]["is_duplicate"] is True

    # Identical payload WITHOUT client event_id must NOT be treated as duplicate
    no_id_resp = await client.post(
        "/api/v1/telemetry/ingest",
        json={
            "events": [
                {
                    "system_id": system_id,
                    "timestamp": ts,
                    "metrics": {"drift": {"feature_psi": 0.08}},
                },
                {
                    "system_id": system_id,
                    "timestamp": ts,
                    "metrics": {"drift": {"feature_psi": 0.08}},
                },
            ]
        },
    )
    assert no_id_resp.status_code == 201
    assert no_id_resp.json()["ingested_count"] == 2
    assert no_id_resp.json()["duplicate_count"] == 0

    eval_resp = await client.post(f"/api/v1/snapshots/evaluate/{system_id}")
    assert eval_resp.status_code == 201
    snap = eval_resp.json()
    assert snap["schema_version"] == "1.3.0"
    assert snap["calculation_version"] == "1.3.0"
    assert snap["dimension_weights"]["drift"] == 0.30
    assert snap["sample_count"] == 3
    assert len(snap["source_event_ids"]) == 3
    assert snap["dimension_scores"]["drift"]["confidence"] is None
    assert snap["dimension_scores"]["drift"]["indicator_coverage"] == 0.3333
    assert set(snap["missing_dimensions"]) == {
        "performance",
        "fairness",
        "security",
        "operational_health",
    }
    assert snap["data_quality_summary"]["low_quality_warning"] is True
    assert "drift" in snap["normalization_metadata"]
    assert "drift" in snap["measurement_availability"]
