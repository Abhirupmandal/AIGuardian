"""Integration tests for Tier 1 Open Source Monitoring API and Prometheus."""

from __future__ import annotations

import uuid

import numpy as np
import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.v1.monitoring import _run_background_assessment
from app.db.session import get_session_factory
from app.schemas.monitoring import Tier1MonitorRequest


@pytest.mark.asyncio
async def test_monitoring_routes_require_api_key(client: AsyncClient) -> None:
    resp = await client.get("/api/v1/monitoring/operational", headers={"X-API-Key": ""})
    assert resp.status_code == 401

    resp2 = await client.post(
        f"/api/v1/monitoring/assess/{uuid.uuid4()}",
        json={"include_operational": True},
        headers={"X-API-Key": "wrong-key"},
    )
    assert resp2.status_code == 401


@pytest.mark.asyncio
async def test_prometheus_metrics_and_operational_endpoint(client: AsyncClient) -> None:
    op_resp = await client.get("/api/v1/monitoring/operational")
    assert op_resp.status_code == 200
    body = op_resp.json()
    assert body["assessment"]["dimension"] == "operational_health"
    assert body["assessment"]["status"] == "completed"
    assert 0.0 <= body["assessment"]["risk_score"] <= 1.0
    assert "cpu_percent" in body["assessment"]["evidence"]
    assert "ram_percent" in body["assessment"]["evidence"]

    metrics_resp = await client.get("/metrics", headers={"X-API-Key": ""})
    assert metrics_resp.status_code == 200
    assert "http_request" in metrics_resp.text


@pytest.mark.asyncio
async def test_end_to_end_tier1_assessment_and_snapshot_persistence(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    sys_resp = await client.post(
        "/api/v1/systems",
        json={
            "slug": "tier1-credit-scorer",
            "name": "Tier 1 Credit Scorer",
            "model_version": "2.0.0",
            "environment": "prod",
            "risk_tier": "high",
            "baseline_config": {"baseline_roc_auc": 0.90, "latency_sla_ms": 250.0},
        },
    )
    assert sys_resp.status_code == 201
    system_id = sys_resp.json()["id"]

    rng = np.random.default_rng(99)
    ref_drift = [{"f1": float(x), "cat": "a"} for x in rng.normal(0.0, 1.0, 30)]
    cur_drift = [{"f1": float(x), "cat": "b"} for x in rng.normal(5.0, 1.0, 30)]

    probs_ref = np.clip(rng.beta(2, 2, 40), 0.05, 0.95)
    ref_perf = [
        {"y_true": int(p > 0.5), "y_pred": int(p > 0.5), "y_pred_proba": float(p)}
        for p in probs_ref
    ]
    cur_perf = [
        {"y_pred": int(p > 0.5), "y_pred_proba": float(p)}
        for p in np.clip(rng.uniform(0.4, 0.6, 40), 0.05, 0.95)
    ]

    fairness_rows = [
        {"sensitive_attribute": "group_0" if i < 20 else "group_1", "y_pred": 1 if i < 18 else 0}
        for i in range(40)
    ]

    sec_ref = [
        {"req_rate": float(x), "payload_kb": float(y)}
        for x, y in zip(rng.normal(10.0, 1.0, 30), rng.normal(2.0, 0.2, 30), strict=True)
    ]
    sec_cur = [
        {"req_rate": float(x), "payload_kb": float(y)}
        for x, y in zip(rng.normal(10.0, 1.0, 18), rng.normal(2.0, 0.2, 18), strict=True)
    ] + [
        {"req_rate": 500.0, "payload_kb": 200.0},
        {"req_rate": 550.0, "payload_kb": 220.0},
    ]

    assess_resp = await client.post(
        f"/api/v1/monitoring/assess/{system_id}",
        json={
            "drift": {"reference_data": ref_drift, "current_data": cur_drift},
            "performance": {
                "reference_data": ref_perf,
                "current_data": cur_perf,
                "metric_name": "roc_auc",
            },
            "fairness": {"data": fairness_rows, "metric_name": "demographic_parity_difference"},
            "security": {"reference_data": sec_ref, "current_data": sec_cur, "algorithm": "ecod"},
            "include_operational": True,
            "persist_snapshot": True,
        },
    )
    assert assess_resp.status_code == 201
    res = assess_resp.json()
    assert res["status"] == "completed"
    assert res["snapshot_id"] is not None
    assert 0.0 <= res["overall_risk_score"] <= 1.0
    assert set(res["assessments"].keys()) == {
        "drift",
        "performance",
        "fairness",
        "security",
        "operational_health",
    }

    # Verify snapshot was persisted and is retrievable via existing snapshot API
    latest_resp = await client.get(f"/api/v1/snapshots/{system_id}/latest")
    assert latest_resp.status_code == 200
    assert latest_resp.json()["id"] == res["snapshot_id"]

    # Verify background scheduling mode using FastAPI dependency override for get_session_factory
    test_factory = async_sessionmaker(
        bind=db_session.bind, class_=AsyncSession, expire_on_commit=False
    )
    app_instance = client._transport.app  # type: ignore[attr-defined]
    app_instance.dependency_overrides[get_session_factory] = lambda: test_factory
    bg_resp = await client.post(
        f"/api/v1/monitoring/assess/{system_id}",
        json={"include_operational": True, "run_in_background": True},
    )
    assert bg_resp.status_code == 201
    assert bg_resp.json()["status"] == "scheduled"

    # Verify background assessment failure path handles rollback cleanly without raising
    await _run_background_assessment(
        system_id=uuid.uuid4(),
        payload=Tier1MonitorRequest(include_operational=True),
        session_factory=test_factory,
    )
