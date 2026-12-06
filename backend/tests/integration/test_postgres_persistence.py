"""Live PostgreSQL 18 integration tests (runs when PostgreSQL is reachable)."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import get_settings
from app.db.session import get_db_session
from app.main import create_app


@pytest.mark.asyncio
async def test_live_postgres_telemetry_and_snapshot_reproducibility() -> None:
    """Verify full Phase 1.3 contract persistence directly against PostgreSQL 18."""
    settings = get_settings()
    if not settings.database_url.startswith("postgresql"):
        pytest.skip("DATABASE_URL is not PostgreSQL.")

    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception as exc:
        await engine.dispose()
        pytest.skip(f"PostgreSQL not reachable: {exc}")

    factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)
    app = create_app()

    async def override_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app.dependency_overrides[get_db_session] = override_db
    slug = f"pg18-p13-{uuid.uuid4().hex[:8]}"

    try:
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://pg-test",
            headers={"X-API-Key": settings.api_key},
        ) as client:
            sys_resp = await client.post(
                "/api/v1/systems",
                json={
                    "slug": slug,
                    "name": "PG18 Phase 1.3 System",
                    "model_version": "1.3.0",
                    "environment": "prod",
                    "risk_tier": "high",
                },
            )
            assert sys_resp.status_code == 201
            system_id = sys_resp.json()["id"]

            ing_resp = await client.post(
                "/api/v1/telemetry/ingest",
                json={
                    "events": [
                        {
                            "event_id": str(uuid.uuid4()),
                            "system_id": system_id,
                            "timestamp": datetime.now(UTC).isoformat(),
                            "schema_version": "1.1.0",
                            "model_info": {"model_id": slug, "model_version": "1.3.0"},
                            "context": {"environment": "prod", "region": "us-east-1"},
                            "metrics": {
                                "drift": {"feature_psi": 0.14},
                                "performance": {"accuracy": 0.90, "latency_p95_ms": 180.0},
                                "fairness": {"demographic_parity_diff": 0.05},
                                "security": {"prompt_injection_rate": 0.005},
                                "operational_health": {"availability_ratio": 0.999},
                            },
                        }
                    ]
                },
            )
            assert ing_resp.status_code == 201
            event_id = ing_resp.json()["events"][0]["event_id"]

            snap_resp = await client.post(f"/api/v1/snapshots/evaluate/{system_id}")
            assert snap_resp.status_code == 201
            snap = snap_resp.json()
            assert snap["schema_version"] == "1.3.0"
            assert snap["source_event_ids"] == [event_id]
            assert snap["dimension_weights"] == {
                "drift": 0.2,
                "performance": 0.2,
                "fairness": 0.2,
                "security": 0.2,
                "operational_health": 0.2,
            }

            hist_resp = await client.get(f"/api/v1/snapshots/{system_id}/history")
            assert hist_resp.status_code == 200
            assert hist_resp.json()["total"] == 1
    finally:
        await engine.dispose()
