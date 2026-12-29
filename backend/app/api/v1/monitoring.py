"""Tier 1 Open Source Telemetry & Risk Normalization API endpoints."""

import logging
import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import NotFoundError
from app.core.security import verify_api_key
from app.db.session import get_db_session, get_session_factory
from app.monitoring.operational_monitor import OperationalMonitor
from app.monitoring.service import Tier1MonitoringService, _to_response
from app.repositories.system_repo import SystemRepository
from app.schemas.monitoring import (
    OperationalHealthResponse,
    Tier1MonitorRequest,
    Tier1MonitorResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/monitoring", tags=["monitoring"], dependencies=[Depends(verify_api_key)]
)


async def _run_background_assessment(
    system_id: uuid.UUID,
    payload: Tier1MonitorRequest,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        try:
            await Tier1MonitoringService(session).assess_system(
                system_id=system_id, payload=payload
            )
            await session.commit()
        except Exception:
            await session.rollback()
            logger.exception("Background Tier 1 assessment failed for system_id=%s", system_id)


@router.post(
    "/assess/{system_id}",
    response_model=Tier1MonitorResponse,
    status_code=status.HTTP_201_CREATED,
)
async def assess_system_tier1(
    system_id: uuid.UUID,
    payload: Tier1MonitorRequest,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(get_db_session),
    session_factory: async_sessionmaker[AsyncSession] = Depends(get_session_factory),
) -> Tier1MonitorResponse:
    """Run Tier 1 open-source monitoring assessments for a registered AI system."""
    if payload.run_in_background:
        system = await SystemRepository(session).get_by_id(system_id)
        if system is None:
            raise NotFoundError(f"AI system '{system_id}' not found.")
        background_tasks.add_task(_run_background_assessment, system_id, payload, session_factory)
        return Tier1MonitorResponse(
            system_id=system_id,
            status="scheduled",
            overall_risk_score=None,
            risk_level=None,
            snapshot_id=None,
            assessments={},
        )

    result = await Tier1MonitoringService(session).assess_system(
        system_id=system_id, payload=payload
    )
    await session.commit()
    return result


@router.get("/operational", response_model=OperationalHealthResponse)
async def get_operational_health() -> OperationalHealthResponse:
    """Return live FastAPI operational health (5xx rate, P95 latency, CPU/RAM via psutil)."""
    assessment = OperationalMonitor().evaluate()
    return OperationalHealthResponse(assessment=_to_response(assessment))
