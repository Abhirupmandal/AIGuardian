"""Metric Snapshot evaluation and historical query endpoints."""

import uuid
from datetime import datetime

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.core.security import verify_api_key
from app.db.session import get_db_session
from app.models.snapshot import MetricSnapshot
from app.repositories.snapshot_repo import SnapshotRepository
from app.schemas.snapshot import (
    EvaluateSnapshotRequest,
    MetricSnapshotResponse,
    SnapshotHistoryResponse,
)
from app.services.snapshot_service import SnapshotService

router = APIRouter(prefix="/snapshots", tags=["snapshots"], dependencies=[Depends(verify_api_key)])


@router.post(
    "/evaluate/{system_id}",
    response_model=MetricSnapshotResponse,
    status_code=status.HTTP_201_CREATED,
)
async def evaluate_snapshot(
    system_id: uuid.UUID,
    payload: EvaluateSnapshotRequest | None = None,
    session: AsyncSession = Depends(get_db_session),
) -> MetricSnapshot:
    req = payload or EvaluateSnapshotRequest()
    snapshot = await SnapshotService(session).evaluate_and_store(
        system_id=system_id,
        window_minutes=req.window_minutes,
    )
    await session.commit()
    return snapshot


@router.get("/{system_id}/latest", response_model=MetricSnapshotResponse)
async def get_latest_snapshot(
    system_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> MetricSnapshot:
    snapshot = await SnapshotRepository(session).get_latest(system_id)
    if snapshot is None:
        raise NotFoundError(f"No metric snapshots found for system '{system_id}'.")
    return snapshot


@router.get("/{system_id}/history", response_model=SnapshotHistoryResponse)
async def get_snapshot_history(
    system_id: uuid.UUID,
    from_ts: datetime | None = Query(default=None),
    to_ts: datetime | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_db_session),
) -> SnapshotHistoryResponse:
    items, total = await SnapshotRepository(session).list_history(
        system_id=system_id,
        from_ts=from_ts,
        to_ts=to_ts,
        limit=limit,
        offset=offset,
    )
    return SnapshotHistoryResponse(
        system_id=system_id,
        total=total,
        items=[MetricSnapshotResponse.model_validate(item) for item in items],
    )
