"""Telemetry ingestion and synthetic telemetry endpoints."""

import uuid
from statistics import fmean

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.core.security import verify_api_key
from app.db.session import get_db_session
from app.models.telemetry import TelemetryEvent
from app.repositories.system_repo import SystemRepository
from app.repositories.telemetry_repo import TelemetryRepository
from app.schemas.telemetry import (
    SyntheticGenerateRequest,
    TelemetryIngestBatchRequest,
    TelemetryIngestItem,
    TelemetryIngestResponse,
    TelemetryQualityReport,
)
from app.services.quality_scorer import assess_telemetry_quality
from app.services.snapshot_service import SnapshotService
from app.services.synthetic_service import generate_synthetic_events

router = APIRouter(prefix="/telemetry", tags=["telemetry"], dependencies=[Depends(verify_api_key)])


async def _persist_batch(
    session: AsyncSession,
    items: list[TelemetryIngestItem],
) -> TelemetryIngestResponse:
    sys_repo = SystemRepository(session)
    tel_repo = TelemetryRepository(session)

    verified_systems: set[uuid.UUID] = set()
    for item in items:
        if item.system_id not in verified_systems:
            if await sys_repo.get_by_id(item.system_id) is None:
                raise NotFoundError(f"AI system '{item.system_id}' not found.")
            verified_systems.add(item.system_id)

    batch_id = uuid.uuid4()
    orm_events: list[TelemetryEvent] = []
    reports: list[TelemetryQualityReport] = []

    for item in items:
        qa = assess_telemetry_quality(item)
        event_id = uuid.uuid4()
        orm_events.append(
            TelemetryEvent(
                id=event_id,
                system_id=item.system_id,
                event_timestamp=item.timestamp,
                batch_id=batch_id,
                source=item.source.value,
                schema_version=item.schema_version,
                raw_metrics=item.metrics.model_dump(mode="json"),
                missing_fields=qa.missing_fields,
                data_quality_score=qa.data_quality_score,
                quality_flags=qa.quality_flags,
            )
        )
        reports.append(
            TelemetryQualityReport(
                event_id=event_id,
                data_quality_score=qa.data_quality_score,
                missing_fields=qa.missing_fields,
                quality_flags=qa.quality_flags,
            )
        )

    await tel_repo.add_many(orm_events)
    avg_q = round(fmean(r.data_quality_score for r in reports), 4)
    return TelemetryIngestResponse(
        batch_id=batch_id,
        ingested_count=len(reports),
        avg_quality_score=avg_q,
        events=reports,
    )


@router.post("/ingest", response_model=TelemetryIngestResponse, status_code=status.HTTP_201_CREATED)
async def ingest_telemetry(
    payload: TelemetryIngestBatchRequest,
    session: AsyncSession = Depends(get_db_session),
) -> TelemetryIngestResponse:
    response = await _persist_batch(session, payload.events)
    await session.commit()
    return response


@router.post("/synthetic", status_code=status.HTTP_201_CREATED)
async def generate_and_ingest_synthetic(
    payload: SyntheticGenerateRequest,
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    events = generate_synthetic_events(
        system_id=payload.system_id,
        scenario=payload.scenario,
        count=payload.count,
        seed=payload.seed,
    )
    ingest_result = await _persist_batch(session, events)
    snapshot_id: uuid.UUID | None = None
    if payload.evaluate_after_ingest:
        snapshot = await SnapshotService(session).evaluate_and_store(
            system_id=payload.system_id,
            window_minutes=max(60, payload.count + 5),
        )
        snapshot_id = snapshot.id
    await session.commit()
    return {
        "ingest": ingest_result.model_dump(mode="json"),
        "snapshot_id": str(snapshot_id) if snapshot_id else None,
    }
