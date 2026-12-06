"""Telemetry ingestion and synthetic telemetry endpoints."""

import uuid
from statistics import fmean

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.core.security import verify_api_key
from app.db.session import get_db_session
from app.models.system import AISystem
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
from app.services.quality_scorer import (
    assess_telemetry_quality,
    compute_payload_hash,
    detect_inconsistent_batch_timestamps,
)
from app.services.snapshot_service import SnapshotService
from app.services.synthetic_service import generate_synthetic_events

router = APIRouter(prefix="/telemetry", tags=["telemetry"], dependencies=[Depends(verify_api_key)])


async def _persist_batch(
    session: AsyncSession,
    items: list[TelemetryIngestItem],
) -> TelemetryIngestResponse:
    sys_repo = SystemRepository(session)
    tel_repo = TelemetryRepository(session)

    systems_cache: dict[uuid.UUID, AISystem] = {}
    for item in items:
        if item.system_id not in systems_cache:
            system = await sys_repo.get_by_id(item.system_id)
            if system is None:
                raise NotFoundError(f"AI system '{item.system_id}' not found.")
            systems_cache[item.system_id] = system

    has_inconsistent_ts = detect_inconsistent_batch_timestamps(items)

    # Precompute hashes & lookup existing duplicates per system
    hashes_by_index = [compute_payload_hash(item) for item in items]
    seen_ids_per_sys: dict[uuid.UUID, set[uuid.UUID]] = {}
    seen_hashes_per_sys: dict[uuid.UUID, set[str]] = {}

    for sys_id in systems_cache:
        c_ids = [it.event_id for it in items if it.system_id == sys_id and it.event_id is not None]
        p_hashes = [
            hashes_by_index[idx] for idx, it in enumerate(items) if it.system_id == sys_id
        ]
        ex_ids, ex_hashes = await tel_repo.find_existing_duplicates(sys_id, c_ids, p_hashes)
        seen_ids_per_sys[sys_id] = ex_ids
        seen_hashes_per_sys[sys_id] = ex_hashes

    batch_id = uuid.uuid4()
    orm_events: list[TelemetryEvent] = []
    reports: list[TelemetryQualityReport] = []
    duplicate_count = 0

    for idx, item in enumerate(items):
        p_hash = hashes_by_index[idx]
        sys_seen_ids = seen_ids_per_sys[item.system_id]
        sys_seen_hashes = seen_hashes_per_sys[item.system_id]

        is_dup = (item.event_id is not None and item.event_id in sys_seen_ids) or (
            p_hash in sys_seen_hashes
        )
        if is_dup:
            duplicate_count += 1
        if item.event_id is not None:
            sys_seen_ids.add(item.event_id)
        sys_seen_hashes.add(p_hash)

        qa = assess_telemetry_quality(
            item,
            is_duplicate=is_dup,
            has_inconsistent_timestamp=has_inconsistent_ts,
        )
        event_id = uuid.uuid4()
        system_obj = systems_cache[item.system_id]
        model_ver = (
            item.model_info.model_version
            if item.model_info and item.model_info.model_version
            else system_obj.model_version
        )
        source_info_dict = (
            item.source_info.model_dump(mode="json")
            if item.source_info
            else {"source_type": item.source.value, "collector_id": "rest-api", "channel": "http"}
        )
        context_dict = item.context.model_dump(mode="json") if item.context else {}

        orm_events.append(
            TelemetryEvent(
                id=event_id,
                client_event_id=item.event_id,
                system_id=item.system_id,
                event_timestamp=item.timestamp,
                batch_id=batch_id,
                source=item.source.value,
                schema_version=item.schema_version,
                model_version=model_ver,
                payload_hash=p_hash,
                source_info=source_info_dict,
                context_metadata=context_dict,
                raw_metrics=item.metrics.model_dump(mode="json"),
                missing_fields=qa.missing_fields,
                data_quality_score=qa.data_quality_score,
                quality_flags=qa.quality_flags,
            )
        )
        reports.append(
            TelemetryQualityReport(
                event_id=event_id,
                client_event_id=item.event_id,
                data_quality_score=qa.data_quality_score,
                is_duplicate=is_dup,
                missing_fields=qa.missing_fields,
                quality_flags=qa.quality_flags,
            )
        )

    await tel_repo.add_many(orm_events)
    avg_q = round(fmean(r.data_quality_score for r in reports), 4)
    return TelemetryIngestResponse(
        batch_id=batch_id,
        ingested_count=len(reports),
        duplicate_count=duplicate_count,
        has_inconsistent_timestamps=has_inconsistent_ts,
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
