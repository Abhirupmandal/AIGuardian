"""Repository for TelemetryEvent persistence, duplicate lookup, and windowed queries."""

import uuid
from datetime import datetime

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.telemetry import TelemetryEvent


class TelemetryRepository:
    """Encapsulates TelemetryEvent database queries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def add_many(self, events: list[TelemetryEvent]) -> list[TelemetryEvent]:
        self.session.add_all(events)
        await self.session.flush()
        return events

    async def find_existing_duplicates(
        self,
        system_id: uuid.UUID,
        client_event_ids: list[uuid.UUID],
        payload_hashes: list[str],
    ) -> tuple[set[uuid.UUID], set[str]]:
        """Return sets of already-persisted client_event_ids and payload_hashes for a system."""
        conditions = []
        if client_event_ids:
            conditions.append(TelemetryEvent.client_event_id.in_(client_event_ids))
        if payload_hashes:
            conditions.append(TelemetryEvent.payload_hash.in_(payload_hashes))
        if not conditions:
            return set(), set()

        stmt = select(TelemetryEvent.client_event_id, TelemetryEvent.payload_hash).where(
            TelemetryEvent.system_id == system_id,
            or_(*conditions),
        )
        rows = (await self.session.execute(stmt)).all()
        existing_ids = {r[0] for r in rows if r[0] is not None}
        existing_hashes = {r[1] for r in rows if r[1]}
        return existing_ids, existing_hashes

    async def list_window(
        self,
        system_id: uuid.UUID,
        window_start: datetime,
        window_end: datetime,
    ) -> list[TelemetryEvent]:
        stmt = (
            select(TelemetryEvent)
            .where(
                TelemetryEvent.system_id == system_id,
                TelemetryEvent.event_timestamp >= window_start,
                TelemetryEvent.event_timestamp <= window_end,
            )
            .order_by(TelemetryEvent.event_timestamp.asc())
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
