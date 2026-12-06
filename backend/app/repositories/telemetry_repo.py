"""Repository for TelemetryEvent persistence and windowed queries."""

import uuid
from datetime import datetime

from sqlalchemy import select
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
