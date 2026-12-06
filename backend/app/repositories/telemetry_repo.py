"""Repository for TelemetryEvent persistence, atomic idempotency, and windowed queries."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.telemetry import TelemetryEvent


class TelemetryRepository:
    """Encapsulates TelemetryEvent database queries and atomic idempotent inserts."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def insert_idempotent(self, values: dict[str, Any]) -> bool:
        """Atomically insert event; return False on (system_id, client_event_id) conflict."""
        dialect_name = self.session.bind.dialect.name if self.session.bind else "postgresql"

        if values.get("client_event_id") is None:
            self.session.add(TelemetryEvent(**values))
            await self.session.flush()
            return True

        if dialect_name == "sqlite":
            stmt = (
                sqlite.insert(TelemetryEvent)
                .values(**values)
                .on_conflict_do_nothing(
                    index_elements=["system_id", "client_event_id"],
                    index_where=text("client_event_id IS NOT NULL"),
                )
                .returning(TelemetryEvent.id)
            )
        else:
            stmt = (
                postgresql.insert(TelemetryEvent)
                .values(**values)
                .on_conflict_do_nothing(
                    index_elements=["system_id", "client_event_id"],
                    index_where=text("client_event_id IS NOT NULL"),
                )
                .returning(TelemetryEvent.id)
            )

        result = await self.session.execute(stmt)
        return result.scalar_one_or_none() is not None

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
