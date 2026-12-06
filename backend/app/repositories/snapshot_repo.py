"""Repository for MetricSnapshot persistence and historical queries."""

import uuid
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.snapshot import MetricSnapshot


class SnapshotRepository:
    """Encapsulates MetricSnapshot database queries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create(self, snapshot: MetricSnapshot) -> MetricSnapshot:
        self.session.add(snapshot)
        await self.session.flush()
        await self.session.refresh(snapshot)
        return snapshot

    async def get_latest(self, system_id: uuid.UUID) -> MetricSnapshot | None:
        stmt = (
            select(MetricSnapshot)
            .where(MetricSnapshot.system_id == system_id)
            .order_by(MetricSnapshot.snapshot_timestamp.desc())
            .limit(1)
        )
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_history(
        self,
        system_id: uuid.UUID,
        from_ts: datetime | None = None,
        to_ts: datetime | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[MetricSnapshot], int]:
        filters = [MetricSnapshot.system_id == system_id]
        if from_ts is not None:
            filters.append(MetricSnapshot.snapshot_timestamp >= from_ts)
        if to_ts is not None:
            filters.append(MetricSnapshot.snapshot_timestamp <= to_ts)

        count_stmt = select(func.count()).select_from(MetricSnapshot).where(*filters)
        total = (await self.session.execute(count_stmt)).scalar_one()

        items_stmt = (
            select(MetricSnapshot)
            .where(*filters)
            .order_by(MetricSnapshot.snapshot_timestamp.desc())
            .limit(limit)
            .offset(offset)
        )
        items = list((await self.session.execute(items_stmt)).scalars().all())
        return items, int(total)
