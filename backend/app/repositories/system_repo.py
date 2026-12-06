"""Repository for AISystem persistence."""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.system import AISystem


class SystemRepository:
    """Encapsulates AISystem database queries."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_by_id(self, system_id: uuid.UUID) -> AISystem | None:
        result = await self.session.execute(select(AISystem).where(AISystem.id == system_id))
        return result.scalar_one_or_none()

    async def get_by_slug(self, slug: str) -> AISystem | None:
        result = await self.session.execute(select(AISystem).where(AISystem.slug == slug))
        return result.scalar_one_or_none()

    async def list_all(self) -> list[AISystem]:
        result = await self.session.execute(select(AISystem).order_by(AISystem.created_at.desc()))
        return list(result.scalars().all())

    async def create(self, system: AISystem) -> AISystem:
        self.session.add(system)
        await self.session.flush()
        await self.session.refresh(system)
        return system
