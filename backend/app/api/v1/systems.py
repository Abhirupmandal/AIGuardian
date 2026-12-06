"""AI Systems registry endpoints."""

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, NotFoundError
from app.core.security import verify_api_key
from app.db.session import get_db_session
from app.models.system import AISystem
from app.repositories.system_repo import SystemRepository
from app.schemas.system import SystemCreate, SystemResponse

router = APIRouter(prefix="/systems", tags=["systems"], dependencies=[Depends(verify_api_key)])


@router.post("", response_model=SystemResponse, status_code=status.HTTP_201_CREATED)
async def create_system(
    payload: SystemCreate,
    session: AsyncSession = Depends(get_db_session),
) -> AISystem:
    repo = SystemRepository(session)
    if await repo.get_by_slug(payload.slug) is not None:
        raise ConflictError(f"AI system with slug '{payload.slug}' already exists.")

    system = AISystem(
        slug=payload.slug,
        name=payload.name,
        model_version=payload.model_version,
        environment=payload.environment,
        risk_tier=payload.risk_tier,
        baseline_config=payload.baseline_config,
        thresholds_config=payload.thresholds_config,
    )
    created = await repo.create(system)
    await session.commit()
    return created


@router.get("", response_model=list[SystemResponse])
async def list_systems(session: AsyncSession = Depends(get_db_session)) -> list[AISystem]:
    return await SystemRepository(session).list_all()


@router.get("/{system_id}", response_model=SystemResponse)
async def get_system(
    system_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
) -> AISystem:
    system = await SystemRepository(session).get_by_id(system_id)
    if system is None:
        raise NotFoundError(f"AI system '{system_id}' not found.")
    return system
