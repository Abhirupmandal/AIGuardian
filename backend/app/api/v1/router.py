"""Aggregated v1 API router."""

from fastapi import APIRouter

from app.api.v1 import health, snapshots, systems, telemetry

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(systems.router)
api_router.include_router(telemetry.router)
api_router.include_router(snapshots.router)
