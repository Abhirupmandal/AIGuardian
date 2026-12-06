"""TelemetryEvent ORM model."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import DateTime, ForeignKey, Index, Numeric, String, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, JSONType, StringArrayType


class TelemetryEvent(Base):
    """Raw telemetry payload with data-quality and provenance metadata."""

    __tablename__ = "telemetry_events"
    __table_args__ = (
        Index("idx_telemetry_system_time", "system_id", "event_timestamp"),
        Index("idx_telemetry_payload_hash", "system_id", "payload_hash"),
        Index(
            "uq_telemetry_system_client_event_id",
            "system_id",
            "client_event_id",
            unique=True,
            postgresql_where=text("client_event_id IS NOT NULL"),
            sqlite_where=text("client_event_id IS NOT NULL"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    client_event_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    system_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ai_systems.id", ondelete="CASCADE"),
        nullable=False,
    )
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    batch_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False)
    model_version: Mapped[str | None] = mapped_column(String(64), nullable=True)
    payload_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    source_info: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    context_metadata: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    raw_metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    missing_fields: Mapped[list[str]] = mapped_column(StringArrayType, nullable=False, default=list)
    data_quality_score: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False)
    quality_flags: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)

    system = relationship("AISystem", back_populates="telemetry_events")
