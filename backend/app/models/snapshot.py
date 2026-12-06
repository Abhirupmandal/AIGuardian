"""MetricSnapshot ORM model."""

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import Boolean, DateTime, ForeignKey, Index, Integer, Numeric, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, JSONType, StringArrayType


class MetricSnapshot(Base):
    """Immutable, reproducible risk intelligence snapshot across five dimensions."""

    __tablename__ = "metric_snapshots"
    __table_args__ = (Index("idx_snapshots_system_time", "system_id", "snapshot_timestamp"),)

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    system_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ai_systems.id", ondelete="CASCADE"),
        nullable=False,
    )
    schema_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.3.0")
    calculation_version: Mapped[str] = mapped_column(String(16), nullable=False, default="1.3.0")
    snapshot_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=lambda: datetime.now(UTC)
    )
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    overall_risk_score: Mapped[float | None] = mapped_column(Numeric(5, 4), nullable=True)
    risk_level: Mapped[str] = mapped_column(String(16), nullable=False)
    data_quality_score: Mapped[float] = mapped_column(Numeric(5, 4), nullable=False, default=1.0)
    has_degraded_dimensions: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    missing_dimensions: Mapped[list[str]] = mapped_column(
        StringArrayType, nullable=False, default=list
    )
    dimension_weights: Mapped[dict[str, float]] = mapped_column(
        JSONType, nullable=False, default=dict
    )
    dimension_scores: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    dimension_details: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    measurement_availability: Mapped[dict[str, Any]] = mapped_column(
        JSONType, nullable=False, default=dict
    )
    normalization_metadata: Mapped[dict[str, Any]] = mapped_column(
        JSONType, nullable=False, default=dict
    )
    data_quality_summary: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    source_event_ids: Mapped[list[str]] = mapped_column(
        StringArrayType, nullable=False, default=list
    )
    engine_versions: Mapped[dict[str, str]] = mapped_column(JSONType, nullable=False)

    system = relationship("AISystem", back_populates="metric_snapshots")
