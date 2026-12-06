"""Initial schema for ai_systems, telemetry_events, and metric_snapshots.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from app.db.base import JSONType, StringArrayType

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "ai_systems",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("slug", sa.String(length=64), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=64), nullable=False),
        sa.Column("environment", sa.String(length=32), nullable=False),
        sa.Column("risk_tier", sa.String(length=32), nullable=False, server_default="high"),
        sa.Column("baseline_config", JSONType, nullable=False),
        sa.Column("thresholds_config", JSONType, nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("slug", name="uq_ai_systems_slug"),
    )
    op.create_index("ix_ai_systems_slug", "ai_systems", ["slug"], unique=True)

    op.create_table(
        "telemetry_events",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "system_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("ai_systems.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("event_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ingested_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("batch_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("source", sa.String(length=16), nullable=False),
        sa.Column("schema_version", sa.String(length=16), nullable=False),
        sa.Column("raw_metrics", JSONType, nullable=False),
        sa.Column("missing_fields", StringArrayType, nullable=False),
        sa.Column("data_quality_score", sa.Numeric(precision=5, scale=4), nullable=False),
        sa.Column("quality_flags", JSONType, nullable=False),
    )
    op.create_index(
        "idx_telemetry_system_time",
        "telemetry_events",
        ["system_id", "event_timestamp"],
    )

    op.create_table(
        "metric_snapshots",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "system_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("ai_systems.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("snapshot_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sample_count", sa.Integer(), nullable=False),
        sa.Column("overall_risk_score", sa.Numeric(precision=5, scale=4), nullable=True),
        sa.Column("risk_level", sa.String(length=16), nullable=False),
        sa.Column(
            "has_degraded_dimensions",
            sa.Boolean(),
            nullable=False,
            server_default=sa.false(),
        ),
        sa.Column("dimension_scores", JSONType, nullable=False),
        sa.Column("dimension_details", JSONType, nullable=False),
        sa.Column("data_quality_summary", JSONType, nullable=False),
        sa.Column("engine_versions", JSONType, nullable=False),
    )
    op.create_index(
        "idx_snapshots_system_time",
        "metric_snapshots",
        ["system_id", "snapshot_timestamp"],
    )


def downgrade() -> None:
    op.drop_index("idx_snapshots_system_time", table_name="metric_snapshots")
    op.drop_table("metric_snapshots")
    op.drop_index("idx_telemetry_system_time", table_name="telemetry_events")
    op.drop_table("telemetry_events")
    op.drop_index("ix_ai_systems_slug", table_name="ai_systems")
    op.drop_table("ai_systems")
