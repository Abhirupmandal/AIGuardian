"""Phase 1.3 telemetry contract provenance and metric snapshot reproducibility fields.

Revision ID: 0002_phase_1_3_contracts
Revises: 0001_initial_schema
Create Date: 2026-12-06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

from app.db.base import JSONType, StringArrayType

revision: str = "0002_phase_1_3_contracts"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "telemetry_events",
        sa.Column("client_event_id", sa.Uuid(as_uuid=True), nullable=True),
    )
    op.add_column(
        "telemetry_events",
        sa.Column("model_version", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "telemetry_events",
        sa.Column("payload_hash", sa.String(length=64), nullable=False, server_default=""),
    )
    op.add_column(
        "telemetry_events",
        sa.Column("source_info", JSONType, nullable=False, server_default="{}"),
    )
    op.add_column(
        "telemetry_events",
        sa.Column("context_metadata", JSONType, nullable=False, server_default="{}"),
    )
    op.create_index(
        "idx_telemetry_payload_hash",
        "telemetry_events",
        ["system_id", "payload_hash"],
    )
    op.create_index(
        "idx_telemetry_client_event_id",
        "telemetry_events",
        ["system_id", "client_event_id"],
    )

    op.add_column(
        "metric_snapshots",
        sa.Column("schema_version", sa.String(length=16), nullable=False, server_default="1.3.0"),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column(
            "calculation_version", sa.String(length=16), nullable=False, server_default="1.3.0"
        ),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column(
            "data_quality_score",
            sa.Numeric(precision=5, scale=4),
            nullable=False,
            server_default="1.0",
        ),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column("missing_dimensions", StringArrayType, nullable=False, server_default="{}"),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column("dimension_weights", JSONType, nullable=False, server_default="{}"),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column("measurement_availability", JSONType, nullable=False, server_default="{}"),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column("normalization_metadata", JSONType, nullable=False, server_default="{}"),
    )
    op.add_column(
        "metric_snapshots",
        sa.Column("source_event_ids", StringArrayType, nullable=False, server_default="{}"),
    )


def downgrade() -> None:
    op.drop_column("metric_snapshots", "source_event_ids")
    op.drop_column("metric_snapshots", "normalization_metadata")
    op.drop_column("metric_snapshots", "measurement_availability")
    op.drop_column("metric_snapshots", "dimension_weights")
    op.drop_column("metric_snapshots", "missing_dimensions")
    op.drop_column("metric_snapshots", "data_quality_score")
    op.drop_column("metric_snapshots", "calculation_version")
    op.drop_column("metric_snapshots", "schema_version")

    op.drop_index("idx_telemetry_client_event_id", table_name="telemetry_events")
    op.drop_index("idx_telemetry_payload_hash", table_name="telemetry_events")
    op.drop_column("telemetry_events", "context_metadata")
    op.drop_column("telemetry_events", "source_info")
    op.drop_column("telemetry_events", "payload_hash")
    op.drop_column("telemetry_events", "model_version")
    op.drop_column("telemetry_events", "client_event_id")
