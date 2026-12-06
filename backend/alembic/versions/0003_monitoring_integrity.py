"""Enforce partial unique index on (system_id, client_event_id) for atomic idempotency.

Revision ID: 0003_monitoring_integrity
Revises: 0002_phase_1_3_contracts
Create Date: 2026-12-06
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003_monitoring_integrity"
down_revision: str | Sequence[str] | None = "0002_phase_1_3_contracts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_index("idx_telemetry_client_event_id", table_name="telemetry_events")
    op.create_index(
        "uq_telemetry_system_client_event_id",
        "telemetry_events",
        ["system_id", "client_event_id"],
        unique=True,
        postgresql_where=sa.text("client_event_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_telemetry_system_client_event_id", table_name="telemetry_events")
    op.create_index(
        "idx_telemetry_client_event_id",
        "telemetry_events",
        ["system_id", "client_event_id"],
    )
