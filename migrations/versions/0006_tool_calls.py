"""create tool_calls table and support tool_call_id on citations

Revision ID: 0006_tool_calls
Revises: 0005_agent_tables
Create Date: 2026-12-09 00:00:00+00:00
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0006_tool_calls"
down_revision: str | None = "0005_agent_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create `tool_calls` table and allow `citations.tool_call_id`."""
    bind = op.get_bind()
    approval_status_enum = postgresql.ENUM(
        "not_required",
        "pending",
        "approved",
        "rejected",
        name="approval_status",
        create_type=False,
    )
    approval_status_enum.create(bind, checkfirst=True)

    op.create_table(
        "tool_calls",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("agent_run_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("tool_name", sa.Text(), nullable=False),
        sa.Column("args", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("result", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("consequential", sa.Boolean(), nullable=False),
        sa.Column("approval_status", approval_status_enum, nullable=False),
        sa.Column("decided_by", sa.Text(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["agent_run_id"],
            ["agent_runs.id"],
            name=op.f("fk_tool_calls_agent_run_id_agent_runs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_tool_calls")),
    )
    op.create_index("ix_tool_calls_run_id", "tool_calls", ["agent_run_id"])

    op.alter_column("citations", "chunk_id", existing_type=postgresql.UUID(as_uuid=True), nullable=True)
    op.add_column(
        "citations",
        sa.Column("tool_call_id", postgresql.UUID(as_uuid=True), nullable=True),
    )
    op.create_foreign_key(
        op.f("fk_citations_tool_call_id_tool_calls"),
        "citations",
        "tool_calls",
        ["tool_call_id"],
        ["id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    """Drop `citations.tool_call_id`, `tool_calls` table, and `approval_status` enum."""
    op.drop_constraint(
        op.f("fk_citations_tool_call_id_tool_calls"),
        "citations",
        type_="foreignkey",
    )
    op.drop_column("citations", "tool_call_id")
    op.alter_column(
        "citations",
        "chunk_id",
        existing_type=postgresql.UUID(as_uuid=True),
        nullable=False,
    )
    op.drop_index("ix_tool_calls_run_id", table_name="tool_calls")
    op.drop_table("tool_calls")
    postgresql.ENUM(name="approval_status").drop(op.get_bind(), checkfirst=True)
