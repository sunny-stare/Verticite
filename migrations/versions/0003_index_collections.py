"""create index_collections table for M3 dense retrieval

Revision ID: 0003_index_collections
Revises: 0002_ingestion_tables
Create Date: 2026-12-07 00:00:00+00:00
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0003_index_collections"
down_revision: str | None = "0002_ingestion_tables"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create index_collections table and collection_status enum."""
    collection_status_enum = postgresql.ENUM(
        "building",
        "ready",
        "stale",
        name="collection_status",
        create_type=False,
    )
    collection_status_enum.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "index_collections",
        sa.Column("id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("chunking_config_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("dense_model", sa.Text(), nullable=False),
        sa.Column("dense_dim", sa.Integer(), nullable=False),
        sa.Column("sparse_model", sa.Text(), nullable=True),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column(
            "built_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("status", collection_status_enum, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["chunking_config_id"],
            ["chunking_configs.id"],
            name=op.f("fk_index_collections_chunking_config_id_chunking_configs"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_index_collections")),
        sa.UniqueConstraint("name", name=op.f("uq_index_collections_name")),
    )


def downgrade() -> None:
    """Drop index_collections table and collection_status enum."""
    op.drop_table("index_collections")
    postgresql.ENUM(name="collection_status").drop(op.get_bind(), checkfirst=True)
