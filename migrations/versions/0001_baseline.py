"""baseline empty schema for M1 foundation

Revision ID: 0001_baseline
Revises:
Create Date: 2026-12-07 00:00:00+00:00
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

revision: str = "0001_baseline"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Apply baseline migration (no domain tables in M1)."""


def downgrade() -> None:
    """Revert baseline migration."""
