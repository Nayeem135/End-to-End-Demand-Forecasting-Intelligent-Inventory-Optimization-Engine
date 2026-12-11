"""add the median (P50) to stored forecasts

Nullable: runs produced before P50 existed can still be published.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-04 20:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("forecasts", sa.Column("yhat_p50", sa.Float(), nullable=True))


def downgrade() -> None:
    op.drop_column("forecasts", "yhat_p50")
