"""store the Monte Carlo replications (random supplier lead times)

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-11 10:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "monte_carlo_results",
        sa.Column("run_id", sa.String(length=40), nullable=False),
        sa.Column("replication", sa.Integer(), nullable=False),
        sa.Column("policy", sa.String(length=40), nullable=False),
        sa.Column("total_cost", sa.Float(), nullable=False),
        sa.Column("holding_cost", sa.Float(), nullable=False),
        sa.Column("ordering_cost", sa.Float(), nullable=False),
        sa.Column("stockout_cost", sa.Float(), nullable=False),
        sa.Column("fill_rate", sa.Float(), nullable=False),
        sa.Column("avg_stockout_days", sa.Float(), nullable=False),
        sa.Column("avg_inventory_value", sa.Float(), nullable=False),
        sa.Column("n_orders", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["pipeline_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("run_id", "replication", "policy"),
    )


def downgrade() -> None:
    op.drop_table("monte_carlo_results")
