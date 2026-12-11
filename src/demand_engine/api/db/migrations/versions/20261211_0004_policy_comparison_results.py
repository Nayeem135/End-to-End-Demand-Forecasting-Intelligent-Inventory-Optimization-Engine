"""store the replenishment-rule comparison ((s, Q), (s, S), (R, S), newsvendor)

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-11 14:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "policy_comparison_results",
        sa.Column("run_id", sa.String(length=40), nullable=False),
        sa.Column("variant", sa.String(length=64), nullable=False),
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
        sa.PrimaryKeyConstraint("run_id", "variant", "policy"),
    )


def downgrade() -> None:
    op.drop_table("policy_comparison_results")
