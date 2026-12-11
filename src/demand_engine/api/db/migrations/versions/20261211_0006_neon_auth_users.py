"""Neon Auth sign-up: accounts linked to a Neon Auth user

Neon accounts have no local password (``password_hash`` becomes nullable), use their email
as username (``username`` widens to 255 characters) and record the Neon user id.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-11 21:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "users",
        "username",
        existing_type=sa.String(length=64),
        type_=sa.String(length=255),
        existing_nullable=False,
    )
    op.alter_column("users", "password_hash", existing_type=sa.String(length=255), nullable=True)
    op.add_column("users", sa.Column("neon_user_id", sa.String(length=64), nullable=True))
    op.create_unique_constraint("users_neon_user_id_key", "users", ["neon_user_id"])


def downgrade() -> None:
    # Neon accounts cannot exist without a password hash or a short username in 0005.
    op.execute("DELETE FROM users WHERE neon_user_id IS NOT NULL")
    op.drop_constraint("users_neon_user_id_key", "users", type_="unique")
    op.drop_column("users", "neon_user_id")
    op.alter_column("users", "password_hash", existing_type=sa.String(length=255), nullable=False)
    op.alter_column(
        "users",
        "username",
        existing_type=sa.String(length=255),
        type_=sa.String(length=64),
        existing_nullable=False,
    )
