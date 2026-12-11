"""API accounts: lookup, creation, login check, Neon sign-ups and the start-up admin.

All SQL for the ``users`` table lives here.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from demand_engine.api.db import models as m
from demand_engine.api.repository import ConflictError
from demand_engine.api.security import DUMMY_HASH, Role, hash_password, verify_password

logger = logging.getLogger(__name__)

NEON_ROLE: Role = "analyst"  # people who sign up themselves never get admin rights


def get_user(session: Session, username: str) -> m.User | None:
    """The user called ``username``, or ``None``."""
    return session.execute(select(m.User).where(m.User.username == username)).scalar_one_or_none()


def list_users(session: Session) -> Sequence[m.User]:
    """All users, oldest first."""
    return session.execute(select(m.User).order_by(m.User.id)).scalars().all()


def create_user(session: Session, username: str, password: str, role: Role) -> m.User:
    """Create and commit an active user.

    Raises:
        ConflictError: If the username is taken.
    """
    user = m.User(username=username, password_hash=hash_password(password), role=role)
    session.add(user)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        raise ConflictError(f"user '{username}' already exists") from exc
    logger.info("Created %s user '%s'", role, username)
    return user


def authenticate(session: Session, username: str, password: str) -> m.User | None:
    """The active user with these credentials, or ``None``.

    An unknown username still costs one hash verification, so response times do not reveal
    which usernames exist.
    """
    user = get_user(session, username)
    if user is None or user.password_hash is None:
        # Unknown user, or a Neon account (it signs in with Neon Auth, not here).
        verify_password(password, DUMMY_HASH)
        return None
    if not verify_password(password, user.password_hash) or not user.is_active:
        return None
    return user


def _by_neon_id(session: Session, neon_user_id: str) -> m.User | None:
    return session.execute(
        select(m.User).where(m.User.neon_user_id == neon_user_id)
    ).scalar_one_or_none()


def neon_user(session: Session, neon_user_id: str, email: str) -> m.User:
    """The account linked to Neon Auth user ``neon_user_id``; created as an analyst on first use.

    The account's username is the email; it has no local password. Admins see it in the
    user list and can disable it like any other account.

    Raises:
        ConflictError: If ``email`` already names an account linked to another Neon user
            (e.g. a deleted and re-created Neon account): an admin has to resolve it.
    """
    user = _by_neon_id(session, neon_user_id)
    if user is not None:
        return user
    if get_user(session, email) is not None:
        raise ConflictError(f"'{email}' already belongs to another account; ask an admin")
    user = m.User(username=email, password_hash=None, role=NEON_ROLE, neon_user_id=neon_user_id)
    session.add(user)
    try:
        session.commit()
    except IntegrityError as exc:
        session.rollback()
        # Two first requests of the same new user can race; the winner's row is the account.
        winner = _by_neon_id(session, neon_user_id)
        if winner is not None:
            return winner
        raise ConflictError(f"'{email}' already belongs to another account; ask an admin") from exc
    logger.info("Created %s account '%s' for a Neon Auth sign-up", NEON_ROLE, email)
    return user


def ensure_admin(session: Session, username: str, password: str) -> bool:
    """Create the admin ``username`` unless a user of that name exists.

    Returns:
        ``True`` if the user was created. An existing user is left unchanged (its password
        and role are never overwritten from configuration).
    """
    if get_user(session, username) is not None:
        return False
    create_user(session, username, password, "admin")
    return True
