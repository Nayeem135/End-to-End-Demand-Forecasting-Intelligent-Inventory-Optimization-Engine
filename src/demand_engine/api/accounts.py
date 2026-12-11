"""API accounts: lookup, creation, login check and the start-up admin (all SQL for ``users``)."""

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
    if user is None:
        verify_password(password, DUMMY_HASH)
        return None
    if not verify_password(password, user.password_hash) or not user.is_active:
        return None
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
