"""Password hashing and JWT access tokens (pure functions, no I/O).

Passwords are hashed with scrypt (standard library) and a random 16-byte salt per
password; the stored form records its parameters, so they can be raised later without
invalidating existing hashes. Access tokens are HS256 JWTs carrying the username
(``sub``), the role at issue time, ``iat`` and ``exp``. The API reloads the user on every
request, so a role change or deactivation takes effect before the token expires.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal, cast

import jwt

Role = Literal["admin", "analyst"]
ALGORITHM = "HS256"
SCRYPT_N = 2**14  # CPU/memory cost: ~16 MiB and a few tens of ms per hash
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
KEY_BYTES = 32


class InvalidTokenError(Exception):
    """The token is malformed, expired or signed with another key."""


@dataclass(frozen=True)
class TokenClaims:
    """Verified contents of an access token."""

    username: str
    role: Role
    expires_at: datetime


def _b64(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, maxmem=256 * n * r, dklen=KEY_BYTES
    )


def hash_password(password: str, salt: bytes | None = None) -> str:
    """Hash ``password`` as ``scrypt$n$r$p$<salt>$<key>`` (base64 salt and key).

    Args:
        password: The plain-text password.
        salt: Fixed salt for tests; a fresh random salt by default.
    """
    salt = salt if salt is not None else secrets.token_bytes(SALT_BYTES)
    key = _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P)
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(key)}"


def verify_password(password: str, encoded: str) -> bool:
    """True if ``password`` matches the stored hash (constant-time comparison).

    Raises:
        ValueError: If ``encoded`` is not a hash produced by :func:`hash_password`.
    """
    parts = encoded.split("$")
    if len(parts) != 6 or parts[0] != "scrypt":
        raise ValueError("unsupported password hash format")
    n, r, p = (int(v) for v in parts[1:4])
    salt, expected = base64.b64decode(parts[4]), base64.b64decode(parts[5])
    return hmac.compare_digest(_scrypt(password, salt, n, r, p), expected)


# Verified against when the username does not exist, so a failed login takes as long for an
# unknown user as for a wrong password (no username enumeration by timing).
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def create_access_token(
    username: str, role: Role, secret: str, minutes: int, now: datetime | None = None
) -> str:
    """Signed HS256 access token valid for ``minutes`` from ``now`` (default: current UTC time)."""
    issued = now or datetime.now(UTC)
    payload = {
        "sub": username,
        "role": role,
        "iat": issued,
        "exp": issued + timedelta(minutes=minutes),
    }
    return jwt.encode(payload, secret, algorithm=ALGORITHM)


def decode_access_token(token: str, secret: str) -> TokenClaims:
    """Verify the signature and expiry of ``token`` and return its claims.

    Raises:
        InvalidTokenError: If the token is malformed, expired, signed with another key or
            lacks the required claims.
    """
    try:
        payload = jwt.decode(
            token, secret, algorithms=[ALGORITHM], options={"require": ["sub", "role", "exp"]}
        )
    except jwt.PyJWTError as exc:
        raise InvalidTokenError(str(exc)) from exc
    role = payload["role"]
    if role not in ("admin", "analyst"):
        raise InvalidTokenError(f"unknown role {role!r}")
    return TokenClaims(
        username=str(payload["sub"]),
        role=cast(Role, role),
        expires_at=datetime.fromtimestamp(int(payload["exp"]), UTC),
    )
