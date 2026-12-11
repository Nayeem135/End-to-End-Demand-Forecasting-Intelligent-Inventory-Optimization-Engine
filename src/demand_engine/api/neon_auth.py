"""Neon Auth (managed Better Auth) tokens: verify them so Neon sign-ups can use the API.

People who create an account with Neon Auth sign in there, and the dashboard sends Neon's
short-lived JWT (EdDSA / Ed25519, 15 minutes) to this API as a bearer token. A token is
accepted when

* its signature verifies against the branch's public keys (the JWKS at
  ``<auth url>/.well-known/jwks.json``, fetched over HTTPS and cached for 5 minutes),
* it has not expired, and its issuer and audience are the Auth URL's origin,
* it carries an email and the account is not banned in Neon Auth.

Roles never come from the token: the API links each Neon user to a local ``analyst``
account (see :func:`demand_engine.api.accounts.neon_user`).
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

import jwt

from demand_engine import __version__
from demand_engine.api.security import InvalidTokenError

ALGORITHM = "EdDSA"
JWKS_PATH = "/.well-known/jwks.json"
JWKS_CACHE_SECONDS = 300
JWKS_TIMEOUT_SECONDS = 5.0
REQUIRED_CLAIMS = ["sub", "exp", "iat", "iss", "aud"]


class NeonAuthUnavailableError(Exception):
    """Neon Auth's public keys could not be fetched (network or service problem)."""


@dataclass(frozen=True)
class NeonIdentity:
    """A verified Neon Auth user: its Neon user id and email."""

    user_id: str
    email: str


def origin_of(url: str) -> str:
    """``scheme://host[:port]`` of an absolute URL (Neon's issuer and audience).

    Raises:
        ValueError: If ``url`` is not absolute.
    """
    parts = urlsplit(url)
    if not parts.scheme or not parts.netloc:
        raise ValueError(f"not an absolute URL: {url!r}")
    return f"{parts.scheme}://{parts.netloc}"


def jwks_url(auth_url: str) -> str:
    """Where the branch publishes the keys that sign its tokens."""
    return auth_url.rstrip("/") + JWKS_PATH


def is_neon_token(token: str) -> bool:
    """True if ``token`` is a JWT signed with Neon's algorithm (EdDSA); nothing is verified."""
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError:
        return False
    return header.get("alg") == ALGORITHM


class NeonAuthVerifier:
    """Verifies Neon Auth JWTs of one branch."""

    def __init__(self, auth_url: str, jwks_client: jwt.PyJWKClient | None = None) -> None:
        """Prepare verification; no network call happens until the first token.

        Args:
            auth_url: The branch's Neon Auth URL (``NEON_AUTH_BASE_URL``).
            jwks_client: Source of signing keys; by default a cached client for
                :func:`jwks_url` (tests pass one with local keys).
        """
        self.auth_url = auth_url.rstrip("/")
        self.issuer = origin_of(self.auth_url)
        self._keys = jwks_client or jwt.PyJWKClient(
            jwks_url(self.auth_url),
            cache_keys=True,
            lifespan=JWKS_CACHE_SECONDS,
            timeout=JWKS_TIMEOUT_SECONDS,
            headers={"User-Agent": f"demand-engine/{__version__}"},
        )

    def verify(self, token: str) -> NeonIdentity:
        """Check ``token`` and return who it belongs to.

        Raises:
            InvalidTokenError: If the token is malformed, expired, signed by another key,
                issued for another branch, has no email, or the user is banned.
            NeonAuthUnavailableError: If the signing keys cannot be fetched.
        """
        try:
            signing_key = self._keys.get_signing_key_from_jwt(token)
        except jwt.PyJWKClientConnectionError as exc:
            raise NeonAuthUnavailableError(str(exc)) from exc
        except jwt.PyJWTError as exc:
            raise InvalidTokenError(str(exc)) from exc
        try:
            claims = jwt.decode(
                token,
                signing_key.key,
                algorithms=[ALGORITHM],
                audience=self.issuer,
                issuer=self.issuer,
                options={"require": REQUIRED_CLAIMS},
            )
        except jwt.PyJWTError as exc:
            raise InvalidTokenError(str(exc)) from exc
        email = claims.get("email")
        if not isinstance(email, str) or "@" not in email:
            raise InvalidTokenError("the token has no email")
        if claims.get("banned") is True:
            raise InvalidTokenError("the account is banned in Neon Auth")
        return NeonIdentity(user_id=str(claims["sub"]), email=email)
