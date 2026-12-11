"""Neon Auth token verification (local keys; no network)."""

from __future__ import annotations

from typing import Any

import pytest

from demand_engine.api.neon_auth import (
    NeonAuthUnavailableError,
    NeonAuthVerifier,
    is_neon_token,
    jwks_url,
    origin_of,
)
from demand_engine.api.security import InvalidTokenError, create_access_token


@pytest.fixture
def verifier(neon_signer: Any) -> NeonAuthVerifier:
    return NeonAuthVerifier(neon_signer.auth_url, jwks_client=neon_signer.jwks_client())


def test_urls_derive_from_the_auth_url() -> None:
    url = "https://ep-x.neonauth.us-east-2.aws.neon.tech/neondb/auth"
    assert origin_of(url) == "https://ep-x.neonauth.us-east-2.aws.neon.tech"
    assert jwks_url(url + "/") == url + "/.well-known/jwks.json"
    with pytest.raises(ValueError, match="absolute"):
        origin_of("/neondb/auth")


def test_a_valid_token_names_the_neon_user(verifier: NeonAuthVerifier, neon_signer: Any) -> None:
    token = neon_signer.token(user_id="u-123", email="ana@example.com")
    identity = verifier.verify(token)
    assert (identity.user_id, identity.email) == ("u-123", "ana@example.com")
    assert verifier.issuer == neon_signer.origin


def test_tells_neon_tokens_from_the_apis_own(neon_signer: Any) -> None:
    assert is_neon_token(neon_signer.token())
    assert not is_neon_token(create_access_token("ana", "analyst", "k" * 32, 5))
    assert not is_neon_token("not-a-jwt")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"lifetime": -60}, "expired"),
        ({"iss": "https://evil.example"}, "issuer"),
        ({"aud": "https://other-app.example"}, "audience"),
        ({"email": None}, "no email"),
        ({"email": "not-an-email"}, "no email"),
        ({"banned": True}, "banned"),
        ({"exp": None}, "exp"),
    ],
)
def test_rejects_bad_tokens(
    verifier: NeonAuthVerifier, neon_signer: Any, overrides: dict[str, Any], message: str
) -> None:
    with pytest.raises(InvalidTokenError, match=f"(?i){message}"):
        verifier.verify(neon_signer.token(**overrides))


def test_rejects_a_token_signed_with_another_key(
    verifier: NeonAuthVerifier, neon_signer: Any
) -> None:
    with pytest.raises(InvalidTokenError, match="Signature"):
        verifier.verify(neon_signer.token(key=neon_signer.other_key()))


def test_rejects_garbage(verifier: NeonAuthVerifier) -> None:
    with pytest.raises(InvalidTokenError):
        verifier.verify("not-a-jwt")


def test_unreachable_keys_are_not_a_bad_token(neon_signer: Any) -> None:
    offline = NeonAuthVerifier(neon_signer.auth_url, jwks_client=neon_signer.offline_client())
    with pytest.raises(NeonAuthUnavailableError):
        offline.verify(neon_signer.token())


def test_default_client_fetches_the_branch_jwks() -> None:
    verifier = NeonAuthVerifier("https://auth.example.test/neondb/auth/")
    assert verifier.auth_url == "https://auth.example.test/neondb/auth"
    assert verifier._keys.uri == "https://auth.example.test/neondb/auth/.well-known/jwks.json"
