from datetime import UTC, datetime, timedelta

import jwt
import pytest

from demand_engine.api.security import (
    ALGORITHM,
    InvalidTokenError,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

SECRET = "s" * 32


def test_hash_round_trip_and_salting() -> None:
    first, second = hash_password("correct horse"), hash_password("correct horse")
    assert first != second  # random salt per hash
    assert first.startswith("scrypt$16384$8$1$")
    assert verify_password("correct horse", first)
    assert verify_password("correct horse", second)
    assert not verify_password("correct horsE", first)
    assert not verify_password("", first)


def test_hash_is_deterministic_for_a_fixed_salt() -> None:
    assert hash_password("pw-12345", salt=b"0" * 16) == hash_password("pw-12345", salt=b"0" * 16)


@pytest.mark.parametrize("encoded", ["", "plain-text", "bcrypt$1$2$3$4$5", "scrypt$1$2$3"])
def test_unknown_hash_formats_are_an_error_not_a_mismatch(encoded: str) -> None:
    with pytest.raises(ValueError, match="unsupported password hash"):
        verify_password("anything", encoded)


def test_token_round_trip() -> None:
    now = datetime(2025, 1, 1, 12, 0, tzinfo=UTC)
    token = create_access_token("alice", "admin", SECRET, minutes=30, now=now)
    payload = jwt.decode(token, SECRET, algorithms=[ALGORITHM], options={"verify_exp": False})
    assert payload["sub"] == "alice"
    assert payload["role"] == "admin"
    assert payload["exp"] - payload["iat"] == 30 * 60

    fresh = create_access_token("bob", "analyst", SECRET, minutes=5)
    claims = decode_access_token(fresh, SECRET)
    assert (claims.username, claims.role) == ("bob", "analyst")
    assert claims.expires_at > datetime.now(UTC)


def test_expired_and_foreign_tokens_are_rejected() -> None:
    expired = create_access_token(
        "bob", "analyst", SECRET, minutes=1, now=datetime.now(UTC) - timedelta(minutes=5)
    )
    with pytest.raises(InvalidTokenError, match="expired"):
        decode_access_token(expired, SECRET)
    with pytest.raises(InvalidTokenError):
        decode_access_token(create_access_token("bob", "analyst", "t" * 32, 5), SECRET)
    with pytest.raises(InvalidTokenError):
        decode_access_token("not.a.jwt", SECRET)


def test_tokens_need_sub_role_and_a_known_role() -> None:
    exp = datetime.now(UTC) + timedelta(minutes=5)
    no_role = jwt.encode({"sub": "bob", "exp": exp}, SECRET, algorithm=ALGORITHM)
    with pytest.raises(InvalidTokenError, match="role"):
        decode_access_token(no_role, SECRET)
    root = jwt.encode({"sub": "bob", "role": "root", "exp": exp}, SECRET, algorithm=ALGORITHM)
    with pytest.raises(InvalidTokenError, match="unknown role"):
        decode_access_token(root, SECRET)


def test_unsigned_tokens_are_rejected() -> None:
    exp = datetime.now(UTC) + timedelta(minutes=5)
    unsigned = jwt.encode({"sub": "bob", "role": "admin", "exp": exp}, None, algorithm="none")
    with pytest.raises(InvalidTokenError):
        decode_access_token(unsigned, SECRET)
