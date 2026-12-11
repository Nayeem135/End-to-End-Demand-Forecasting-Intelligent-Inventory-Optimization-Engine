"""Neon Auth sign-ups against the real API and database (Neon's keys replaced by local ones)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, delete, func, select, update

from demand_engine.api.db.models import User
from demand_engine.api.main import create_app
from demand_engine.api.neon_auth import NeonAuthVerifier
from demand_engine.config import Settings
from demand_engine.pipelines.artifacts import RunArtifacts

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def neon_client(
    integration_settings: Settings,
    published: RunArtifacts,
    users: dict[str, tuple[str, str]],
    neon_signer: Any,
) -> Iterator[TestClient]:
    """An API with Neon Auth sign-up enabled; no token attached."""
    auth = integration_settings.auth.model_copy(update={"neon_auth_url": neon_signer.auth_url})
    app = create_app(integration_settings.model_copy(update={"auth": auth}))
    app.state.neon_auth = NeonAuthVerifier(
        neon_signer.auth_url, jwks_client=neon_signer.jwks_client()
    )
    with TestClient(app) as client:
        yield client


@pytest.fixture(autouse=True)
def _remove_neon_accounts(engine: Engine) -> Iterator[None]:
    yield
    with engine.begin() as conn:
        conn.execute(delete(User).where(User.neon_user_id.is_not(None)))


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _admin(client: TestClient, users: dict[str, tuple[str, str]]) -> dict[str, str]:
    username, password = users["admin"]
    response = client.post("/api/auth/token", data={"username": username, "password": password})
    response.raise_for_status()
    return _bearer(response.json()["access_token"])


def test_sign_in_options_are_public(
    neon_client: TestClient, client: TestClient, neon_signer: Any
) -> None:
    assert neon_client.get("/api/auth/config").json() == {"neon_auth_url": neon_signer.auth_url}
    plain = TestClient(client.app)  # the default app: Neon Auth not configured
    assert plain.get("/api/auth/config").json() == {"neon_auth_url": None}


def test_a_neon_sign_up_becomes_an_analyst(
    neon_client: TestClient, engine: Engine, neon_signer: Any
) -> None:
    headers = _bearer(neon_signer.token(user_id="neon-1", email="ana@example.com"))
    me = neon_client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200, me.text
    body = me.json()
    assert (body["username"], body["role"], body["provider"]) == (
        "ana@example.com",
        "analyst",
        "neon",
    )
    assert neon_client.get("/api/overview", headers=headers).status_code == 200
    assert neon_client.get("/api/auth/me", headers=headers).status_code == 200
    with engine.connect() as conn:
        count = conn.execute(
            select(func.count()).select_from(User).where(User.neon_user_id == "neon-1")
        ).scalar_one()
    assert count == 1  # linked once, reused afterwards


def test_neon_users_are_not_admins(neon_client: TestClient, neon_signer: Any) -> None:
    headers = _bearer(neon_signer.token(role="admin"))  # Neon's role claim is ignored
    for method, path in (("get", "/api/auth/users"), ("post", "/api/jobs/retrain")):
        response = neon_client.request(method.upper(), path, json={}, headers=headers)
        assert response.status_code == 403, path


def test_admin_sees_neon_accounts_and_can_disable_them(
    neon_client: TestClient,
    engine: Engine,
    neon_signer: Any,
    users: dict[str, tuple[str, str]],
) -> None:
    headers = _bearer(neon_signer.token(user_id="neon-2", email="bo@example.com"))
    assert neon_client.get("/api/auth/me", headers=headers).status_code == 200
    listed = neon_client.get("/api/auth/users", headers=_admin(neon_client, users)).json()
    providers = {u["username"]: u["provider"] for u in listed}
    assert providers["bo@example.com"] == "neon"
    assert providers[users["admin"][0]] == "local"
    with engine.begin() as conn:
        conn.execute(update(User).where(User.neon_user_id == "neon-2").values(is_active=False))
    response = neon_client.get("/api/auth/me", headers=headers)
    assert response.status_code == 401
    assert response.json()["detail"] == "account not found or disabled"


def test_bad_neon_tokens_are_rejected(neon_client: TestClient, neon_signer: Any) -> None:
    for token in (
        neon_signer.token(lifetime=-60),
        neon_signer.token(key=neon_signer.other_key()),
        neon_signer.token(iss="https://evil.example"),
        neon_signer.token(email=None),
    ):
        response = neon_client.get("/api/auth/me", headers=_bearer(token))
        assert response.status_code == 401
        assert "invalid or expired token" in response.json()["detail"]


def test_neon_tokens_are_refused_when_neon_is_off(client: TestClient, neon_signer: Any) -> None:
    plain = TestClient(client.app)
    response = plain.get("/api/auth/me", headers=_bearer(neon_signer.token()))
    assert response.status_code == 401


def test_unreachable_neon_auth_is_503_not_a_logout(
    neon_client: TestClient, neon_signer: Any
) -> None:
    app: Any = neon_client.app
    working = app.state.neon_auth
    app.state.neon_auth = NeonAuthVerifier(
        neon_signer.auth_url, jwks_client=neon_signer.offline_client()
    )
    try:
        response = neon_client.get("/api/auth/me", headers=_bearer(neon_signer.token()))
        assert response.status_code == 503
        assert "cannot reach Neon Auth" in response.json()["detail"]
    finally:
        app.state.neon_auth = working


def test_an_email_linked_to_another_neon_user_is_a_conflict(
    neon_client: TestClient, neon_signer: Any
) -> None:
    first = _bearer(neon_signer.token(user_id="neon-3", email="cy@example.com"))
    assert neon_client.get("/api/auth/me", headers=first).status_code == 200
    second = _bearer(neon_signer.token(user_id="neon-4", email="cy@example.com"))
    response = neon_client.get("/api/auth/me", headers=second)
    assert response.status_code == 409
    assert "already belongs to another account" in response.json()["detail"]


def test_neon_accounts_have_no_password_here(neon_client: TestClient, neon_signer: Any) -> None:
    headers = _bearer(neon_signer.token(user_id="neon-5", email="di@example.com"))
    assert neon_client.get("/api/auth/me", headers=headers).status_code == 200
    response = neon_client.post(
        "/api/auth/token", data={"username": "di@example.com", "password": "anything-at-all"}
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "incorrect username or password"
