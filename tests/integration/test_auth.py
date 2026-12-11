"""JWT authentication and roles against the real API and database."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import Engine, delete, update

from demand_engine.api.db.models import User
from demand_engine.api.main import create_app
from demand_engine.api.security import create_access_token
from demand_engine.config import AuthSettings, Settings, get_settings
from demand_engine.pipelines.cli import main

pytestmark = pytest.mark.integration


@pytest.fixture
def anonymous(client: TestClient) -> TestClient:
    """A client on the same app without any token."""
    return TestClient(client.app)


def _login(client: TestClient, username: str, password: str) -> dict[str, object]:
    response = client.post("/api/auth/token", data={"username": username, "password": password})
    assert response.status_code == 200, response.text
    body: dict[str, object] = response.json()
    return body


@pytest.mark.parametrize(
    "path", ["/api/overview", "/api/series", "/api/inventory/policies", "/api/auth/me"]
)
def test_endpoints_need_a_token(anonymous: TestClient, path: str) -> None:
    response = anonymous.get(path)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "not authenticated" in response.json()["detail"]


def test_what_if_needs_a_token(anonymous: TestClient) -> None:
    assert anonymous.post("/api/simulation/what-if", json={}).status_code == 401


def test_health_and_docs_stay_public(anonymous: TestClient) -> None:
    assert anonymous.get("/api/health").status_code == 200
    assert anonymous.get("/openapi.json").status_code == 200


def test_login_returns_a_working_token(
    anonymous: TestClient, users: dict[str, tuple[str, str]], integration_settings: Settings
) -> None:
    username, password = users["analyst"]
    body = _login(anonymous, username, password)
    assert body["token_type"] == "bearer"
    assert body["role"] == "analyst"
    assert body["expires_in"] == integration_settings.auth.token_minutes * 60
    headers = {"Authorization": f"Bearer {body['access_token']}"}
    me = anonymous.get("/api/auth/me", headers=headers).json()
    assert me["username"] == username
    assert me["role"] == "analyst"
    assert "password_hash" not in me
    assert anonymous.get("/api/overview", headers=headers).status_code == 200


@pytest.mark.parametrize(
    ("username", "password"), [("analyst1", "wrong-password"), ("nobody", "analyst-password")]
)
def test_bad_credentials_are_401_without_saying_which(
    anonymous: TestClient, username: str, password: str
) -> None:
    response = anonymous.post("/api/auth/token", data={"username": username, "password": password})
    assert response.status_code == 401
    assert response.json()["detail"] == "incorrect username or password"


def test_rejects_forged_expired_and_garbage_tokens(
    anonymous: TestClient, client: TestClient
) -> None:
    secret = client.app.state.jwt_secret
    expired = create_access_token(
        "analyst1", "analyst", secret, 5, now=datetime.now(UTC) - timedelta(hours=1)
    )
    forged = create_access_token("analyst1", "admin", "x" * 32 + "another-key", 5)
    for token in (expired, forged, "not-a-jwt"):
        response = anonymous.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 401
        assert "invalid or expired token" in response.json()["detail"]


def test_token_of_a_deleted_or_disabled_user_stops_working(
    anonymous: TestClient, engine: Engine, admin_headers: dict[str, str]
) -> None:
    created = anonymous.post(
        "/api/auth/users",
        json={"username": "temp.user", "password": "temporary-pw", "role": "analyst"},
        headers=admin_headers,
    )
    assert created.status_code == 201
    token = _login(anonymous, "temp.user", "temporary-pw")["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    try:
        assert anonymous.get("/api/auth/me", headers=headers).status_code == 200
        with engine.begin() as conn:
            conn.execute(update(User).where(User.username == "temp.user").values(is_active=False))
        response = anonymous.get("/api/auth/me", headers=headers)
        assert response.status_code == 401
        assert response.json()["detail"] == "account not found or disabled"
        login = anonymous.post(
            "/api/auth/token", data={"username": "temp.user", "password": "temporary-pw"}
        )
        assert login.status_code == 401
    finally:
        with engine.begin() as conn:
            conn.execute(delete(User).where(User.username == "temp.user"))
    assert anonymous.get("/api/auth/me", headers=headers).status_code == 401


def test_analysts_cannot_use_admin_endpoints(client: TestClient) -> None:
    for method, path in (
        ("get", "/api/auth/users"),
        ("post", "/api/auth/users"),
        ("get", "/api/jobs"),
        ("post", "/api/jobs/retrain"),
    ):
        response = client.request(method.upper(), path, json={})
        assert response.status_code == 403, path
        assert response.json()["detail"] == "this action needs the admin role"


def test_admin_manages_users(
    anonymous: TestClient, engine: Engine, admin_headers: dict[str, str]
) -> None:
    new = {"username": "analyst.two", "password": "second-password", "role": "analyst"}
    try:
        created = anonymous.post("/api/auth/users", json=new, headers=admin_headers)
        assert created.status_code == 201
        assert created.json()["role"] == "analyst"
        assert created.json()["is_active"] is True
        duplicate = anonymous.post("/api/auth/users", json=new, headers=admin_headers)
        assert duplicate.status_code == 409
        assert "already exists" in duplicate.json()["detail"]
        listed = anonymous.get("/api/auth/users", headers=admin_headers).json()
        assert "analyst.two" in [u["username"] for u in listed]
        assert _login(anonymous, "analyst.two", "second-password")["role"] == "analyst"
    finally:
        with engine.begin() as conn:
            conn.execute(delete(User).where(User.username == "analyst.two"))


@pytest.mark.parametrize(
    "body",
    [
        {"username": "ab", "password": "long-enough-pw"},
        {"username": "has space", "password": "long-enough-pw"},
        {"username": "valid.name", "password": "short"},
        {"username": "valid.name", "password": "long-enough-pw", "role": "root"},
    ],
)
def test_user_creation_is_validated(
    anonymous: TestClient, admin_headers: dict[str, str], body: dict[str, str]
) -> None:
    response = anonymous.post("/api/auth/users", json=body, headers=admin_headers)
    assert response.status_code == 422


def test_admin_is_created_from_settings_once(
    integration_settings: Settings, engine: Engine
) -> None:
    def start(password: str) -> TestClient:
        auth = AuthSettings(admin_username="boot.admin", admin_password=SecretStr(password))
        return TestClient(create_app(integration_settings.model_copy(update={"auth": auth})))

    try:
        with start("first-password") as c:
            assert _login(c, "boot.admin", "first-password")["role"] == "admin"
        with start("changed-password") as c:  # an existing account is never overwritten
            assert _login(c, "boot.admin", "first-password")["role"] == "admin"
            rejected = c.post(
                "/api/auth/token", data={"username": "boot.admin", "password": "changed-password"}
            )
            assert rejected.status_code == 401
    finally:
        with engine.begin() as conn:
            conn.execute(delete(User).where(User.username == "boot.admin"))


def test_openapi_documents_bearer_auth(anonymous: TestClient) -> None:
    spec = anonymous.get("/openapi.json").json()
    schemes = spec["components"]["securitySchemes"]
    assert schemes["OAuth2PasswordBearer"]["flows"]["password"]["tokenUrl"] == "/api/auth/token"
    assert spec["paths"]["/api/overview"]["get"]["security"] == [{"OAuth2PasswordBearer": []}]
    assert "security" not in spec["paths"]["/api/health"]["get"]
    for path in ("/api/auth/users", "/api/jobs/retrain", "/api/jobs/{job_id}"):
        assert path in spec["paths"]


def test_cli_creates_users(
    pg_url: str, engine: Engine, monkeypatch: pytest.MonkeyPatch, anonymous: TestClient
) -> None:
    monkeypatch.setenv("DATABASE__URL", pg_url)
    monkeypatch.setattr("demand_engine.pipelines.cli.getpass.getpass", lambda _: "cli-password")
    get_settings.cache_clear()
    try:
        main(["create-user", "cli.admin", "--role", "admin"])
        assert _login(anonymous, "cli.admin", "cli-password")["role"] == "admin"
        with pytest.raises(SystemExit, match="already exists"):
            main(["create-user", "cli.admin"])
    finally:
        get_settings.cache_clear()
        with engine.begin() as conn:
            conn.execute(delete(User).where(User.username == "cli.admin"))
