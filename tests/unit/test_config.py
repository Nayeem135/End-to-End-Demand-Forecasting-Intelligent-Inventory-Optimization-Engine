from pathlib import Path

import pytest
from pydantic import ValidationError

from demand_engine.config import (
    BacktestSettings,
    DatabaseSettings,
    LightGBMSettings,
    ModelSettings,
    Settings,
    get_settings,
)


def test_defaults_are_laptop_sized() -> None:
    s = Settings()
    assert s.data.state == "CA"
    assert s.data.n_items == 500
    assert s.backtest.horizon == 28
    assert s.seed == 42


def test_env_override_nested(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA__STATE", "TX")
    monkeypatch.setenv("INVENTORY__LEAD_TIME_DAYS", "3")
    s = Settings()
    assert s.data.state == "TX"
    assert s.inventory.lead_time_days == 3


def test_inventory_and_monte_carlo_defaults_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    s = Settings()
    assert (s.inventory.policy_type, s.inventory.service_level_method) == ("sQ", "target")
    assert (s.monte_carlo.replications, s.monte_carlo.lead_time_std_days) == (200, 2.0)
    monkeypatch.setenv("INVENTORY__POLICY_TYPE", "RS")
    monkeypatch.setenv("INVENTORY__SERVICE_LEVEL_METHOD", "newsvendor")
    monkeypatch.setenv("MONTE_CARLO__REPLICATIONS", "50")
    s = Settings()
    assert (s.inventory.policy_type, s.inventory.service_level_method) == ("RS", "newsvendor")
    assert s.monte_carlo.replications == 50


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("INVENTORY__POLICY_TYPE", "EOQ"),
        ("INVENTORY__SERVICE_LEVEL_METHOD", "guess"),
        ("MONTE_CARLO__REPLICATIONS", "0"),
        ("MONTE_CARLO__LEAD_TIME_STD_DAYS", "-1"),
    ],
)
def test_invalid_inventory_options_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        Settings()


def test_invalid_state_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATA__STATE", "NY")
    with pytest.raises(ValidationError):
        Settings()


def test_lags_shorter_than_horizon_rejected() -> None:
    with pytest.raises(ValidationError, match="leakage"):
        Settings(
            backtest=BacktestSettings(horizon=28),
            model=ModelSettings(lgbm=LightGBMSettings(lags=[7, 28])),
        )


def test_lags_are_sorted_and_deduplicated() -> None:
    assert LightGBMSettings(lags=[56, 28, 28]).lags == [28, 56]


def test_paths_derived() -> None:
    s = Settings()
    assert s.paths.raw_dir == Path("data") / "raw"
    assert s.paths.processed_dir == Path("data") / "processed"


def test_get_settings_cached() -> None:
    assert get_settings() is get_settings()


def test_min_train_days_must_cover_conformal_windows() -> None:
    with pytest.raises(ValidationError, match="conformal"):
        Settings(backtest=BacktestSettings(horizon=28, min_train_days=100))


def test_env_example_documents_the_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """.env.example must parse cleanly and describe exactly the built-in defaults."""
    example = Path(__file__).resolve().parents[2] / ".env.example"
    monkeypatch.chdir(tmp_path)
    assert Settings(_env_file=example) == Settings(_env_file=None)  # type: ignore[call-arg]


def test_auth_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    auth = Settings(_env_file=None).auth  # type: ignore[call-arg]
    assert auth.secret_key is None
    assert auth.admin_password is None
    assert (auth.admin_username, auth.token_minutes) == ("admin", 60)

    monkeypatch.setenv("AUTH__SECRET_KEY", "")  # e.g. an unset variable in Compose
    monkeypatch.setenv("AUTH__ADMIN_PASSWORD", "")
    auth = Settings(_env_file=None).auth  # type: ignore[call-arg]
    assert auth.secret_key is None
    assert auth.admin_password is None

    monkeypatch.setenv("AUTH__SECRET_KEY", "k" * 32)
    monkeypatch.setenv("AUTH__ADMIN_PASSWORD", "long-enough")
    auth = Settings(_env_file=None).auth  # type: ignore[call-arg]
    assert auth.secret_key is not None
    assert auth.secret_key.get_secret_value() == "k" * 32
    assert "k" * 32 not in repr(auth)  # secrets are masked in logs and reprs


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("AUTH__SECRET_KEY", "too-short", "at least 32"),
        ("AUTH__ADMIN_PASSWORD", "short", "at least 8"),
        ("AUTH__ADMIN_USERNAME", "bad name", "pattern"),
        ("AUTH__TOKEN_MINUTES", "0", "greater than or equal"),
        ("AUTH__NEON_AUTH_URL", "http://auth.example.test/neondb/auth", "https://"),
    ],
)
def test_invalid_auth_settings_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None)  # type: ignore[call-arg]


def test_neon_auth_url_is_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings(_env_file=None).auth.neon_auth_url is None  # type: ignore[call-arg]
    monkeypatch.setenv("AUTH__NEON_AUTH_URL", "")
    assert Settings(_env_file=None).auth.neon_auth_url is None  # type: ignore[call-arg]
    monkeypatch.setenv("AUTH__NEON_AUTH_URL", "https://auth.example.test/neondb/auth/")
    auth = Settings(_env_file=None).auth  # type: ignore[call-arg]
    assert auth.neon_auth_url == "https://auth.example.test/neondb/auth"


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        (
            "postgresql://u:p@ep-x-pooler.neon.tech/neondb?sslmode=require",
            "postgresql+psycopg://u:p@ep-x-pooler.neon.tech/neondb?sslmode=require",
        ),
        ("postgres://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("postgresql+psycopg://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
    ],
)
def test_plain_postgres_urls_get_the_psycopg_driver(given: str, expected: str) -> None:
    assert DatabaseSettings(url=given).url == expected
