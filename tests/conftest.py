"""Shared pytest fixtures: tiny synthetic M5 data, settings pointing at tmp dirs, and a
local stand-in for Neon Auth's token signing (no network)."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import jwt
import pandas as pd
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jwt.algorithms import OKPAlgorithm

from demand_engine.config import (
    BacktestSettings,
    DataSettings,
    LightGBMSettings,
    ModelSettings,
    PathsSettings,
    Settings,
)
from demand_engine.data.synthetic import SyntheticM5, generate_synthetic_m5, write_synthetic_m5
from demand_engine.data.transform import to_long

N_ITEMS = 12
N_DAYS = 420


@pytest.fixture(scope="session")
def synthetic_raw() -> SyntheticM5:
    """Synthetic raw M5 tables for one state (4 stores)."""
    return generate_synthetic_m5(n_items=N_ITEMS, n_days=N_DAYS, states=("CA",), seed=7)


@pytest.fixture(scope="session")
def long_df(synthetic_raw: SyntheticM5) -> pd.DataFrame:
    """Long demand table derived from the synthetic raw tables."""
    return to_long(synthetic_raw.sales, synthetic_raw.calendar, synthetic_raw.prices, state="CA")


@pytest.fixture
def small_long(long_df: pd.DataFrame) -> pd.DataFrame:
    """A copy of a handful of series, cheap enough for model tests."""
    ids = sorted(long_df["unique_id"].unique())[:6]
    return long_df[long_df["unique_id"].isin(ids)].reset_index(drop=True).copy()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Settings sized for fast tests, writing into a temp directory."""
    return Settings(
        paths=PathsSettings(data_dir=tmp_path / "data", artifacts_dir=tmp_path / "artifacts"),
        data=DataSettings(state="CA", n_items=8, history_days=None),
        backtest=BacktestSettings(horizon=14, n_folds=2, n_test_windows=2, min_train_days=84),
        model=ModelSettings(
            moving_average_window=14,
            lgbm=LightGBMSettings(
                n_estimators=30, num_leaves=15, min_data_in_leaf=10, lags=[14, 21, 28]
            ),
        ),
        mlflow_tracking_uri="sqlite:///" + (tmp_path / "mlflow.db").as_posix(),
    )


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    """A raw directory filled with synthetic M5 CSV files."""
    target = tmp_path / "data" / "raw"
    write_synthetic_m5(target, n_items=N_ITEMS, n_days=N_DAYS, states=("CA",), seed=7)
    return target


NEON_AUTH_URL = "https://auth.example.test/neondb/auth"
NEON_ORIGIN = "https://auth.example.test"


class LocalJWKS(jwt.PyJWKClient):
    """A JWKS client serving fixed keys (or failing like a network outage)."""

    def __init__(self, jwks: dict[str, Any] | None) -> None:
        super().__init__(NEON_AUTH_URL + "/.well-known/jwks.json", cache_jwk_set=False)
        self._jwks = jwks

    def fetch_data(self) -> Any:
        if self._jwks is None:
            raise jwt.PyJWKClientConnectionError("Fail to fetch data from the url, err: offline")
        return self._jwks


class NeonSigner:
    """Signs tokens shaped like Neon Auth's (EdDSA, 15 minutes, issuer = audience = origin)."""

    auth_url = NEON_AUTH_URL
    origin = NEON_ORIGIN

    def __init__(self) -> None:
        self.key = Ed25519PrivateKey.generate()
        self.kid = uuid.uuid4().hex
        jwk = OKPAlgorithm.to_jwk(self.key.public_key(), as_dict=True)
        self.jwks: dict[str, Any] = {"keys": [{**jwk, "kid": self.kid, "alg": "EdDSA"}]}

    def jwks_client(self) -> LocalJWKS:
        """A JWKS client that knows this signer's public key."""
        return LocalJWKS(self.jwks)

    @staticmethod
    def offline_client() -> LocalJWKS:
        """A JWKS client whose fetch fails as if Neon Auth were unreachable."""
        return LocalJWKS(None)

    @staticmethod
    def other_key() -> Ed25519PrivateKey:
        """A key Neon never published (forged tokens)."""
        return Ed25519PrivateKey.generate()

    def token(
        self,
        user_id: str | None = None,
        email: str = "new.user@example.com",
        lifetime: int = 900,
        key: Ed25519PrivateKey | None = None,
        **claims: Any,
    ) -> str:
        """A signed token; ``claims`` override or add claims (``None`` removes one)."""
        now = int(time.time())
        payload: dict[str, Any] = {
            "sub": user_id or str(uuid.uuid4()),
            "id": user_id,
            "email": email,
            "name": "New User",
            "role": "authenticated",
            "banned": False,
            "iat": now,
            "exp": now + lifetime,
            "iss": NEON_ORIGIN,
            "aud": NEON_ORIGIN,
        }
        payload.update(claims)
        payload = {k: v for k, v in payload.items() if v is not None}
        return jwt.encode(payload, key or self.key, algorithm="EdDSA", headers={"kid": self.kid})


@pytest.fixture(scope="session")
def neon_signer() -> NeonSigner:
    """Local Neon Auth stand-in: signs tokens and serves the matching JWKS."""
    return NeonSigner()
