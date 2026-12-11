import pandas as pd
import pytest

from demand_engine.config import LightGBMSettings
from demand_engine.data.splits import split_at
from demand_engine.models.lgbm import LightGBMForecaster

H = 14
SETTINGS = LightGBMSettings(
    n_estimators=20, num_leaves=7, min_data_in_leaf=5, lags=[14, 21], rolling_windows=[7]
)


@pytest.fixture
def split(small_long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = small_long["ds"].max() - pd.Timedelta(days=H)
    return split_at(small_long, cutoff, H)


def test_fit_predict_contract(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, window = split
    model = LightGBMForecaster(SETTINGS, horizon=H, seed=1).fit(train)
    out = model.predict(window)
    assert len(out) == len(window)
    assert (out["yhat_lo"] <= out["yhat"]).all()
    assert (out["yhat"] <= out["yhat_hi"]).all()
    assert out["yhat_p50"].between(out["yhat_lo"], out["yhat_hi"]).all()
    assert set(model.boosters) == {"yhat", "yhat_lo", "yhat_p50", "yhat_hi"}
    assert set(model.shifts) == {"yhat_lo", "yhat_p50", "yhat_hi"}


def test_deterministic_given_seed(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, window = split
    a = LightGBMForecaster(SETTINGS, horizon=H, seed=3).fit(train).predict(window)
    b = LightGBMForecaster(SETTINGS, horizon=H, seed=3).fit(train).predict(window)
    pd.testing.assert_frame_equal(a, b)


def test_prediction_ignores_future_actuals(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, window = split
    model = LightGBMForecaster(SETTINGS, horizon=H, seed=1).fit(train)
    a = model.predict(window)
    b = model.predict(window.assign(y=1e6))
    pd.testing.assert_frame_equal(a, b)


def test_quantiles_from_level() -> None:
    quantiles = LightGBMForecaster(SETTINGS, horizon=H, seed=1, level=80).quantiles
    assert quantiles == pytest.approx({"yhat_lo": 0.1, "yhat_p50": 0.5, "yhat_hi": 0.9})


def test_calibration_moves_intervals_but_not_the_point_forecast(
    split: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    train, window = split
    raw_settings = SETTINGS.model_copy(update={"calibrate_intervals": False})
    raw_model = LightGBMForecaster(raw_settings, horizon=H, seed=1).fit(train)
    model = LightGBMForecaster(SETTINGS, horizon=H, seed=1).fit(train)
    raw, out = raw_model.predict(window), model.predict(window)
    assert raw_model.shifts == {}
    pd.testing.assert_series_equal(out["yhat"], raw["yhat"])
    assert not out["yhat_hi"].equals(raw["yhat_hi"])


def test_calibration_needs_enough_history(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, _ = split
    short = train[train["ds"] > train["ds"].max() - pd.Timedelta(days=2 * H)]
    with pytest.raises(ValueError, match="too short to calibrate"):
        LightGBMForecaster(SETTINGS, horizon=H, seed=1).fit(short)


def test_feature_importance_normalised(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    model = LightGBMForecaster(SETTINGS, horizon=H, seed=1).fit(split[0])
    imp = model.feature_importance()
    assert imp["gain"].sum() == pytest.approx(1.0)
    assert imp["gain"].is_monotonic_decreasing


def test_rejects_short_lags() -> None:
    with pytest.raises(ValueError, match="horizon"):
        LightGBMForecaster(SETTINGS, horizon=28, seed=1)


def test_feature_matrix_requires_fit(small_long: pd.DataFrame) -> None:
    with pytest.raises(RuntimeError, match="fitted"):
        LightGBMForecaster(SETTINGS, horizon=H, seed=1).feature_matrix(small_long)


def test_params_report_all_settings(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    params = LightGBMForecaster(SETTINGS, horizon=H, seed=3).params()
    assert params["model"] == "lightgbm"
    assert params["num_leaves"] == SETTINGS.num_leaves
    assert params["horizon"] == H
    assert params["seed"] == 3


def test_point_only_mode_trains_one_booster(split: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    train, window = split
    model = LightGBMForecaster(SETTINGS, horizon=H, seed=1, quantile_models=False).fit(train)
    out = model.predict(window)
    assert set(model.boosters) == {"yhat"}
    assert (out["yhat_lo"] == out["yhat"]).all()
    assert (out["yhat_hi"] == out["yhat"]).all()
    assert (out["yhat_p50"] == out["yhat"]).all()
