"""Small aligned simulator inputs shared by the scenario and Monte Carlo tests."""

from collections.abc import Callable

import pandas as pd
import pytest

from demand_engine.optimization.scenario import SimulationInputs, build_inputs

IDS = ["a", "b"]
DATES = pd.date_range("2020-03-01", periods=28)
InputsFactory = Callable[[float, float], SimulationInputs]


def _series(values: dict[str, float], col: str) -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"unique_id": uid, "ds": DATES, col: v, "sell_price": 2.0})
            for uid, v in values.items()
        ]
    )


def _validation(bias: float) -> pd.DataFrame:
    """Validation forecasts with a constant error: actual 3/day, forecast ``3 + bias``."""
    ds = pd.date_range("2020-02-01", periods=28)
    return pd.concat(
        [
            pd.DataFrame(
                {"unique_id": uid, "cutoff": pd.Timestamp("2020-01-31"), "ds": ds, "y": 3.0,
                 "yhat": 3.0 + bias}
            )
            for uid in IDS
        ]
    )  # fmt: skip


@pytest.fixture
def make_inputs() -> InputsFactory:
    """Two series selling 3 units/day at $2; forecasts of 3/day; validation errors by bias."""

    def build(champion_bias: float, baseline_bias: float) -> SimulationInputs:
        history = pd.concat(
            [
                pd.DataFrame(
                    {"unique_id": uid, "ds": pd.date_range("2020-01-01", periods=60), "y": 3.0}
                )
                for uid in IDS
            ]
        )
        actuals = _series({"a": 3.0, "b": 3.0}, "y")
        fc = _series({"a": 3.0, "b": 3.0}, "yhat").assign(cutoff=pd.Timestamp("2020-02-29"))
        return build_inputs(
            history, actuals, fc, fc, _validation(champion_bias), _validation(baseline_bias),
            "lightgbm",
        )  # fmt: skip

    return build


@pytest.fixture
def inputs(make_inputs: InputsFactory) -> SimulationInputs:
    """Champion over-forecasts by 0.5/day, the baseline by 1.0/day."""
    return make_inputs(0.5, 1.0)
