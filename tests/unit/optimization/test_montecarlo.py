import dataclasses
from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from demand_engine.config import InventorySettings
from demand_engine.optimization.montecarlo import (
    KPI_COLUMNS,
    paired_saving,
    replication_savings,
    run_monte_carlo,
    sample_lead_times,
    summarize_replications,
)
from demand_engine.optimization.scenario import SimulationInputs, replace_params, run_scenario

InputsFactory = Callable[[float, float], SimulationInputs]  # the conftest fixture


def _volatile(inputs: SimulationInputs) -> SimulationInputs:
    """Same inputs with lumpy demand, so lead-time noise actually changes the outcome."""
    rng = np.random.default_rng(0)
    demand = rng.poisson(3.0, size=inputs.demand.shape).astype(float)
    return dataclasses.replace(inputs, demand=demand)


def test_zero_lead_time_spread_reproduces_the_deterministic_replay(
    inputs: SimulationInputs,
) -> None:
    params = InventorySettings()
    mc = run_monte_carlo(inputs, params, replications=3, lead_time_std=0.0, seed=1)
    expected = run_scenario(inputs, params).portfolio
    assert mc.replications.columns[0] == "replication"
    for r in range(3):
        got = mc.replications[mc.replications["replication"] == r].drop(columns="replication")
        pd.testing.assert_frame_equal(got.reset_index(drop=True), expected)


def test_seeded_and_reproducible(inputs: SimulationInputs) -> None:
    data = _volatile(inputs)
    params = replace_params(InventorySettings(), lead_time_days=3)
    a = run_monte_carlo(data, params, 4, lead_time_std=2.0, seed=7).replications
    b = run_monte_carlo(data, params, 4, lead_time_std=2.0, seed=7).replications
    c = run_monte_carlo(data, params, 4, lead_time_std=2.0, seed=8).replications
    pd.testing.assert_frame_equal(a, b)
    assert not a["total_cost"].equals(c["total_cost"])
    assert a["replication"].tolist() == [r for r in range(4) for _ in range(3)]


def test_common_random_numbers_across_policies(make_inputs: InputsFactory) -> None:
    # Champion and baseline have the same forecasts and errors -> identical policies, which
    # must then see identical KPIs in every replication (same lead-time draws).
    data = _volatile(make_inputs(0.5, 0.5))
    params = replace_params(InventorySettings(), lead_time_days=3)
    reps = run_monte_carlo(data, params, 5, lead_time_std=2.0, seed=3).replications
    wide = reps.pivot(index="replication", columns="policy", values="total_cost")
    assert wide["forecast_driven"].tolist() == wide["ma_safety_stock"].tolist()
    assert wide["forecast_driven"].nunique() > 1  # replications do differ from each other


def test_lead_time_spread_widens_the_optimised_safety_stock(inputs: SimulationInputs) -> None:
    params = InventorySettings()
    calm = run_monte_carlo(inputs, params, 1, lead_time_std=0.0, seed=1).replications
    wide = run_monte_carlo(inputs, params, 1, lead_time_std=1.5, seed=1).replications
    calm_inv = calm.set_index("policy")["avg_inventory_value"]
    wide_inv = wide.set_index("policy")["avg_inventory_value"]
    assert wide_inv["forecast_driven"] > calm_inv["forecast_driven"]


def test_run_monte_carlo_rejects_zero_replications(inputs: SimulationInputs) -> None:
    with pytest.raises(ValueError, match="replications"):
        run_monte_carlo(inputs, InventorySettings(), 0, lead_time_std=1.0, seed=1)


def test_sample_lead_times() -> None:
    rng = np.random.default_rng(0)
    fixed = sample_lead_times(rng, 7, 0.0, (2, 3))
    assert fixed.dtype == np.int64
    assert fixed.tolist() == [[7, 7, 7], [7, 7, 7]]
    draws = sample_lead_times(rng, 7, 2.0, (200, 200))
    assert draws.dtype == np.int64
    assert draws.min() >= 1
    assert draws.mean() == pytest.approx(7.0, abs=0.05)
    assert draws.std() == pytest.approx(np.sqrt(4.0 + 1.0 / 12.0), abs=0.05)  # + rounding
    short = sample_lead_times(rng, 1, 3.0, (100, 100))
    assert short.min() == 1  # floored at one day


@pytest.mark.parametrize(("mean", "std"), [(0, 1.0), (7, -1.0)])
def test_sample_lead_times_validation(mean: int, std: float) -> None:
    with pytest.raises(ValueError, match="lead time"):
        sample_lead_times(np.random.default_rng(0), mean, std, (1, 1))


def _reps(costs: dict[str, list[float]]) -> pd.DataFrame:
    rows = [
        {"replication": r, "policy": policy, "total_cost": cost}
        | {k: float(r + 1) for k in KPI_COLUMNS if k != "total_cost"}
        for policy, values in costs.items()
        for r, cost in enumerate(values)
    ]
    return pd.DataFrame(rows)


def test_summarize_replications_hand_values() -> None:
    reps = _reps({"ma_safety_stock": [10.0, 20.0, 30.0], "forecast_driven": [9.0, 18.0, 27.0]})
    summary = summarize_replications(reps, interval=0.9)
    assert summary["policy"].tolist() == ["ma_safety_stock", "forecast_driven"]
    ma = summary.iloc[0]
    # linear quantiles of [10, 20, 30]: 5 % -> 11, 95 % -> 29
    assert (ma["total_cost_mean"], ma["total_cost_lo"], ma["total_cost_hi"]) == pytest.approx(
        (20.0, 11.0, 29.0)
    )
    # the other KPIs are 1, 2, 3 in replications 0, 1, 2
    assert (ma["fill_rate_mean"], ma["fill_rate_lo"], ma["fill_rate_hi"]) == pytest.approx(
        (2.0, 1.1, 2.9)
    )
    assert {f"{k}_{s}" for k in KPI_COLUMNS for s in ("mean", "lo", "hi")} <= set(summary)


def test_paired_saving_hand_values() -> None:
    # savings: (100-90)/100 = 10 %, (100-105)/100 = -5 %, (200-180)/200 = 10 %
    reps = _reps(
        {"ma_safety_stock": [100.0, 100.0, 200.0], "forecast_driven": [90.0, 105.0, 180.0]}
    )
    s = paired_saving(reps, interval=0.9)
    assert s["mean"] == pytest.approx(5.0)
    assert s["share_cheaper"] == pytest.approx(2 / 3)
    # sorted [-5, 10, 10]: 5 % quantile = -5 + 0.1 * 15 = -3.5, 95 % = 10
    assert (s["lo"], s["hi"]) == pytest.approx((-3.5, 10.0))


def test_replication_savings_hand_values() -> None:
    reps = _reps(
        {"ma_safety_stock": [100.0, 100.0, 200.0], "forecast_driven": [90.0, 105.0, 180.0]}
    )
    saving = replication_savings(reps)
    assert saving.index.tolist() == [0, 1, 2]
    assert saving.tolist() == pytest.approx([10.0, -5.0, 10.0])
    reverse = replication_savings(reps, policy="ma_safety_stock", reference="forecast_driven")
    assert reverse.tolist() == pytest.approx([-100 / 9, 100 / 21, -100 / 9])


def test_paired_saving_and_summary_validation() -> None:
    reps = _reps({"ma_safety_stock": [0.0, 100.0], "forecast_driven": [1.0, 90.0]})
    with pytest.raises(ValueError, match="positive cost"):
        paired_saving(reps)
    with pytest.raises(ValueError, match="positive cost"):
        replication_savings(reps)
    with pytest.raises(ValueError, match="interval"):
        paired_saving(reps, interval=1.0)
    with pytest.raises(ValueError, match="interval"):
        summarize_replications(reps, interval=0.0)
