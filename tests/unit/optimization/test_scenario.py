import numpy as np
import pandas as pd
import pytest

from demand_engine.config import InventorySettings
from demand_engine.optimization import scenario
from demand_engine.optimization.scenario import (
    POLICY_NAMES,
    SimulationInputs,
    compare_variants,
    replace_params,
    run_scenario,
    sensitivity,
    to_matrix,
    window_ids,
)

IDS = ["a", "b"]
DATES = pd.date_range("2020-03-01", periods=28)


def _long(values: dict[str, float], col: str = "y") -> pd.DataFrame:
    return pd.concat(
        [
            pd.DataFrame({"unique_id": uid, "ds": DATES, col: v, "sell_price": 2.0})
            for uid, v in values.items()
        ]
    )


def test_to_matrix_order_and_gaps() -> None:
    df = _long({"b": 2.0, "a": 1.0})
    m = to_matrix(df, "y", IDS, DATES)
    assert m[:, 0].tolist() == [1.0, 2.0]
    with pytest.raises(ValueError, match="missing"):
        to_matrix(df.iloc[1:], "y", IDS, DATES)


def test_build_inputs_alignment(inputs: SimulationInputs) -> None:
    assert inputs.unique_ids == IDS
    assert inputs.demand.shape == (2, 28)
    assert inputs.hist_mean.tolist() == [3.0, 3.0]
    assert inputs.long_run_mean.tolist() == [3.0, 3.0]
    assert inputs.price.tolist() == [2.0, 2.0]
    assert inputs.window_id.tolist() == [0] * 28


def test_run_scenario_outputs(inputs: SimulationInputs) -> None:
    result = run_scenario(inputs, InventorySettings())
    assert set(result.outputs) == set(POLICY_NAMES)
    port = result.portfolio.set_index("policy")
    assert port.loc["rule_of_thumb", "savings_vs_baseline_pct"] == 0.0
    assert (port["fill_rate"].between(0, 1)).all()
    assert len(result.policy_table) == 2
    table = result.policy_table.set_index("unique_id")
    # champion over-forecasts by 0.5/day -> 7-day bias of -3.5 and no spread
    assert table.loc["a", "forecast_bias"] == pytest.approx(-3.5)
    assert table.loc["a", "sigma_protection"] == pytest.approx(0.0)
    assert table.loc["a", "safety_stock"] == pytest.approx(-3.5)
    assert table.loc["a", "reorder_point"] == pytest.approx(7 * 3.0 - 3.5)


def test_higher_service_level_never_reduces_safety_stock(inputs: SimulationInputs) -> None:
    low = run_scenario(inputs, replace_params(InventorySettings(), service_level=0.8))
    high = run_scenario(inputs, replace_params(InventorySettings(), service_level=0.99))
    assert (high.policy_table["safety_stock"] >= low.policy_table["safety_stock"]).all()


def test_sensitivity_grid(inputs: SimulationInputs) -> None:
    sens = sensitivity(inputs, InventorySettings(), [0.9, 0.95])
    assert len(sens) == 2 * len(POLICY_NAMES)
    assert set(sens["service_level"]) == {0.9, 0.95}


def test_replace_params_validates() -> None:
    assert replace_params(InventorySettings(), lead_time_days=3).lead_time_days == 3
    with pytest.raises(ValueError, match="service_level"):
        replace_params(InventorySettings(), service_level=1.5)


def test_deterministic(inputs: SimulationInputs) -> None:
    a = run_scenario(inputs, InventorySettings()).portfolio
    b = run_scenario(inputs, InventorySettings()).portfolio
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a["total_cost"]).all()


def test_window_ids_map_dates_to_cutoffs() -> None:
    fc = pd.DataFrame(
        {
            "ds": pd.date_range("2020-01-01", periods=4),
            "cutoff": pd.to_datetime(["2019-12-31"] * 2 + ["2020-01-02"] * 2),
        }
    )
    assert window_ids(fc, pd.DatetimeIndex(fc["ds"])).tolist() == [0, 0, 1, 1]
    with pytest.raises(ValueError, match="no forecast"):
        window_ids(fc, pd.date_range("2020-01-01", periods=5))
    dup = pd.concat([fc, fc.assign(cutoff=pd.Timestamp("2019-12-01"))])
    with pytest.raises(ValueError, match="more than one"):
        window_ids(dup, pd.DatetimeIndex(fc["ds"]))


def test_portfolio_reports_stockout_days_per_series(inputs: SimulationInputs) -> None:
    result = run_scenario(inputs, InventorySettings())
    port = result.portfolio.set_index("policy")
    for name, out in result.outputs.items():
        assert port.loc[name, "avg_stockout_days"] == out.summary["stockout_days"].mean()


@pytest.mark.parametrize(("rule", "kind"), [("sQ", "sQ"), ("sS", "sS"), ("RS", "sS")])
def test_policy_type_selects_the_replenishment_rule(
    inputs: SimulationInputs, rule: str, kind: str
) -> None:
    params = replace_params(InventorySettings(), policy_type=rule, review_period_days=7)
    result = run_scenario(inputs, params)
    for name in ("ma_safety_stock", "forecast_driven"):
        policy = result.policies[name]
        assert policy.kind == kind
        gap = policy.quantity - policy.reorder_point
        assert gap.tolist() == pytest.approx(np.zeros_like(gap) if rule == "RS" else gap)
    assert result.policies["rule_of_thumb"].kind == "sS"  # the baseline never changes
    assert (result.policy_table["policy_type"] == rule).all()


def test_policy_table_order_quantity_per_rule(inputs: SimulationInputs) -> None:
    # EOQ: sqrt(2 * (3 * 365) * 10 / (2 * 0.25)) = sqrt(43800) = 209.28 units
    sq = run_scenario(inputs, InventorySettings()).policy_table
    assert sq["order_quantity"].tolist() == pytest.approx([209.2845] * 2, abs=1e-4)
    # (R, S) weekly: the typical order is one review period of forecast = 7 x 3 units
    rs = run_scenario(
        inputs, replace_params(InventorySettings(), policy_type="RS", review_period_days=7)
    ).policy_table
    assert rs["order_quantity"].tolist() == pytest.approx([21.0, 21.0])


def test_newsvendor_service_level_hand_calculated(inputs: SimulationInputs) -> None:
    # price $2, 3 units/day, $10 per order, 25 %/year: Q = 209.2845 -> cycle = Q / 3 = 69.7615
    # days; Co = 2 * 0.25 / 365 * 69.7615 = $0.0955637; Cu = 1 x price = $2
    # -> 2 / 2.0955637 = 0.954397
    params = replace_params(InventorySettings(), service_level_method="newsvendor")
    table = run_scenario(inputs, params).policy_table
    assert table["service_level"].tolist() == pytest.approx([0.954397] * 2, abs=1e-6)
    # (R, S) weekly: Co = 7 days of holding = $0.0095890 -> 2 / 2.0095890 = 0.995228
    rs = replace_params(params, policy_type="RS", review_period_days=7)
    assert run_scenario(inputs, rs).policy_table["service_level"].tolist() == pytest.approx(
        [0.995228] * 2, abs=1e-6
    )


def test_sensitivity_sweeps_target_levels_even_for_newsvendor(
    inputs: SimulationInputs, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[InventorySettings] = []

    def spy(inp: SimulationInputs, params: InventorySettings) -> scenario.ScenarioResult:
        seen.append(params)
        return run_scenario(inp, params)

    monkeypatch.setattr(scenario, "run_scenario", spy)
    base = replace_params(InventorySettings(), service_level_method="newsvendor")
    sensitivity(inputs, base, [0.9, 0.99])
    assert [(p.service_level, p.service_level_method) for p in seen] == [
        (0.9, "target"),
        (0.99, "target"),
    ]


def test_compare_variants(inputs: SimulationInputs) -> None:
    variants: dict[str, dict[str, float | int | str]] = {
        "default": {},
        "weekly order-up-to": {"policy_type": "RS", "review_period_days": 7},
    }
    board = compare_variants(inputs, InventorySettings(), variants)
    assert board.columns[0] == "variant"
    assert board["variant"].tolist() == ["default"] * 3 + ["weekly order-up-to"] * 3
    default = run_scenario(inputs, InventorySettings()).portfolio
    pd.testing.assert_frame_equal(
        board[board["variant"] == "default"].drop(columns="variant").reset_index(drop=True),
        default,
    )
