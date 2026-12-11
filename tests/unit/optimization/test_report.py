from collections.abc import Callable

import pytest

from demand_engine.config import InventorySettings
from demand_engine.optimization.montecarlo import run_monte_carlo
from demand_engine.optimization.report import inventory_report, money, percent
from demand_engine.optimization.scenario import (
    SimulationInputs,
    compare_variants,
    run_scenario,
    sensitivity,
)


@pytest.mark.parametrize(
    ("value", "text"), [(64524.4, "$64,524"), (0.0, "$0"), (1234567.89, "$1,234,568")]
)
def test_money(value: float, text: str) -> None:
    assert money(value) == text


@pytest.mark.parametrize(("value", "text"), [(0.986, "98.6 %"), (1.0, "100.0 %"), (0.0, "0.0 %")])
def test_percent(value: float, text: str) -> None:
    assert percent(value) == text


InputsFactory = Callable[[float, float], SimulationInputs]  # the conftest fixture


def _report(inputs: SimulationInputs, params: InventorySettings) -> str:
    variants: dict[str, dict[str, float | int | str]] = {
        "(s, Q), daily review": {},
        "(R, S), weekly review": {"policy_type": "RS", "review_period_days": 7},
    }
    return inventory_report(
        params,
        run_scenario(inputs, params).portfolio,
        compare_variants(inputs, params, variants),
        run_monte_carlo(inputs, params, 3, lead_time_std=1.0, seed=1).replications,
        1.0,
        sensitivity(inputs, params, [0.9, 0.95]),
    )


def test_inventory_report_sections_and_numbers(inputs: SimulationInputs) -> None:
    params = InventorySettings()
    text = _report(inputs, params)
    for heading in (
        "# Inventory simulation report",
        "## Policies at the configured parameters",
        "## Replenishment rules and service-level methods",
        "## Monte Carlo: random supplier lead times (3 replications)",
        "## Cost / service-level trade-off",
    ):
        assert f"\n{heading}\n" in f"\n{text}"
    portfolio = run_scenario(inputs, params).portfolio.set_index("policy")
    assert money(portfolio.loc["forecast_driven", "total_cost"]) in text
    assert "Forecast-driven (ML)" in text
    assert "| (R, S), weekly review | Moving average + safety stock |" in text
    assert "| 90.0 % |" in text  # one trade-off row per level
    assert "| 95.0 % |" in text
    assert "service level 95% target" in text
    assert "Lead time ~ N(7, 1) days" in text
    assert text.endswith("\n")


def test_inventory_report_names_the_newsvendor_method(make_inputs: InputsFactory) -> None:
    params = InventorySettings(service_level_method="newsvendor")
    assert "service level newsvendor (per series)" in _report(make_inputs(0.5, 1.0), params)
