"""Run the policy comparison for one set of inventory parameters (also powers what-if)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from demand_engine.config import InventorySettings
from demand_engine.data.schema import DS, PRICE, UNIQUE_ID, Y
from demand_engine.optimization.formulas import daily_holding_cost, protection_days, safety_stock
from demand_engine.optimization.policies import (
    cycle_days,
    forecast_policy,
    forward_sum,
    newsvendor_service_levels,
    order_quantity,
    rule_of_thumb_policy,
    window_mean,
)
from demand_engine.optimization.simulator import CostModel, Policy, SimulationOutput, simulate
from demand_engine.optimization.uncertainty import protection_error_stats
from demand_engine.types import FloatArray, IntArray, cell

logger = logging.getLogger(__name__)

BASELINE_POLICY = "rule_of_thumb"
POLICY_NAMES = ("rule_of_thumb", "ma_safety_stock", "forecast_driven")

# Replenishment rules compared on the same demand, costs and forecasts (the pipeline's
# ``policy_comparison`` study, shown in this order by the API). Each variant fixes its own
# review period and service-level method, so its label is always accurate.
POLICY_VARIANTS: dict[str, dict[str, float | int | str]] = {
    "(s, Q), daily review": {
        "policy_type": "sQ", "review_period_days": 1, "service_level_method": "target"},
    "(s, S), daily review": {
        "policy_type": "sS", "review_period_days": 1, "service_level_method": "target"},
    "(R, S), weekly review": {
        "policy_type": "RS", "review_period_days": 7, "service_level_method": "target"},
    "(R, S), review every 28 days": {
        "policy_type": "RS", "review_period_days": 28, "service_level_method": "target"},
    "(s, Q), newsvendor service levels": {
        "policy_type": "sQ", "review_period_days": 1, "service_level_method": "newsvendor"},
}  # fmt: skip


@dataclass(frozen=True)
class SimulationInputs:
    """Everything the simulator needs, aligned on ``unique_ids`` x ``dates``.

    Attributes:
        unique_ids: Series keys (row order of all arrays).
        dates: Simulated days.
        demand: Actual demand in the test period ``(n, T)``.
        price: Average selling price per series ``(n,)``.
        hist_mean: Mean daily demand over the 28 days before the test period ``(n,)``
            (sets the common starting stock).
        long_run_mean: Mean daily demand over the last year before the test period ``(n,)``
            (drives the shared EOQ lot size).
        window_id: Forecast window (cut-off index) of each simulated day ``(T,)``.
        champion_forecast: Champion model test forecasts ``(n, T)``.
        baseline_forecast: Moving-average test forecasts ``(n, T)``.
        champion_errors: Champion validation forecasts (for error-based safety stock).
        baseline_errors: Baseline-model validation forecasts.
        champion: Champion model name.
    """

    unique_ids: list[str]
    dates: pd.DatetimeIndex
    demand: FloatArray
    price: FloatArray
    hist_mean: FloatArray
    long_run_mean: FloatArray
    window_id: IntArray
    champion_forecast: FloatArray
    baseline_forecast: FloatArray
    champion_errors: pd.DataFrame
    baseline_errors: pd.DataFrame
    champion: str


@dataclass(frozen=True)
class PolicyPlan:
    """The three policies for one parameter set, with the inputs the simulator needs.

    Attributes:
        params: Inventory parameters the policies were built for.
        policies: Policy per name (see :data:`POLICY_NAMES`).
        costs: Per-series cost model.
        initial_on_hand: Common starting stock per series (units).
        lot_size: EOQ per series (units), shared by the optimised policies.
        service_level: Target cycle service level, one value or one per series.
        champion_bias: Champion's mean cumulative error over the protection period.
        champion_sigma: Champion's std of that error (units).
    """

    params: InventorySettings
    policies: dict[str, Policy]
    costs: CostModel
    initial_on_hand: FloatArray
    lot_size: FloatArray
    service_level: float | FloatArray
    champion_bias: FloatArray
    champion_sigma: FloatArray


@dataclass(frozen=True)
class ScenarioResult:
    """Simulation outputs for all policies plus portfolio KPIs and per-series policy table."""

    params: InventorySettings
    outputs: dict[str, SimulationOutput]
    policies: dict[str, Policy]
    portfolio: pd.DataFrame
    policy_table: pd.DataFrame


def to_matrix(
    df: pd.DataFrame, value: str, unique_ids: list[str], dates: pd.DatetimeIndex
) -> FloatArray:
    """Pivot a long table to an ``(n, T)`` array in the given order; raises on gaps."""
    wide = df.pivot(index=UNIQUE_ID, columns=DS, values=value).reindex(
        index=unique_ids, columns=dates
    )
    if wide.isna().any().any():
        raise ValueError(f"'{value}' is missing for some series/dates")
    return wide.to_numpy(dtype="float64")


def build_inputs(
    history: pd.DataFrame,
    test_actuals: pd.DataFrame,
    champion_test: pd.DataFrame,
    baseline_test: pd.DataFrame,
    champion_val: pd.DataFrame,
    baseline_val: pd.DataFrame,
    champion: str,
) -> SimulationInputs:
    """Align all tables into :class:`SimulationInputs`.

    Args:
        history: Demand before the test period (starting stock and long-run EOQ rate).
        test_actuals: Long table of the test period (``y`` and ``sell_price``).
        champion_test: Champion forecasts for the test period (with ``cutoff``).
        baseline_test: Baseline-model forecasts for the test period.
        champion_val: Champion validation-fold forecasts (with ``y``).
        baseline_val: Baseline validation-fold forecasts (with ``y``).
        champion: Champion model name.
    """
    unique_ids = sorted(test_actuals[UNIQUE_ID].unique().tolist())
    dates = pd.DatetimeIndex(sorted(test_actuals[DS].unique()))
    last = history[DS].max()
    recent = history[history[DS] > last - pd.Timedelta(days=28)]
    hist_mean = recent.groupby(UNIQUE_ID)[Y].mean().reindex(unique_ids).fillna(0.0)
    year = history[history[DS] > last - pd.Timedelta(days=364)]
    long_run = year.groupby(UNIQUE_ID)[Y].mean().reindex(unique_ids).fillna(0.0)
    price = test_actuals.groupby(UNIQUE_ID)[PRICE].mean().reindex(unique_ids)
    return SimulationInputs(
        window_id=window_ids(champion_test, dates),
        unique_ids=unique_ids,
        dates=dates,
        demand=to_matrix(test_actuals, Y, unique_ids, dates),
        price=price.to_numpy(dtype="float64"),
        hist_mean=hist_mean.to_numpy(dtype="float64"),
        long_run_mean=long_run.to_numpy(dtype="float64"),
        champion_forecast=to_matrix(champion_test, "yhat", unique_ids, dates),
        baseline_forecast=to_matrix(baseline_test, "yhat", unique_ids, dates),
        champion_errors=champion_val,
        baseline_errors=baseline_val,
        champion=champion,
    )


def inputs_from_stored(
    *,
    test_start: pd.Timestamp,
    champion: str,
    baseline: str,
    history: pd.DataFrame,
    forecasts: pd.DataFrame,
    validation: pd.DataFrame,
    series: pd.DataFrame,
) -> SimulationInputs:
    """Rebuild simulator inputs from a run's *stored* tables (database or Parquet artifacts).

    Only ~16 weeks of history are stored, so the per-series demand rates the pipeline
    computed from the full history (``avg_daily_sales``, ``long_run_daily_sales``) replace
    the ones :func:`build_inputs` would derive. This keeps every consumer (API what-if,
    Streamlit app) numerically identical to the pipeline.

    Args:
        test_start: First day of the test period.
        champion: Champion model name.
        baseline: Baseline model name (moving average by default).
        history: ``unique_id, ds, y, sell_price`` (recent history + test actuals).
        forecasts: Test forecasts with ``model, unique_id, ds, cutoff, yhat``.
        validation: Validation forecasts with ``model, unique_id, cutoff, ds, y, yhat``.
        series: Catalogue with ``unique_id, avg_daily_sales, long_run_daily_sales``.
    """
    hist = history.assign(**{DS: pd.to_datetime(history[DS])})
    fc = forecasts.assign(
        **{DS: pd.to_datetime(forecasts[DS]), "cutoff": pd.to_datetime(forecasts["cutoff"])}
    )
    val = validation.assign(
        **{DS: pd.to_datetime(validation[DS]), "cutoff": pd.to_datetime(validation["cutoff"])}
    )
    inputs = build_inputs(
        history=hist[hist[DS] < test_start],
        test_actuals=hist.loc[hist[DS] >= test_start, [UNIQUE_ID, DS, Y, PRICE]],
        champion_test=fc[fc["model"] == champion],
        baseline_test=fc[fc["model"] == baseline],
        champion_val=val[val["model"] == champion],
        baseline_val=val[val["model"] == baseline],
        champion=champion,
    )
    rates = series.set_index(UNIQUE_ID).reindex(inputs.unique_ids)
    return replace(
        inputs,
        hist_mean=rates["avg_daily_sales"].fillna(0.0).to_numpy(dtype="float64"),
        long_run_mean=rates["long_run_daily_sales"].fillna(0.0).to_numpy(dtype="float64"),
    )


def window_ids(forecasts: pd.DataFrame, dates: pd.DatetimeIndex) -> IntArray:
    """Index of the forecast cut-off that produced each date (0 = first window).

    Raises:
        ValueError: If a date is covered by no or by several cut-offs.
    """
    per_day = forecasts[[DS, "cutoff"]].drop_duplicates()
    if per_day[DS].duplicated().any():
        raise ValueError("a test date is forecast from more than one cut-off")
    rank = {c: i for i, c in enumerate(sorted(per_day["cutoff"].unique()))}
    mapping = per_day.set_index(DS)["cutoff"].map(rank).reindex(dates)
    if mapping.isna().any():
        raise ValueError("some test dates have no forecast cut-off")
    return mapping.to_numpy(dtype="int64")


def error_stats(
    errors: pd.DataFrame, days: int, unique_ids: list[str]
) -> tuple[FloatArray, FloatArray]:
    """``(bias, sigma)`` arrays aligned to ``unique_ids``; unseen series get the median."""
    stats = protection_error_stats(errors, days).reindex(unique_ids)
    filled = stats.fillna(stats.median()).fillna(0.0)
    return filled["bias"].to_numpy(dtype="float64"), filled["sigma"].to_numpy(dtype="float64")


def service_levels(
    params: InventorySettings, costs: CostModel, lot_size: FloatArray, daily_demand: FloatArray
) -> float | FloatArray:
    """Target cycle service level: the configured value, or the newsvendor level per series.

    Args:
        params: Inventory parameters (``service_level_method``, ``policy_type``, review period).
        costs: Cost model (stockout and daily holding cost per unit).
        lot_size: EOQ per series (units).
        daily_demand: Long-run demand rate per series (units/day), used for the cycle length.
    """
    if params.service_level_method == "target":
        return params.service_level
    cycle = cycle_days(params.policy_type, lot_size, daily_demand, params.review_period_days)
    return newsvendor_service_levels(costs.stockout_per_unit, costs.holding_per_unit_day, cycle)


def build_policies(
    inputs: SimulationInputs, params: InventorySettings, lead_time_std: float = 0.0
) -> PolicyPlan:
    """Build all three policies for ``params``.

    Args:
        inputs: Aligned simulator inputs.
        params: Inventory parameters.
        lead_time_std: Std of the supplier lead time in days, allowed for in the safety
            stock of the optimised policies (0 = the planned lead time is certain).
    """
    p_days = protection_days(params.lead_time_days, params.review_period_days)
    annual_holding = inputs.price * params.holding_cost_rate
    costs = CostModel(
        holding_per_unit_day=daily_holding_cost(inputs.price, params.holding_cost_rate),
        stockout_per_unit=inputs.price * params.stockout_cost_multiplier,
        ordering_cost=params.ordering_cost,
    )
    bias_champion, sigma_champion = error_stats(inputs.champion_errors, p_days, inputs.unique_ids)
    bias_baseline, sigma_baseline = error_stats(inputs.baseline_errors, p_days, inputs.unique_ids)
    lot_size = order_quantity(inputs.long_run_mean, params.ordering_cost, annual_holding)
    level = service_levels(params, costs, lot_size, inputs.long_run_mean)

    def optimised(name: str, forecast: FloatArray, bias: FloatArray, sigma: FloatArray) -> Policy:
        return forecast_policy(
            name,
            forecast,
            inputs.window_id,
            bias,
            sigma,
            p_days,
            level,
            lot_size,
            policy_type=params.policy_type,
            lead_time_std=lead_time_std,
        )

    policies = {
        "rule_of_thumb": rule_of_thumb_policy(
            window_mean(inputs.baseline_forecast, inputs.window_id),
            params.lead_time_days,
            params.baseline_cover_days,
        ),
        "ma_safety_stock": optimised(
            "ma_safety_stock", inputs.baseline_forecast, bias_baseline, sigma_baseline
        ),
        "forecast_driven": optimised(
            "forecast_driven", inputs.champion_forecast, bias_champion, sigma_champion
        ),
    }
    return PolicyPlan(
        params=params,
        policies=policies,
        costs=costs,
        initial_on_hand=np.round(inputs.hist_mean * params.initial_cover_days),
        lot_size=lot_size,
        service_level=level,
        champion_bias=bias_champion,
        champion_sigma=sigma_champion,
    )


def run_scenario(inputs: SimulationInputs, params: InventorySettings) -> ScenarioResult:
    """Build all three policies for ``params`` and simulate them on actual demand."""
    plan = build_policies(inputs, params)
    outputs = {
        name: simulate(
            inputs.demand,
            policy,
            plan.costs,
            params.lead_time_days,
            params.review_period_days,
            plan.initial_on_hand,
            inputs.unique_ids,
        )
        for name, policy in plan.policies.items()
    }
    portfolio = portfolio_summary(outputs, inputs.price)
    return ScenarioResult(params, outputs, plan.policies, portfolio, policy_table(inputs, plan))


def compare_variants(
    inputs: SimulationInputs,
    params: InventorySettings,
    variants: dict[str, dict[str, float | int | str]],
) -> pd.DataFrame:
    """Portfolio KPIs of every policy under each named parameter variant.

    Args:
        inputs: Aligned simulator inputs.
        params: Base inventory parameters.
        variants: Label -> parameter changes, e.g. ``{"(R, S) weekly": {"policy_type": "RS",
            "review_period_days": 7}}``.

    Returns:
        :func:`portfolio_summary` rows with a leading ``variant`` column.
    """
    frames = [
        run_scenario(inputs, replace_params(params, **changes)).portfolio.assign(variant=label)
        for label, changes in variants.items()
    ]
    board = pd.concat(frames, ignore_index=True)
    return board[["variant", *[c for c in board.columns if c != "variant"]]]


def portfolio_summary(outputs: dict[str, SimulationOutput], price: FloatArray) -> pd.DataFrame:
    """Aggregate KPIs per policy and savings relative to :data:`BASELINE_POLICY`."""
    rows = []
    for name, out in outputs.items():
        s = out.summary
        demanded = float(s["units_demanded"].sum())
        rows.append(
            {
                "policy": name,
                "total_cost": float(s["total_cost"].sum()),
                "holding_cost": float(s["holding_cost"].sum()),
                "ordering_cost": float(s["ordering_cost"].sum()),
                "stockout_cost": float(s["stockout_cost"].sum()),
                "fill_rate": 1.0 - float(s["units_lost"].sum()) / demanded if demanded > 0 else 1.0,
                "stockout_day_rate": float(s["stockout_days"].sum()) / out.on_hand.size,
                "avg_stockout_days": float(s["stockout_days"].mean()),
                "avg_inventory_value": float((out.on_hand.mean(axis=1) * price).sum()),
                "n_orders": int(s["n_orders"].sum()),
            }
        )
    df = pd.DataFrame(rows).set_index("policy")
    base = cell(df, BASELINE_POLICY, "total_cost")
    df["savings_vs_baseline_pct"] = 100.0 * (base - df["total_cost"]) / base if base > 0 else 0.0
    return df.reset_index()


def policy_table(inputs: SimulationInputs, plan: PolicyPlan) -> pd.DataFrame:
    """Per-series recommendation of the forecast-driven policy for the first test day.

    ``safety_stock`` is the full buffer above the forecast: bias correction + ``z * sigma``.
    ``reorder_point`` is the level that triggers an order (the order-up-to level ``S`` for
    (R, S)); ``order_quantity`` is the EOQ lot for (s, Q) and (s, S) (``S - s``) and the
    forecast demand of one review period, i.e. the typical order, for (R, S).
    """
    params = plan.params
    policy = plan.policies["forecast_driven"]
    if params.policy_type == "RS":
        days = params.review_period_days
        order_size = forward_sum(inputs.champion_forecast, days, inputs.window_id)[:, 0]
    else:
        order_size = plan.lot_size
    return pd.DataFrame(
        {
            UNIQUE_ID: inputs.unique_ids,
            "mean_daily_forecast": inputs.champion_forecast.mean(axis=1),
            "forecast_bias": plan.champion_bias,
            "sigma_protection": plan.champion_sigma,
            "safety_stock": plan.champion_bias
            + safety_stock(plan.champion_sigma, plan.service_level),
            "reorder_point": policy.reorder_point[:, 0],
            "order_quantity": order_size,
            "service_level": plan.service_level,
            "lead_time_days": params.lead_time_days,
            "policy_type": params.policy_type,
        }
    )


def sensitivity(
    inputs: SimulationInputs, params: InventorySettings, service_levels: list[float]
) -> pd.DataFrame:
    """Cost / fill-rate trade-off curve across target service levels for every policy."""
    frames = []
    for level in service_levels:
        target = replace_params(params, service_level=level, service_level_method="target")
        result = run_scenario(inputs, target)
        frames.append(result.portfolio.assign(service_level=level))
    return pd.concat(frames, ignore_index=True)


def replace_params(params: InventorySettings, **changes: float | int | str) -> InventorySettings:
    """Return validated parameters with some fields changed."""
    merged = params.model_dump() | changes
    return InventorySettings.model_validate(merged)
