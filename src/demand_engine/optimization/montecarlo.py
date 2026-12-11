"""Monte Carlo study: actual test-period demand replayed under random supplier lead times.

The deterministic replay (:func:`~demand_engine.optimization.scenario.run_scenario`)
assumes every order arrives exactly after the planned lead time ``L``. Real suppliers
are early or late. Each replication draws a lead time for every possible order (series x
day) and replays the *actual* demand of the test period through all three policies:

* lead times are ``N(L, sigma_L)`` rounded to whole days and at least one day;
* common random numbers: within a replication every policy faces the same lead times
  (the supplier is late on the same days whoever orders), so policy differences are not
  noise from different draws;
* the optimised policies know ``sigma_L`` and widen their safety stock accordingly
  (:func:`~demand_engine.optimization.formulas.lead_time_adjusted_sigma`); the rule of
  thumb uses no statistics.

With ``sigma_L = 0`` every replication reproduces the deterministic replay exactly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demand_engine.config import InventorySettings
from demand_engine.optimization.scenario import (
    SimulationInputs,
    build_policies,
    portfolio_summary,
)
from demand_engine.optimization.simulator import simulate
from demand_engine.types import IntArray

logger = logging.getLogger(__name__)

KPI_COLUMNS = ("total_cost", "fill_rate", "avg_stockout_days", "avg_inventory_value", "n_orders")
DEFAULT_INTERVAL = 0.9


@dataclass(frozen=True)
class MonteCarloResult:
    """Portfolio KPIs of every policy in every replication.

    Attributes:
        replications: :func:`~demand_engine.optimization.scenario.portfolio_summary` rows
            with a ``replication`` column.
        lead_time_std: Std of the supplier lead time in days.
    """

    replications: pd.DataFrame
    lead_time_std: float


def sample_lead_times(
    rng: np.random.Generator, mean_days: int, std_days: float, shape: tuple[int, ...]
) -> IntArray:
    """Supplier lead time of every possible order: ``N(mean, std)`` in whole days, at least 1.

    Args:
        rng: Random generator (seeded by the caller).
        mean_days: Planned lead time in days (>= 1).
        std_days: Lead-time standard deviation in days (>= 0).
        shape: ``(n_series, n_days)``.
    """
    if mean_days < 1 or std_days < 0:
        raise ValueError("mean lead time must be >= 1 day and its std non-negative")
    if std_days == 0:
        return np.full(shape, mean_days, dtype=np.int64)
    draws = np.rint(rng.normal(mean_days, std_days, size=shape))
    lead: IntArray = np.maximum(draws, 1.0).astype(np.int64)
    return lead


def run_monte_carlo(
    inputs: SimulationInputs,
    params: InventorySettings,
    replications: int,
    lead_time_std: float,
    seed: int,
) -> MonteCarloResult:
    """Replay actual demand ``replications`` times with random supplier lead times.

    Args:
        inputs: Aligned simulator inputs (actual demand, forecasts, errors, prices).
        params: Inventory parameters (planned lead time, costs, policy type, ...).
        replications: Number of replications (>= 1).
        lead_time_std: Lead-time standard deviation in days (>= 0).
        seed: Seed of the lead-time draws.
    """
    if replications < 1:
        raise ValueError("replications must be >= 1")
    plan = build_policies(inputs, params, lead_time_std=lead_time_std)
    rng = np.random.default_rng(seed)
    frames = []
    for r in range(replications):
        lead = sample_lead_times(rng, params.lead_time_days, lead_time_std, inputs.demand.shape)
        outputs = {
            name: simulate(
                inputs.demand,
                policy,
                plan.costs,
                lead,
                params.review_period_days,
                plan.initial_on_hand,
            )
            for name, policy in plan.policies.items()
        }
        frames.append(portfolio_summary(outputs, inputs.price).assign(replication=r))
    board = pd.concat(frames, ignore_index=True)
    board = board[["replication", *[c for c in board.columns if c != "replication"]]]
    return MonteCarloResult(replications=board, lead_time_std=lead_time_std)


def summarize_replications(
    replications: pd.DataFrame, interval: float = DEFAULT_INTERVAL
) -> pd.DataFrame:
    """Mean and central ``interval`` of each KPI per policy across replications.

    Returns:
        One row per policy (in order of appearance) with ``<kpi>_mean``, ``<kpi>_lo`` and
        ``<kpi>_hi`` for every column in :data:`KPI_COLUMNS`.
    """
    if not 0.0 < interval < 1.0:
        raise ValueError("interval must be in (0, 1)")
    tail = (1.0 - interval) / 2.0
    rows = []
    for policy, g in replications.groupby("policy", sort=False):
        row: dict[str, object] = {"policy": policy}
        for kpi in KPI_COLUMNS:
            row[f"{kpi}_mean"] = float(g[kpi].mean())
            row[f"{kpi}_lo"] = float(g[kpi].quantile(tail))
            row[f"{kpi}_hi"] = float(g[kpi].quantile(1.0 - tail))
        rows.append(row)
    return pd.DataFrame(rows)


def replication_savings(
    replications: pd.DataFrame,
    policy: str = "forecast_driven",
    reference: str = "ma_safety_stock",
) -> pd.Series:
    """Cost saving of ``policy`` over ``reference`` in each replication, in percent.

    Both policies faced the same lead times within a replication, so the difference is
    a paired comparison.

    Returns:
        Saving in % of the reference cost, indexed by replication (ascending).

    Raises:
        ValueError: If a reference cost is not positive.
    """
    wide = replications.pivot(index="replication", columns="policy", values="total_cost")
    if (wide[reference] <= 0).any():
        raise ValueError(f"'{reference}' must have a positive cost in every replication")
    saving: pd.Series = 100.0 * (wide[reference] - wide[policy]) / wide[reference]
    return saving.rename("saving_pct")


def paired_saving(
    replications: pd.DataFrame,
    policy: str = "forecast_driven",
    reference: str = "ma_safety_stock",
    interval: float = DEFAULT_INTERVAL,
) -> dict[str, float]:
    """Summary of :func:`replication_savings` across replications.

    Returns:
        ``mean``, ``lo``, ``hi`` (central ``interval``) of the saving in percent of the
        reference cost, and ``share_cheaper``: the fraction of replications in which
        ``policy`` costs less.

    Raises:
        ValueError: If a reference cost is not positive or ``interval`` is out of range.
    """
    if not 0.0 < interval < 1.0:
        raise ValueError("interval must be in (0, 1)")
    saving = replication_savings(replications, policy, reference)
    tail = (1.0 - interval) / 2.0
    return {
        "mean": float(saving.mean()),
        "lo": float(saving.quantile(tail)),
        "hi": float(saving.quantile(1.0 - tail)),
        "share_cheaper": float((saving > 0).mean()),
    }
