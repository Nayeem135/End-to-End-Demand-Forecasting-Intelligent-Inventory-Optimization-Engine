"""Construct the replenishment policies compared in the simulation.

Information rule (no look-ahead): on day ``t`` a policy may only use the forecast
issued at the latest cut-off on or before ``t``. The test period is a sequence of
forecast *windows* (one per cut-off); ``window_id[t]`` says which window day ``t``
belongs to. Beyond the end of its own window a forecast is extended by repeating
its final week (keeping the weekday pattern) - never by peeking at the next
window's forecast.

1. ``rule_of_thumb``: typical manual min/max rule - reorder when the position falls
   below ``L`` days of recent average sales, fill up to ``N`` days of cover. The
   "recent average" is refreshed at every cut-off. No safety-stock maths.
2. ``ma_safety_stock``: forecast-based policy - reorder level = forecast over the
   protection period + safety stock from measured errors - fed with the moving-average
   forecast.
3. ``forecast_driven``: the *identical* policy fed with the champion model's daily
   forecast and its own measured errors.

Policies 2 and 3 use one of three classical replenishment rules (``policy_type``):

* ``sQ`` - (s, Q): when the inventory position is at or below ``s``, order the smallest
  multiple of ``Q`` that lifts it above ``s`` (the default);
* ``sS`` - (s, S): when the position is at or below ``s``, order up to ``S = s + Q``;
* ``RS`` - (R, S): at every review (every ``R`` days) order up to ``S``; ``S`` covers the
  protection period ``L + R - 1``, exactly like ``s`` in the other two rules.

The target cycle service level is either one configured value for every series or the
cost-optimal *newsvendor* level per series (:func:`newsvendor_service_levels`).

The order quantity ``Q`` is the EOQ of the *long-run* demand rate (last year of
history) and is shared by policies 2 and 3: lot sizing is a long-run economic
decision, while the forecast's job is timing (when to reorder). Using a 28-day
forecast for EOQ would let a zero forecast for a slow mover collapse ``Q`` to one
unit and generate absurd ordering costs. Policies 2 and 3 therefore differ *only*
in the forecast behind the reorder point, so their cost gap isolates the value
of forecast accuracy.
"""

from __future__ import annotations

import numpy as np

from demand_engine.config import PolicyType
from demand_engine.optimization.formulas import (
    DAYS_PER_YEAR,
    cycle_service_level,
    eoq,
    lead_time_adjusted_sigma,
    safety_stock,
)
from demand_engine.optimization.simulator import Policy
from demand_engine.types import FloatArray, IntArray

_SEASON = 7
# Newsvendor levels are kept within [0.5, 0.999]: never plan below expected demand (the
# same floor as the configured target), and stop where the normal tail (z = 3.09) is no
# longer a credible model of rare stock-outs.
NEWSVENDOR_BOUNDS = (0.5, 0.999)


def _blocks(window_id: IntArray) -> list[tuple[int, int]]:
    """Contiguous ``[start, end)`` index ranges of each forecast window."""
    if window_id.ndim != 1 or window_id.size == 0:
        raise ValueError("window_id must be a non-empty 1-D array")
    if np.any(np.diff(window_id) < 0):
        raise ValueError("window_id must be non-decreasing")
    edges = np.flatnonzero(np.diff(window_id)) + 1
    starts = np.r_[0, edges]
    ends = np.r_[edges, window_id.size]
    return list(zip(starts.tolist(), ends.tolist(), strict=True))


def window_mean(forecast: FloatArray, window_id: IntArray) -> FloatArray:
    """Each day's value replaced by the mean forecast of its window, shape ``(n, T)``."""
    out = np.empty_like(forecast)
    for start, end in _blocks(window_id):
        out[:, start:end] = forecast[:, start:end].mean(axis=1, keepdims=True)
    return out


def forward_sum(forecast: FloatArray, days: int, window_id: IntArray) -> FloatArray:
    """For each day ``t`` the forecast total over ``t+1 .. t+days`` using only ``t``'s window.

    Beyond the window end the forecast is continued by cycling its last week.
    """
    if days < 1:
        raise ValueError("days must be >= 1")
    n = forecast.shape[0]
    out = np.empty_like(forecast)
    for start, end in _blocks(window_id):
        block = forecast[:, start:end]
        tail = block[:, -min(_SEASON, block.shape[1]) :]
        reps = int(np.ceil(days / tail.shape[1])) + 1
        padded = np.concatenate([block, np.tile(tail, (1, reps))], axis=1)
        csum = np.concatenate([np.zeros((n, 1)), np.cumsum(padded, axis=1)], axis=1)
        t = np.arange(end - start)
        out[:, start:end] = csum[:, t + 1 + days] - csum[:, t + 1]
    return out


def rule_of_thumb_policy(recent_mean: FloatArray, lead_time: int, cover_days: int) -> Policy:
    """Min/max rule from a daily demand rate ``(n, T)``: ``s = L x rate``, ``S = N x rate``."""
    s = recent_mean * lead_time
    big_s = np.maximum(recent_mean * cover_days, s + 1.0)
    return Policy(name="rule_of_thumb", kind="sS", reorder_point=s, quantity=big_s)


def order_quantity(
    mean_daily: FloatArray, ordering_cost: float, annual_holding: FloatArray
) -> FloatArray:
    """EOQ from mean daily demand (broadcastable to ``annual_holding``), at least one unit."""
    return np.maximum(eoq(mean_daily * DAYS_PER_YEAR, ordering_cost, annual_holding), 1.0)


def cycle_days(
    policy_type: PolicyType, lot_size: FloatArray, daily_demand: FloatArray, review_period: int
) -> FloatArray:
    """Expected days between orders: ``Q / d`` for (s, Q) and (s, S), ``R`` for (R, S).

    Series without demand (``d = 0``) never reorder: their cycle is infinite.
    """
    if policy_type == "RS":
        return np.full(lot_size.shape, float(review_period))
    cycle: FloatArray = np.divide(
        lot_size, daily_demand, out=np.full(lot_size.shape, np.inf), where=daily_demand > 0
    )
    return cycle


def newsvendor_service_levels(
    stockout_cost: FloatArray, holding_cost_per_day: FloatArray, cycle: FloatArray
) -> FloatArray:
    """Cost-optimal cycle service level per series, limited to :data:`NEWSVENDOR_BOUNDS`.

    Args:
        stockout_cost: Cost per unit of lost sales (currency/unit), shape ``(n,)``.
        holding_cost_per_day: Holding cost (currency/unit/day), shape ``(n,)``.
        cycle: Days between orders from :func:`cycle_days`, shape ``(n,)``.
    """
    level = cycle_service_level(stockout_cost, holding_cost_per_day, cycle)
    return np.clip(level, *NEWSVENDOR_BOUNDS)


def forecast_policy(
    name: str,
    forecast: FloatArray,
    window_id: IntArray,
    bias: FloatArray,
    sigma: FloatArray,
    protection: int,
    service_level: float | FloatArray,
    lot_size: FloatArray,
    policy_type: PolicyType = "sQ",
    lead_time_std: float = 0.0,
) -> Policy:
    """Policy whose reorder level follows a forecast, re-planned at every cut-off.

    Args:
        name: Policy name.
        forecast: Daily forecasts ``(n, T)`` issued at the window cut-offs.
        window_id: Forecast window of each day ``(T,)``.
        bias: Mean cumulative forecast error over the protection period ``(n,)``.
        sigma: Std of the cumulative forecast error over the protection period ``(n,)``.
        protection: Protection period ``P`` in days.
        service_level: Target cycle service level, one value or one per series ``(n,)``.
        lot_size: Order quantity per series ``(n,)`` (e.g. from :func:`order_quantity`).
        policy_type: Replenishment rule (see the module docstring).
        lead_time_std: Std of the supplier lead time in days; widens the safety stock by
            :func:`~demand_engine.optimization.formulas.lead_time_adjusted_sigma`.

    Returns:
        Policy whose level ``forecast over (t, t+P] + bias + z x sigma`` is the reorder point
        (``sQ``, ``sS``) or the order-up-to level (``RS``).
    """
    expected = forward_sum(forecast, protection, window_id)
    spread = lead_time_adjusted_sigma(sigma[:, None], expected / protection, lead_time_std)
    level_z = service_level if isinstance(service_level, float) else service_level[:, None]
    level = expected + (bias[:, None] + safety_stock(spread, level_z))
    q = np.repeat(lot_size[:, None], forecast.shape[1], axis=1)
    if policy_type == "sQ":
        return Policy(name=name, kind="sQ", reorder_point=level, quantity=q)
    if policy_type == "sS":
        return Policy(name=name, kind="sS", reorder_point=level, quantity=level + q)
    return Policy(name=name, kind="sS", reorder_point=level, quantity=level)
