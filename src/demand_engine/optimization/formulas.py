"""Classical inventory formulas as small, pure, vectorised functions.

Units: demand in units/day, costs in currency. ``protection_days`` is the period
the inventory position must cover after an order decision: ``L + R - 1`` for a
lead time of ``L`` days and a review period of ``R`` days, given that an order
placed at the end of day ``t`` arrives at the start of day ``t + L``.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from demand_engine.types import FloatArray

DAYS_PER_YEAR = 365.0


def protection_days(lead_time: int, review_period: int) -> int:
    """Days of demand the inventory position must cover: ``L + R - 1``."""
    if lead_time < 1 or review_period < 1:
        raise ValueError("lead_time and review_period must be >= 1 day")
    return lead_time + review_period - 1


def z_score(service_level: float) -> float:
    """Standard-normal quantile for a target cycle service level (e.g. 0.95 -> 1.645)."""
    if not 0.0 < service_level < 1.0:
        raise ValueError("service_level must be in (0, 1)")
    return float(norm.ppf(service_level))


def z_scores(service_level: FloatArray) -> FloatArray:
    """Vectorised :func:`z_score`: one standard-normal quantile per service level."""
    level = np.asarray(service_level, dtype="float64")
    if np.any((level <= 0.0) | (level >= 1.0)):
        raise ValueError("service_level must be in (0, 1)")
    return np.asarray(norm.ppf(level), dtype="float64")


def safety_stock(sigma_protection: FloatArray, service_level: float | FloatArray) -> FloatArray:
    """Safety stock ``z * sigma`` (``sigma``: forecast-error spread over the protection period).

    Args:
        sigma_protection: Spread of demand over the protection period (units).
        service_level: One target cycle service level, or one per element (broadcast
            against ``sigma_protection``).
    """
    if np.any(sigma_protection < 0):
        raise ValueError("sigma must be non-negative")
    if isinstance(service_level, float):
        return z_score(service_level) * sigma_protection
    return z_scores(service_level) * sigma_protection


def lead_time_adjusted_sigma(
    sigma_demand: FloatArray, daily_demand: FloatArray, lead_time_std: float
) -> FloatArray:
    """Spread of protection-period demand when the supplier lead time is uncertain.

    ``sqrt(sigma^2 + (d * sigma_L)^2)``: the forecast-error spread over the planned
    protection period (units) combined with the demand of the days an order arrives late
    or early, i.e. daily demand ``d`` (units/day) times the lead-time standard deviation
    ``sigma_L`` (days). Assumes the two sources are independent. With ``sigma_L = 0`` the
    result equals ``sigma`` exactly.
    """
    if lead_time_std < 0 or np.any(sigma_demand < 0) or np.any(daily_demand < 0):
        raise ValueError("sigma, daily demand and lead-time std must be non-negative")
    return np.asarray(np.hypot(sigma_demand, daily_demand * lead_time_std), dtype="float64")


def reorder_point(expected_demand: FloatArray, safety: FloatArray) -> FloatArray:
    """Reorder point = expected demand over the protection period + safety stock."""
    return expected_demand + safety


def eoq(
    annual_demand: FloatArray, ordering_cost: float, annual_holding_cost: FloatArray
) -> FloatArray:
    """Economic order quantity ``sqrt(2 D K / H)`` (0 when there is no demand).

    Args:
        annual_demand: Expected demand per year (units).
        ordering_cost: Fixed cost per order.
        annual_holding_cost: Cost of holding one unit for a year.
    """
    if np.any(annual_holding_cost <= 0):
        raise ValueError("annual holding cost must be positive")
    if ordering_cost < 0 or np.any(annual_demand < 0):
        raise ValueError("ordering cost and demand must be non-negative")
    return np.sqrt(2.0 * annual_demand * ordering_cost / annual_holding_cost)


def daily_holding_cost(price: FloatArray, annual_rate: float) -> FloatArray:
    """Cost of holding one unit for one day: ``price * rate / 365``."""
    return price * annual_rate / DAYS_PER_YEAR


def critical_ratio(underage_cost: float, overage_cost: float) -> float:
    """Newsvendor optimal service level ``Cu / (Cu + Co)``."""
    if underage_cost < 0 or overage_cost < 0 or underage_cost + overage_cost == 0:
        raise ValueError("costs must be non-negative and not both zero")
    return underage_cost / (underage_cost + overage_cost)


def cycle_service_level(
    stockout_cost: FloatArray, holding_cost_per_day: FloatArray, cycle_days: FloatArray
) -> FloatArray:
    """Newsvendor (cost-optimal) cycle service level for a lost-sales replenishment policy.

    Each order must protect against running out before the next order arrives. A unit
    short costs ``Cu = stockout_cost``; a unit too many is carried for one more order
    cycle, costing ``Co = holding_cost_per_day * cycle_days``. The probability of not
    running out that minimises the expected cost is the critical ratio ``Cu / (Cu + Co)``
    (Silver, Pyke & Peterson: cycle = ``Q / D`` for (s, Q), ``R`` for (R, S)).

    Args:
        stockout_cost: Cost per unit of lost sales (currency/unit).
        holding_cost_per_day: Cost of holding one unit for one day (currency/unit/day), > 0.
        cycle_days: Expected days between orders, > 0; ``inf`` (no demand) gives 0.
    """
    if np.any(stockout_cost < 0):
        raise ValueError("stockout cost must be non-negative")
    if np.any(holding_cost_per_day <= 0) or np.any(cycle_days <= 0):
        raise ValueError("holding cost per day and cycle length must be positive")
    overage = holding_cost_per_day * cycle_days
    return np.asarray(stockout_cost / (stockout_cost + overage), dtype="float64")
