"""Human-readable inventory report (Markdown): policies, replenishment rules, Monte Carlo."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import pandas as pd

from demand_engine.config import InventorySettings
from demand_engine.optimization.montecarlo import paired_saving, summarize_replications
from demand_engine.types import cell

POLICY_LABELS = {
    "rule_of_thumb": "Rule of thumb (min/max)",
    "ma_safety_stock": "Moving average + safety stock",
    "forecast_driven": "Forecast-driven (ML)",
}
OPTIMISED = ("ma_safety_stock", "forecast_driven")


def money(value: float) -> str:
    """Currency, whole units with thousands separators (e.g. ``$64,524``)."""
    return f"${value:,.0f}"


def percent(value: float) -> str:
    """A fraction as a percentage with one decimal (e.g. ``0.986`` -> ``98.6 %``)."""
    return f"{100 * value:.1f} %"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> str:
    """Markdown table; the first ``left`` columns are left-aligned, the rest right-aligned."""
    align = ["---" if i < left else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _label(policy: str) -> str:
    return POLICY_LABELS.get(policy, policy)


def _portfolio_section(portfolio: pd.DataFrame) -> str:
    header = [
        "Policy", "Total cost", "Holding", "Ordering", "Stockout", "Fill rate",
        "Stockout days / series", "Avg inventory value", "Orders", "Saving vs rule",
    ]  # fmt: skip
    rows = [
        [
            _label(r["policy"]),
            money(r["total_cost"]),
            money(r["holding_cost"]),
            money(r["ordering_cost"]),
            money(r["stockout_cost"]),
            percent(r["fill_rate"]),
            f"{r['avg_stockout_days']:.2f}",
            money(r["avg_inventory_value"]),
            f"{int(r['n_orders']):,}",
            f"{r['savings_vs_baseline_pct']:.1f} %",
        ]
        for r in portfolio.to_dict("records")
    ]
    return _table(header, rows)


def _comparison_section(comparison: pd.DataFrame) -> str:
    header = [
        "Replenishment rule", "Policy", "Total cost", "Fill rate",
        "Stockout days / series", "Avg inventory value", "Orders", "ML saving vs MA",
    ]  # fmt: skip
    rows = []
    for variant, part in comparison.groupby("variant", sort=False):
        p = part.set_index("policy")
        ma_cost = cell(p, "ma_safety_stock", "total_cost")
        for policy in OPTIMISED:
            cost = cell(p, policy, "total_cost")
            saving = ""
            if policy == "forecast_driven" and ma_cost > 0:
                saving = f"{100 * (ma_cost - cost) / ma_cost:.2f} %"
            rows.append(
                [
                    str(variant),
                    _label(policy),
                    money(cost),
                    percent(cell(p, policy, "fill_rate")),
                    f"{cell(p, policy, 'avg_stockout_days'):.2f}",
                    money(cell(p, policy, "avg_inventory_value")),
                    f"{int(cell(p, policy, 'n_orders')):,}",
                    saving,
                ]
            )
    return _table(header, rows, left=2)


def _interval(row: pd.Series, kpi: str, fmt: Callable[[float], str]) -> str:
    return f"{fmt(row[f'{kpi}_mean'])} ({fmt(row[f'{kpi}_lo'])} to {fmt(row[f'{kpi}_hi'])})"


def _monte_carlo_section(replications: pd.DataFrame) -> str:
    summary = summarize_replications(replications)
    header = ["Policy", "Total cost", "Fill rate", "Stockout days / series",
              "Avg inventory value"]  # fmt: skip
    rows = [
        [
            _label(str(r["policy"])),
            _interval(r, "total_cost", money),
            _interval(r, "fill_rate", percent),
            _interval(r, "avg_stockout_days", lambda v: f"{v:.2f}"),
            _interval(r, "avg_inventory_value", money),
        ]
        for _, r in summary.iterrows()
    ]
    saving = paired_saving(replications)
    return "\n".join(
        [
            _table(header, rows),
            "",
            f"Forecast-driven vs moving average, same lead times: saving {saving['mean']:.2f} % "
            f"on average (90 % of replications between {saving['lo']:.2f} % and "
            f"{saving['hi']:.2f} %); cheaper in {100 * saving['share_cheaper']:.0f} % of "
            "replications.",
        ]
    )


def _tradeoff_section(sensitivity: pd.DataFrame) -> str:
    header = ["Target service level", "MA cost", "ML cost", "MA fill rate", "ML fill rate"]
    rows = []
    for _, part in sensitivity.groupby("service_level", sort=True):
        p = part.set_index("policy")
        rows.append(
            [
                percent(cell(p, "forecast_driven", "service_level")),
                money(cell(p, "ma_safety_stock", "total_cost")),
                money(cell(p, "forecast_driven", "total_cost")),
                percent(cell(p, "ma_safety_stock", "fill_rate")),
                percent(cell(p, "forecast_driven", "fill_rate")),
            ]
        )
    return _table(header, rows)


def inventory_report(
    params: InventorySettings,
    portfolio: pd.DataFrame,
    comparison: pd.DataFrame,
    monte_carlo: pd.DataFrame,
    lead_time_std: float,
    sensitivity: pd.DataFrame,
) -> str:
    """Markdown report of the inventory simulation on the held-out test period.

    Args:
        params: Inventory parameters of the headline simulation.
        portfolio: Headline portfolio KPIs per policy.
        comparison: Output of :func:`~demand_engine.optimization.scenario.compare_variants`.
        monte_carlo: Replications of :func:`~demand_engine.optimization.montecarlo.run_monte_carlo`.
        lead_time_std: Lead-time standard deviation of the Monte Carlo study (days).
        sensitivity: Cost / service-level sweep (``service_level`` column).
    """
    level = (
        f"{params.service_level:.0%} target"
        if params.service_level_method == "target"
        else "newsvendor (per series)"
    )
    n_reps = int(monte_carlo["replication"].nunique())
    parts = [
        "# Inventory simulation report",
        "",
        f"Actual test-period demand replayed day by day. Lead time {params.lead_time_days} days, "
        f"review every {params.review_period_days} day(s), service level {level}, holding "
        f"{params.holding_cost_rate:.0%} of price per year, {money(params.ordering_cost)} per "
        f"order, lost sale = {params.stockout_cost_multiplier:g} x price. Stockout days / series "
        "is the average number of days on which a series lost sales.",
        "",
        "## Policies at the configured parameters",
        "",
        _portfolio_section(portfolio),
        "",
        "## Replenishment rules and service-level methods",
        "",
        "Both optimised policies use the same rule, lot sizes and costs; only the forecast "
        "differs. The newsvendor row sets each series' service level to Cu / (Cu + Co): lost-sale "
        "cost vs. holding a unit for one order cycle.",
        "",
        _comparison_section(comparison),
        "",
        f"## Monte Carlo: random supplier lead times ({n_reps} replications)",
        "",
        f"Lead time ~ N({params.lead_time_days}, {lead_time_std:g}) days, rounded, at least 1 "
        "day; within a replication every policy faces the same lead times. The optimised "
        "policies widen their safety stock for the lead-time spread. Mean (5th to 95th "
        "percentile) across replications:",
        "",
        _monte_carlo_section(monte_carlo),
        "",
        "## Cost / service-level trade-off",
        "",
        _tradeoff_section(sensitivity),
    ]
    return "\n".join(parts) + "\n"
