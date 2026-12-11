import numpy as np
import pandas as pd
import pytest

from demand_engine.optimization.simulator import CostModel, Policy, simulate

COSTS = CostModel(
    holding_per_unit_day=np.array([1.0]), stockout_per_unit=np.array([10.0]), ordering_cost=5.0
)


def _const_policy(kind: str, s: float, q: float, t: int) -> Policy:
    return Policy("p", kind, np.full((1, t), s), np.full((1, t), q))  # type: ignore[arg-type]


def test_hand_traced_sq_run() -> None:
    """L=2, s=3, Q=5, start 5 units, demand 2/day - verified by hand."""
    demand = np.full((1, 5), 2.0)
    out = simulate(
        demand,
        _const_policy("sQ", 3, 5, 5),
        COSTS,
        lead_time=2,
        review_period=1,
        initial_on_hand=np.array([5.0]),
    )
    # day0: oh 5->3, IP 3<=3 -> order 5 (arrives day2); day1: 3->1, IP 6; day2: +5 -> 6 -> 4, IP 4
    # day3: 4->2, IP 2<=3 -> order 5 (arrives day5); day4: 2->0, IP 5
    assert out.on_hand[0].tolist() == [3, 1, 4, 2, 0]
    assert out.orders[0].tolist() == [5, 0, 0, 5, 0]
    assert out.lost.sum() == 0
    row = out.summary.iloc[0]
    assert row["holding_cost"] == 10.0
    assert row["ordering_cost"] == 10.0
    assert row["fill_rate"] == 1.0


def test_lost_sales_when_stock_runs_out() -> None:
    demand = np.array([[4.0, 4.0, 4.0]])
    out = simulate(demand, _const_policy("sQ", -1, 1, 3), COSTS, 1, 1, np.array([6.0]))
    assert out.sold[0].tolist() == [4, 2, 0]
    assert out.lost[0].tolist() == [0, 2, 4]
    assert out.summary.iloc[0]["stockout_cost"] == 60.0
    assert out.summary.iloc[0]["fill_rate"] == pytest.approx(0.5)
    assert out.summary.iloc[0]["stockout_days"] == 2


def test_order_up_to_policy() -> None:
    demand = np.full((1, 3), 3.0)
    out = simulate(demand, _const_policy("sS", 5, 12, 3), COSTS, 1, 1, np.array([7.0]))
    # day0: 7->4, IP 4<=5 -> order 12-4=8
    assert out.orders[0, 0] == 8


def test_multiple_q_lifts_position_above_s() -> None:
    demand = np.zeros((1, 1))
    out = simulate(demand, _const_policy("sQ", 10, 4, 1), COSTS, 1, 1, np.array([0.0]))
    assert out.orders[0, 0] == 12  # 3 x Q so that 0 + 12 > 10


def test_review_period_restricts_ordering_days() -> None:
    demand = np.full((1, 6), 1.0)
    out = simulate(demand, _const_policy("sQ", 100, 1, 6), COSTS, 1, 3, np.array([0.0]))
    assert np.flatnonzero(out.orders[0]).tolist() == [0, 3]


@pytest.mark.parametrize("seed", range(5))
def test_inventory_conservation_invariant(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, t = 20, 40
    demand = rng.poisson(3.0, size=(n, t)).astype(float)
    policy = Policy("p", "sQ", rng.uniform(0, 20, (n, t)), rng.uniform(1, 30, (n, t)))
    costs = CostModel(np.ones(n), np.ones(n), 2.0)
    init = rng.integers(0, 30, n).astype(float)
    out = simulate(demand, policy, costs, lead_time=4, review_period=1, initial_on_hand=init)
    arrived = out.orders[:, : t - 4].sum(axis=1)
    assert out.on_hand[:, -1] == pytest.approx(init + arrived - out.sold.sum(axis=1))
    assert (out.on_hand >= 0).all()
    assert out.sold + out.lost == pytest.approx(demand)
    assert (out.summary[["holding_cost", "ordering_cost", "stockout_cost"]] >= 0).all().all()
    assert out.summary["fill_rate"].between(0, 1).all()


def test_zero_demand_fill_rate_is_one() -> None:
    out = simulate(np.zeros((1, 3)), _const_policy("sQ", 0, 1, 3), COSTS, 1, 1, np.array([0.0]))
    assert out.summary.iloc[0]["fill_rate"] == 1.0


@pytest.mark.parametrize(
    ("kwargs", "msg"),
    [
        ({"lead_time": 0}, ">= 1"),
        ({"initial_on_hand": np.array([1.0, 2.0])}, "initial_on_hand"),
        ({"demand": np.array([1.0, 2.0])}, "2-D"),
        ({"demand": -np.ones((1, 3))}, "non-negative"),
    ],
)
def test_validation(kwargs: dict[str, object], msg: str) -> None:
    args: dict[str, object] = {
        "demand": np.ones((1, 3)),
        "policy": _const_policy("sQ", 1, 1, 3),
        "costs": COSTS,
        "lead_time": 1,
        "review_period": 1,
        "initial_on_hand": np.array([1.0]),
    }
    args.update(kwargs)
    with pytest.raises(ValueError, match=msg):
        simulate(**args)  # type: ignore[arg-type]


def test_policy_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="same shape"):
        simulate(np.ones((1, 4)), _const_policy("sQ", 1, 1, 3), COSTS, 1, 1, np.array([1.0]))


def test_periodic_order_up_to_hand_traced() -> None:
    """(R, S) with R=2, S=10, L=1, start 10 units, demand 3/day - verified by hand."""
    out = simulate(
        np.full((1, 5), 3.0), _const_policy("sS", 10, 10, 5), COSTS, 1, 2, np.array([10.0])
    )
    # d0: 10->7, review: order 10-7=3 (arrives d1); d1: +3 -> 10 -> 7, no review;
    # d2: 7->4, review: order 6 (d3); d3: +6 -> 10 -> 7; d4: 7->4, review: order 6
    assert out.orders[0].tolist() == [3, 0, 6, 0, 6]
    assert out.on_hand[0].tolist() == [7, 7, 4, 7, 4]


def test_random_lead_times_orders_can_cross_hand_traced() -> None:
    """Order-up-to 5, start 5, demand 2/day; the day-0 order takes 3 days, later ones 1 day."""
    lead = np.array([[3, 1, 1, 1]])
    out = simulate(
        np.full((1, 4), 2.0), _const_policy("sS", 5, 5, 4), COSTS, lead, 1, np.array([5.0])
    )
    # d0: 5->3, IP 3 -> order 2 (arrives d3); d1: 3->1, IP 3 -> order 2 (arrives d2)
    # d2: +2 (day-1 order overtakes the day-0 order) -> 3 -> 1, IP 3 -> order 2 (arrives d3)
    # d3: +2 +2 -> 5 -> 3, IP 3 -> order 2 (arrives d4, after the horizon)
    assert out.orders[0].tolist() == [2, 2, 2, 2]
    assert out.on_hand[0].tolist() == [3, 1, 1, 3]
    assert out.inventory_position[0].tolist() == [5, 5, 5, 5]


def test_constant_lead_time_array_matches_scalar() -> None:
    rng = np.random.default_rng(3)
    demand = rng.poisson(2.0, size=(5, 30)).astype(float)
    policy = Policy("p", "sQ", np.full((5, 30), 6.0), np.full((5, 30), 9.0))
    costs = CostModel(np.ones(5), np.ones(5), 1.0)
    a = simulate(demand, policy, costs, 4, 1, np.full(5, 8.0))
    b = simulate(demand, policy, costs, np.full((5, 30), 4), 1, np.full(5, 8.0))
    pd.testing.assert_frame_equal(a.summary, b.summary)
    assert np.array_equal(a.on_hand, b.on_hand)


@pytest.mark.parametrize("seed", range(3))
def test_conservation_with_random_lead_times(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, t = 15, 30
    demand = rng.poisson(3.0, size=(n, t)).astype(float)
    lead = rng.integers(1, 9, size=(n, t))
    policy = Policy("p", "sQ", rng.uniform(0, 20, (n, t)), rng.uniform(1, 30, (n, t)))
    init = rng.integers(0, 30, n).astype(float)
    out = simulate(demand, policy, CostModel(np.ones(n), np.ones(n), 2.0), lead, 1, init)
    arrived = (out.orders * (np.arange(t) + lead < t)).sum(axis=1)  # orders due within horizon
    assert out.on_hand[:, -1] == pytest.approx(init + arrived - out.sold.sum(axis=1))
    assert out.sold + out.lost == pytest.approx(demand)


@pytest.mark.parametrize(
    ("lead", "msg"),
    [
        (np.ones((1, 2), dtype="int64"), "same shape"),
        (np.ones((1, 3)), "whole days"),
        (np.array([[1, 0, 1]]), ">= 1"),
    ],
)
def test_lead_time_array_validation(lead: np.ndarray, msg: str) -> None:
    with pytest.raises(ValueError, match=msg):
        simulate(np.ones((1, 3)), _const_policy("sQ", 1, 1, 3), COSTS, lead, 1, np.array([1.0]))
