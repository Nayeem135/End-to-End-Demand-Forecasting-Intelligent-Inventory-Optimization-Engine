import numpy as np
import pytest

from demand_engine.optimization import formulas as f


def test_protection_days() -> None:
    assert f.protection_days(7, 1) == 7
    assert f.protection_days(5, 7) == 11
    with pytest.raises(ValueError, match=">= 1"):
        f.protection_days(0, 1)


def test_z_score_textbook_values() -> None:
    assert f.z_score(0.95) == pytest.approx(1.6449, abs=1e-4)
    assert f.z_score(0.5) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="service_level"):
        f.z_score(1.0)


def test_safety_stock_and_rop() -> None:
    ss = f.safety_stock(np.array([10.0, 0.0]), 0.95)
    assert ss == pytest.approx([16.449, 0.0], abs=1e-3)
    assert f.reorder_point(np.array([70.0, 5.0]), ss) == pytest.approx([86.449, 5.0], abs=1e-3)
    with pytest.raises(ValueError, match="non-negative"):
        f.safety_stock(np.array([-1.0]), 0.9)


def test_eoq_textbook_example() -> None:
    # D=1000/yr, K=$10, H=$0.5/unit/yr -> sqrt(2*1000*10/0.5) = 200
    q = f.eoq(np.array([1000.0, 0.0]), 10.0, np.array([0.5, 0.5]))
    assert q == pytest.approx([200.0, 0.0])
    with pytest.raises(ValueError, match="positive"):
        f.eoq(np.array([1.0]), 1.0, np.array([0.0]))
    with pytest.raises(ValueError, match="non-negative"):
        f.eoq(np.array([-1.0]), 1.0, np.array([1.0]))


def test_daily_holding_cost() -> None:
    assert f.daily_holding_cost(np.array([365.0]), 0.2) == pytest.approx([0.2])


def test_critical_ratio() -> None:
    assert f.critical_ratio(9.0, 1.0) == pytest.approx(0.9)
    with pytest.raises(ValueError, match="costs"):
        f.critical_ratio(0.0, 0.0)


def test_z_scores_vectorised() -> None:
    assert f.z_scores(np.array([0.5, 0.95])) == pytest.approx([0.0, 1.6449], abs=1e-4)
    with pytest.raises(ValueError, match="service_level"):
        f.z_scores(np.array([0.9, 1.0]))


def test_safety_stock_with_one_service_level_per_series() -> None:
    # sigma 10 at 50 % -> z = 0 -> no buffer; at 95 % -> 1.6449 * 10
    ss = f.safety_stock(np.array([10.0, 10.0]), np.array([0.5, 0.95]))
    assert ss == pytest.approx([0.0, 16.449], abs=1e-3)


def test_lead_time_adjusted_sigma_hand_example() -> None:
    # forecast-error sigma 3 units; demand 2 units/day x lead-time std 2 days = 4 units
    # -> sqrt(3^2 + 4^2) = 5 units
    out = f.lead_time_adjusted_sigma(np.array([3.0]), np.array([2.0]), 2.0)
    assert out == pytest.approx([5.0])


def test_lead_time_adjusted_sigma_is_exact_without_lead_time_spread() -> None:
    sigma = np.random.default_rng(0).uniform(0, 50, 1000)
    out = f.lead_time_adjusted_sigma(sigma, np.full(1000, 7.3), 0.0)
    assert np.array_equal(out, sigma)  # bit-identical: the headline results must not move
    with pytest.raises(ValueError, match="non-negative"):
        f.lead_time_adjusted_sigma(sigma, sigma, -1.0)


def test_cycle_service_level_hand_examples() -> None:
    # price $3.65, holding 10 %/year -> $0.001 per unit per day; a 50-day cycle -> Co = $0.05;
    # lost sale Cu = $0.95 -> Cu / (Cu + Co) = 0.95 / 1.00 = 0.95
    out = f.cycle_service_level(np.array([0.95]), np.array([0.001]), np.array([50.0]))
    assert out == pytest.approx([0.95])
    # (R, S) with R = 7: price $2, 25 %/year -> h = 2 * 0.25 / 365 = $0.00136986/day,
    # Co = 7h = $0.0095890, Cu = $2 -> 2 / 2.0095890 = 0.995228
    rs = f.cycle_service_level(np.array([2.0]), np.array([2 * 0.25 / 365]), np.array([7.0]))
    assert rs == pytest.approx([0.995228], abs=1e-6)
    # a series that never reorders (infinite cycle) should not be protected at all
    assert f.cycle_service_level(np.array([2.0]), np.array([0.01]), np.array([np.inf])) == [0.0]


def test_cycle_service_level_validation() -> None:
    ones = np.ones(1)
    with pytest.raises(ValueError, match="stockout"):
        f.cycle_service_level(-ones, ones, ones)
    with pytest.raises(ValueError, match="positive"):
        f.cycle_service_level(ones, np.zeros(1), ones)
    with pytest.raises(ValueError, match="positive"):
        f.cycle_service_level(ones, ones, np.zeros(1))
