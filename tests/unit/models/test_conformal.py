import numpy as np
import pytest

from demand_engine.models.conformal import conformal_shift, interval_scale


def test_interval_scale_is_never_zero() -> None:
    out = interval_scale(np.array([0.0, 2.0, 3.0]), np.array([0.0, 5.0, 1.0]))
    assert out.tolist() == [1.0, 4.0, 1.0]


@pytest.mark.parametrize("tau", [0.1, 0.5, 0.9])
def test_shift_restores_nominal_coverage_on_new_data(tau: float) -> None:
    """Badly biased quantiles reach their nominal level on data not used for calibration."""
    rng = np.random.default_rng(0)
    y, new = rng.normal(10, 2, 20_000), rng.normal(10, 2, 20_000)
    q, scale = np.full(y.size, 5.0), np.full(y.size, 3.0)
    d = conformal_shift(y, q, scale, tau)
    assert np.mean(new <= q) < 0.05
    assert np.mean(new <= q + d * scale) == pytest.approx(tau, abs=0.015)


def test_calibrated_quantile_is_left_alone() -> None:
    y = np.arange(1.0, 1001.0)
    d = conformal_shift(y, np.full(1000, 900.0), np.ones(1000), 0.9)
    assert d == pytest.approx(0.0, abs=1.0)


def test_validation() -> None:
    with pytest.raises(ValueError, match="empty"):
        conformal_shift(np.array([]), np.array([]), np.array([]), 0.9)
    with pytest.raises(ValueError, match="tau"):
        conformal_shift(np.ones(2), np.ones(2), np.ones(2), 1.0)
