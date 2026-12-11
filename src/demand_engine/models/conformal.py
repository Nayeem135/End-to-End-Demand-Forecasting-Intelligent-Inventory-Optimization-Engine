"""Split-conformal calibration of quantile forecasts.

A quantile model can be systematically too low or too high on new data. We measure this on
a held-out calibration window and shift each quantile so that the share of actuals at or
below it matches its nominal level. Every quantile is calibrated on its own (not as a
symmetric interval) because safety stock depends on the *upper* quantile only.

Shifts are expressed relative to the interval width, so a correction learned mostly from
fast-moving items stays proportionate for slow ones.
"""

from __future__ import annotations

import math

import numpy as np

from demand_engine.types import FloatArray


def interval_scale(lo: FloatArray, hi: FloatArray) -> FloatArray:
    """Per-row scale of a shift, in units: interval width plus one unit (never zero)."""
    return np.asarray(1.0 + np.maximum(hi - lo, 0.0), dtype="float64")


def conformal_shift(y: FloatArray, q: FloatArray, scale: FloatArray, tau: float) -> float:
    """Shift ``d`` such that ``y <= q + d * scale`` holds for a share ``tau`` of the rows.

    Args:
        y: Actual demand in the calibration window (units/day).
        q: Forecast of the ``tau`` quantile for the same rows.
        scale: Output of :func:`interval_scale`.
        tau: Nominal quantile level in (0, 1).

    Raises:
        ValueError: If the calibration window is empty or ``tau`` is out of range.
    """
    if y.size == 0:
        raise ValueError("cannot calibrate on an empty window")
    if not 0.0 < tau < 1.0:
        raise ValueError("tau must be between 0 and 1")
    level = min(1.0, math.ceil((y.size + 1) * tau) / y.size)  # finite-sample correction
    return float(np.quantile((y - q) / scale, level, method="inverted_cdf"))
