"""log-HAR-RV one-step forecast, numpy only (PREREG-003 §3 M1, VOL-PRE-04).

The forecast of :func:`src.models.har.forecast_har` at one origin ``t``::

    x_t      = (1, ln RV_t^{(1)}, ln RV_t^{(7)}, ln RV_t^{(30)})
    RV_t^{(k)} = (1/k) Σ_{i=0}^{k−1} RV_{t−i}
    ĥ¹_{t+1} = exp(x_t' β̂ + s²/2)

``RV_t^{(k)}`` is the log of the mean, not the mean of the logs, and the
``s²/2`` term makes the forecast the conditional mean under log-normal errors,
which QLIKE rewards (§5). The features use days ``t − 29 … t`` only, so the
forecast does not depend on how much earlier history a request carries.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

HAR_WINDOWS: tuple[int, int, int] = (1, 7, 30)
"""Daily, weekly and monthly calendar windows (PREREG-003 §3, VOL-PRE-04)."""


@dataclass(frozen=True)
class HarParams:
    """Frozen log-HAR parameters (PREREG-003 §3 M1).

    Attributes:
        beta: ``(β₀, β_1, …)``, intercept first, then one slope per window.
        s2: Residual variance ``s²`` of the fit.
        windows: The feature windows, in days, strictly increasing.
    """

    beta: tuple[float, ...]
    s2: float
    windows: tuple[int, ...] = HAR_WINDOWS


def har_forecast(params: HarParams, rv: np.ndarray) -> float:
    """``ĥ¹_{t+1} = exp(x_t' β̂ + s²/2)`` at the origin ``t`` that ends ``rv`` (§3 M1).

    The linear index is accumulated term by term from 0, as ``forecast_har``
    accumulates it column by column, and each mean is taken over the same
    contiguous days. On the tested data both agree to the bit; the tests
    require rtol 1e-12.

    Args:
        params: The frozen parameters.
        rv: ``RV`` of consecutive complete days ending at ``t``; at least
            ``max(params.windows)`` of them, of which the last that many are used.

    Returns:
        The forecast of ``RV_{t+1}``, in decimal² of the daily log return.

    Raises:
        ValueError: If the windows or coefficients are malformed, or ``rv`` is
            too short or holds a value that is not positive and finite.
    """
    windows = params.windows
    if not windows or windows[0] < 1 or any(b <= a for a, b in pairwise(windows)):
        raise ValueError(f"windows must be strictly increasing day counts: {windows}")
    if len(params.beta) != len(windows) + 1:
        raise ValueError(
            f"{len(params.beta)} coefficients for {len(windows) + 1} features"
        )
    values = np.asarray(rv, dtype="float64")
    longest = windows[-1]
    if values.ndim != 1 or values.size < longest:
        raise ValueError(f"need the last {longest} days of RV, got {values.size}")
    tail = values[-longest:]
    if not (np.isfinite(tail) & (tail > 0.0)).all():
        raise ValueError("RV must be positive and finite on every feature day")

    features = [1.0] + [float(np.log(np.mean(tail[-k:]))) for k in windows]
    linear = 0.0
    for coefficient, feature in zip(params.beta, features, strict=True):
        linear = linear + coefficient * feature
    return float(np.exp(linear + params.s2 / 2.0))
