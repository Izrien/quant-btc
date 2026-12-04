"""GARCH(1,1) filter and one-step forecast, numpy only (PREREG-003 §3 M2, VOL-PRE-06).

The forecast of :func:`src.models.garch_t.forecast_garch_t` for one run of
consecutive complete days with returns ``r_0 … r_{L−1}``::

    σ²_0 := σ²₀ = (1/B) Σ_{n<B} r_n²,         B = 104
    σ²_n  = ω + α r²_{n−1} + β σ²_{n−1},       n ≥ 1
    ĥ²    = σ²_{L|L−1} = ω + α r²_{L−1} + β σ²_{L−1},   L ≥ B

``∂ĥ² / ∂σ²₀ = β^L`` exactly. A run that starts later than research's run
(a request window) therefore moves the forecast by exactly
``β^L (σ²₀′ − σ²_research,s)``: the GARCH parity identity of ADR-014. ν does
not enter the one-step variance forecast.

Every operation runs in the order of ``src.models.garch_t``: the filter is
``σ²_n = (ω + α r²_{n−1}) + β σ²_{n−1}``, the order ``scipy.signal.lfilter``
uses. On the tested data both agree to the bit; ``tests/test_vol1_core.py``
requires rtol 1e-12.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BURN_IN: int = 104
"""``B``: burn-in days at the start of every run (PREREG-003 §3, VOL-PRE-06)."""


@dataclass(frozen=True)
class GarchParams:
    """Frozen GARCH(1,1)-t parameters (PREREG-003 §3 M2), decimal units.

    Attributes:
        omega: ω, in decimal².
        alpha: α.
        beta: β.
        nu: ν, the Student-t degrees of freedom; recorded, not used by the
            one-step forecast.
    """

    omega: float
    alpha: float
    beta: float
    nu: float


def _run_returns(r_run: np.ndarray) -> np.ndarray:
    values = np.asarray(r_run, dtype="float64")
    if values.ndim != 1:
        raise ValueError("r_run must be one-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("a run's returns must be finite")
    return values


def initial_variance(r_run: np.ndarray) -> float:
    """``σ²₀``: the mean ``r²`` over a run's first ``B`` days (VOL-PRE-06).

    Args:
        r_run: Returns of one run, at least ``B`` of them.

    Returns:
        ``σ²₀``, in the squared units of ``r_run``.

    Raises:
        ValueError: If the run is shorter than ``B`` or not finite.
    """
    values = _run_returns(r_run)
    if values.size < BURN_IN:
        raise ValueError(f"a run needs at least {BURN_IN} days, got {values.size}")
    return float(np.mean(values[:BURN_IN] ** 2))


def garch_filter(
    r_run: np.ndarray, omega: float, alpha: float, beta: float, sigma2_0: float
) -> np.ndarray:
    """Conditional variances of one run from its initial value (§3 M2).

    ``σ²_0 = σ²₀`` and ``σ²_n = (ω + α r²_{n−1}) + β σ²_{n−1}``, so ``σ²_n``
    uses ``r_0 … r_{n−1}`` only and ``σ²₀`` enters it with weight ``βⁿ``.

    Args:
        r_run: Returns of one run, ``r_0 … r_{N−1}``.
        omega: ω, in the squared units of ``r_run``.
        alpha: α.
        beta: β.
        sigma2_0: ``σ²₀``, in the squared units of ``r_run``.

    Returns:
        ``σ²_0 … σ²_{N−1}``.

    Raises:
        ValueError: If ``r_run`` is not one-dimensional or not finite.
    """
    values = _run_returns(r_run)
    path = np.empty(values.size, dtype="float64")
    if values.size == 0:
        return path
    drive = omega + alpha * values[:-1] ** 2
    state = float(sigma2_0)
    path[0] = state
    for n in range(1, values.size):
        state = float(drive[n - 1]) + beta * state
        path[n] = state
    return path


def garch_forecast(params: GarchParams, r_run: np.ndarray) -> float:
    """``σ²_{L|L−1} = ω + α r²_{L−1} + β σ²_{L−1}`` for one run of ``L ≥ B`` days (§3 M2).

    The recursion starts at the run's own ``σ²₀`` and runs with the frozen
    θ̂ through the last day.

    Args:
        params: The frozen parameters, in decimal units.
        r_run: Returns of one run of consecutive complete days, ending at the
            origin ``t``.

    Returns:
        The forecast of ``RV_{t+1}``, in decimal².

    Raises:
        ValueError: If the run is shorter than ``B`` or not finite.
    """
    values = _run_returns(r_run)
    sigma2_0 = initial_variance(values)
    path = garch_filter(values, params.omega, params.alpha, params.beta, sigma2_0)
    return float(params.omega + params.alpha * values[-1] ** 2 + params.beta * path[-1])
