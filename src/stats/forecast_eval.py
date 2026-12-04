"""QLIKE loss, Diebold–Mariano test and block bootstrap of the mean (PREREG-003 §5).

Implements ``docs/prereg/003_vol1_volatility.md`` §5 (VOL-PRE-08, VOL-PRE-09).

QLIKE::

    L(RV, h) = RV/h − ln(RV/h) − 1 ≥ 0,   with equality iff h = RV.

``∂E[L | F_t]/∂h = −E[RV | F_t]/h² + 1/h = 0`` gives ``h* = E[RV | F_t]``, so
the loss rewards the conditional mean, and it ranks forecasts consistently
when RV is a noisy but unbiased proxy (Patton, 2011).

Diebold–Mariano, on the scored differentials ``d_t = L(RV_t, ĥ¹_t) −
L(RV_t, ĥ²_t)`` in time order (``d̄ < 0`` favours HAR)::

    γ̂_j = (1/T) Σ_{t=j}^{T−1} (d_t − d̄)(d_{t−j} − d̄)
    Ω̂   = γ̂_0 + 2 Σ_{j=1}^{L} (1 − j/(L+1)) γ̂_j          (Newey–West, Bartlett)
    DM  = d̄ / √(Ω̂/T),   p = 2(1 − Φ(|DM|)),   L = 30
    Δ_min = 2.8 · √(Ω̂/T)                                (80 % power at 5 %)

The circular moving-block bootstrap of ``d̄`` is a cross-check that decides
nothing: block length 30, 10,000 replications, seed 20261021.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.stats import norm

NW_LAG: int = 30
"""Newey–West lag ``L``, the longest HAR feature lookback (PREREG-003 §5)."""

DETECTION_MULTIPLIER: float = 2.8
"""``z_{0.975} + z_{0.80} ≈ 1.96 + 0.84``: 80 % power at 5 %, two-sided (§5)."""

BOOTSTRAP_BLOCK: int = 30
"""Block length of the circular moving-block bootstrap (§5)."""

BOOTSTRAP_REPS: int = 10_000
"""Bootstrap replications (§5)."""

BOOTSTRAP_SEED: int = 20261021
"""Bootstrap seed (§5)."""

BOOTSTRAP_PERCENTILES: tuple[float, float] = (2.5, 97.5)
"""Percentiles of the replicated means reported with the bootstrap."""

QLIKE_LOG1P_BAND: float = 0.5
"""``|RV/h − 1|`` below which QLIKE is evaluated as ``u − log1p(u)``."""


@dataclass(frozen=True)
class DMResult:
    """Diebold–Mariano test of ``E[d_t] = 0`` (PREREG-003 §5, H1).

    Attributes:
        dbar: ``d̄``, the mean differential.
        omega: ``Ω̂``, the Newey–West long-run variance of ``d_t``.
        T: Number of differentials.
        stat: ``DM = d̄ / √(Ω̂/T)``.
        pvalue: Two-sided p-value against N(0, 1).
        delta_min: Detection limit ``2.8 · √(Ω̂/T)``.
    """

    dbar: float
    omega: float
    T: int
    stat: float
    pvalue: float
    delta_min: float


@dataclass(frozen=True)
class BootstrapResult:
    """Circular moving-block bootstrap of ``d̄`` (PREREG-003 §5 cross-check).

    Attributes:
        means: The replicated means ``d̄*_b``, in draw order.
        pvalue: ``(1 + #{|d̄*_b − d̄| ≥ |d̄|}) / (1 + reps)``.
        lower: 2.5 % percentile of the replicated means.
        upper: 97.5 % percentile of the replicated means.
    """

    means: tuple[float, ...] = field(repr=False)
    pvalue: float
    lower: float
    upper: float


def _finite_1d(values: npt.ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(values, dtype="float64")
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def qlike(rv: npt.ArrayLike, h: npt.ArrayLike) -> np.ndarray:
    """QLIKE loss ``RV/h − ln(RV/h) − 1``, elementwise (PREREG-003 §5, VOL-PRE-08).

    Near ``RV = h`` (``|RV/h − 1| < 0.5``) it is evaluated as
    ``u − log1p(u)`` with ``u = (RV − h)/h``: the same function, written so
    that it keeps its precision and its sign there. Elsewhere the direct
    formula is exact enough and stays finite for extreme ratios.

    Args:
        rv: Realized variances.
        h: Forecasts of the same shape.

    Returns:
        The loss for every element, ≥ 0 and 0 where ``h == RV``.

    Raises:
        ValueError: If the shapes differ, or any element of either input is
            not positive and finite.
    """
    rv_arr = np.asarray(rv, dtype="float64")
    h_arr = np.asarray(h, dtype="float64")
    if rv_arr.shape != h_arr.shape:
        raise ValueError(f"shape mismatch: rv {rv_arr.shape}, h {h_arr.shape}")
    for array in (rv_arr, h_arr):
        if not (np.isfinite(array) & (array > 0.0)).all():
            raise ValueError("rv and h must be positive and finite")
    ratio = rv_arr / h_arr
    loss: np.ndarray = ratio - np.log(ratio) - 1.0
    near = np.abs(ratio - 1.0) < QLIKE_LOG1P_BAND
    u = (rv_arr[near] - h_arr[near]) / h_arr[near]
    loss[near] = u - np.log1p(u)
    return loss


def dm_test(d: npt.ArrayLike, lag: int = NW_LAG) -> DMResult:
    """Diebold–Mariano test with a Newey–West long-run variance (PREREG-003 §5, H1).

    Args:
        d: Loss differentials ``d_t`` in time order.
        lag: Bartlett lag ``L``.

    Returns:
        :class:`DMResult`.

    Raises:
        ValueError: If ``lag`` is negative, or ``d`` is not one-dimensional
            and finite, is not longer than ``lag``, is constant, or has a
            long-run variance that rounds to a non-positive value.
    """
    if lag < 0:
        raise ValueError(f"lag must be non-negative, got {lag}")
    x = _finite_1d(d, "d")
    n = x.size
    if n <= lag:
        raise ValueError(f"d must be longer than the lag: T = {n}, L = {lag}")
    if np.ptp(x) == 0.0:
        raise ValueError("d is constant, so DM is undefined")
    dbar = float(np.mean(x))
    e = x - dbar
    omega = float(e @ e) / n
    for j in range(1, lag + 1):
        gamma_j = float(e[j:] @ e[:-j]) / n
        omega += 2.0 * (1.0 - j / (lag + 1)) * gamma_j
    if not omega > 0.0:
        raise ValueError(f"the long-run variance is not positive: {omega}")
    se = math.sqrt(omega / n)
    stat = dbar / se
    return DMResult(
        dbar=dbar,
        omega=omega,
        T=n,
        stat=stat,
        pvalue=float(2.0 * norm.sf(abs(stat))),
        delta_min=DETECTION_MULTIPLIER * se,
    )


def block_bootstrap_mean(
    d: npt.ArrayLike,
    block: int = BOOTSTRAP_BLOCK,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> BootstrapResult:
    """Circular moving-block bootstrap of the mean of ``d`` (PREREG-003 §5).

    Each replicate joins ``⌈T/block⌉`` blocks of ``block`` consecutive values,
    each starting at a uniform position and wrapping past the end of ``d``,
    and keeps the first ``T`` values. Its mean is computed from prefix sums of
    ``d`` extended circularly, which equals the mean of that resample.

    Args:
        d: Loss differentials ``d_t`` in time order.
        block: Block length.
        reps: Number of replications.
        seed: Seed of ``numpy.random.default_rng``.

    Returns:
        :class:`BootstrapResult`.

    Raises:
        ValueError: If ``d`` is empty, not one-dimensional or not finite, or
            ``block`` or ``reps`` is below 1.
    """
    x = _finite_1d(d, "d")
    if x.size == 0:
        raise ValueError("d is empty")
    if block < 1:
        raise ValueError(f"block must be at least 1, got {block}")
    if reps < 1:
        raise ValueError(f"reps must be at least 1, got {reps}")
    n = x.size
    n_blocks = -(-n // block)
    tail = n - (n_blocks - 1) * block  # length kept from the last block

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(reps, n_blocks))
    prefix = np.concatenate(([0.0], np.cumsum(np.resize(x, n + block))))
    full = prefix[starts[:, :-1] + block] - prefix[starts[:, :-1]]
    last = prefix[starts[:, -1] + tail] - prefix[starts[:, -1]]
    means = (full.sum(axis=1) + last) / n

    dbar = float(np.mean(x))
    exceed = int(np.sum(np.abs(means - dbar) >= abs(dbar)))
    lower, upper = np.percentile(means, BOOTSTRAP_PERCENTILES)
    return BootstrapResult(
        means=tuple(float(m) for m in means),
        pvalue=(1 + exceed) / (1 + reps),
        lower=float(lower),
        upper=float(upper),
    )
