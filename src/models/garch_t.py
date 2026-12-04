"""GARCH(1,1)-t: runs, burn-in, variance filter, QMLE and forecast (PREREG-003 §3 M2).

Implements M2 of ``docs/prereg/003_vol1_volatility.md`` §3 (VOL-PRE-05,
VOL-PRE-06)::

    r_t = σ_t z_t,   z_t ~ standardized t(ν),   σ²_t = ω + α r²_{t−1} + β σ²_{t−1}

with zero mean and arch's constraints ω > 0, α, β ≥ 0, α + β ≤ 1,
ν ∈ [2.05, 500]. Boundary fits (α̂ + β̂ ≥ 1 − 10⁻⁶) are kept and flagged.

Runs and burn-in (VOL-PRE-06)
-----------------------------
A run is a maximal block of consecutive complete days. Within a run with
returns ``r_0 … r_{N−1}``::

    σ²_0 := σ²₀ = (1/B) Σ_{n<B} r_n²,     B = 104
    σ²_n  = ω + α r²_{n−1} + β σ²_{n−1},   n ≥ 1

so ``∂σ²_n / ∂σ²₀ = βⁿ`` exactly, as §3 states, and ``0.95^B ≤ 0.005``.
Days ``0 … B−1`` are burn-in: they add no likelihood term and are never a
forecast target. A run with ``N ≤ B`` contributes nothing to the likelihood.
Inside a burn-in, ``σ²_n`` depends on ``σ²₀`` and so on later burn-in days;
that is why no burn-in value is ever scored or returned as a forecast.

Estimation
----------
The QMLE maximises ``Σ_runs Σ_{n≥B} ℓ_n(θ)`` over one shared
``θ = (ω, α, β, ν)``, where ``ℓ_n`` is arch's standardized Student-t log
density. ``arch`` runs its variance recursion only over the sample it fits,
so it cannot run the recursion through the burn-in while leaving those days
out of the likelihood; the likelihood is therefore maximised here with scipy
SLSQP, using arch's density, bounds and constraint.

At block sizes the likelihood has several local maxima, so the maximiser
runs from 49 pre-registered starts (PREREG-003 Amendment A1): arch's own fit
of the longest run, then the grid α ∈ {0.02, 0.05, 0.10, 0.20} ×
α + β ∈ {0.80, 0.90, 0.95, 0.99} × ν ∈ {4, 8, 20} in lexicographic order,
with ``ω = v·(1 − α − β)`` and ``v`` the mean ``r²`` over the likelihood
days. Each start runs SLSQP on the mean negative log-likelihood with
``ftol = 1e-10`` and ``maxiter = 1000``. The estimate is the highest
log-likelihood among starts that succeed with finite parameters, the earlier
start winning a tie.

Units: estimation runs on returns ×100, as arch
expects, and every public output is in decimal units (ω and variances in
decimal², i.e. divided by 10⁴). The filter itself is scale-free.
"""

from __future__ import annotations

import itertools
import logging
import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate import GARCH, StudentsT
from scipy.linalg import block_diag
from scipy.optimize import OptimizeResult, minimize
from scipy.signal import lfilter

from src.stats.realized import utc_day, validate_daily_frame

logger = logging.getLogger(__name__)

BURN_IN: int = 104
"""``B``: burn-in days at the start of every run (PREREG-003 §3, VOL-PRE-06)."""

PCT_SCALE: float = 100.0
"""Estimation scale: arch's convention of percentage returns (×100)."""

BOUNDARY_TOL: float = 1e-6
"""A fit is a boundary fit if ``α + β ≥ 1 − BOUNDARY_TOL`` (PREREG-003 §3)."""

START_ALPHAS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.20)
"""Grid of starting α (PREREG-003 Amendment A1)."""

START_PERSISTENCES: tuple[float, ...] = (0.80, 0.90, 0.95, 0.99)
"""Grid of starting α + β (Amendment A1)."""

START_NUS: tuple[float, ...] = (4.0, 8.0, 20.0)
"""Grid of starting ν (Amendment A1)."""

START_GRID: tuple[tuple[float, float, float], ...] = tuple(
    itertools.product(START_ALPHAS, START_PERSISTENCES, START_NUS)
)
"""The 48 grid starts ``(α, α + β, ν)``, lexicographic; ``ω = v·(1 − α − β)``."""

SLSQP_FTOL: float = 1e-10
"""SLSQP's ``ftol`` on the mean negative log-likelihood (Amendment A1)."""

SLSQP_MAXITER: int = 1000
"""SLSQP's iteration cap per start (Amendment A1)."""

_STUDENTS_T = StudentsT()
"""arch's standardized Student-t; its log density is stateless in ν."""


@dataclass(frozen=True)
class GarchRun:
    """One run of consecutive complete days (PREREG-003 §3, VOL-PRE-06).

    Attributes:
        first_day: Label of the run's first day.
        last_day: Label of the run's last day.
        n_days: Number of days ``N`` in the run.
        sigma2_0: ``σ²₀``, the mean ``r²`` over the first ``B`` days, in
            decimal²; NaN when ``N < B``.
    """

    first_day: pd.Timestamp
    last_day: pd.Timestamp
    n_days: int
    sigma2_0: float


@dataclass(frozen=True)
class GarchTFit:
    """QMLE of GARCH(1,1)-t over the likelihood days (PREREG-003 §3 M2, A1).

    Attributes:
        omega: ω̂, in decimal².
        alpha: α̂.
        beta: β̂.
        nu: ν̂, the Student-t degrees of freedom.
        converged: At least one start succeeded: scipy reported success and
            its parameters and objective are finite.
        n_lik: Number of likelihood days, ``Σ_runs max(N − B, 0)``.
        loglik: ``Σ ℓ_n`` at the estimate, for returns in decimal units.
        status: scipy's ``OptimizeResult.status`` for the selected start.
        message: scipy's ``OptimizeResult.message`` for the selected start.
        start: The selected start ``(ω, α, β, ν)``, ω in decimal², after
            clipping to the bounds.
        start_from_arch: Whether the selected start is arch's own fit.
        n_starts: Starts run: 49, or 48 when arch's own fit is not usable.
        n_starts_ok: Starts that succeeded.
        loglik_spread: Best minus worst log-likelihood over the starts that
            succeeded; NaN when none did.
    """

    omega: float
    alpha: float
    beta: float
    nu: float
    converged: bool
    n_lik: int
    loglik: float
    status: int
    message: str
    start: tuple[float, float, float, float]
    start_from_arch: bool
    n_starts: int
    n_starts_ok: int
    loglik_spread: float

    @property
    def persistence(self) -> float:
        """``α̂ + β̂``."""
        return self.alpha + self.beta

    @property
    def boundary(self) -> bool:
        """``α̂ + β̂ ≥ 1 − 10⁻⁶``: kept and counted, never dropped (§3)."""
        return self.persistence >= 1.0 - BOUNDARY_TOL


def garch_filter(
    r: np.ndarray, omega: float, alpha: float, beta: float, sigma2_0: float
) -> np.ndarray:
    """Conditional variances of one run from its initial value (PREREG-003 §3 M2).

    ``σ²_0 = σ²₀`` and ``σ²_n = ω + α r²_{n−1} + β σ²_{n−1}``: the
    first-order linear filter ``σ²_n = β σ²_{n−1} + x_n`` with
    ``x_n = ω + α r²_{n−1}``, run by ``scipy.signal.lfilter`` in arch's order
    of operations. ``σ²_n`` uses ``r_0 … r_{n−1}`` only, and ``σ²₀`` enters
    it with weight exactly ``βⁿ``. Defined for α + β = 1.

    Args:
        r: Returns of one run, ``r_0 … r_{N−1}``, in any units.
        omega: ω, in the squared units of ``r``.
        alpha: α.
        beta: β.
        sigma2_0: ``σ²₀``, in the squared units of ``r``.

    Returns:
        ``σ²_0 … σ²_{N−1}``.

    Raises:
        ValueError: If ``r`` is not one-dimensional.
    """
    values = np.asarray(r, dtype="float64")
    if values.ndim != 1:
        raise ValueError("r must be one-dimensional")
    path = np.empty(values.size, dtype="float64")
    if values.size == 0:
        return path
    path[0] = sigma2_0
    drive = omega + alpha * values[:-1] ** 2
    # lfilter's state carries β·σ²_{n−1}, so the initial state is β·σ²₀.
    path[1:], _ = lfilter([1.0], [1.0, -beta], drive, zi=[beta * sigma2_0])
    return path


def garch_t_loglik_terms(r: np.ndarray, sigma2: np.ndarray, nu: float) -> np.ndarray:
    """Per-day log density ``ℓ_n`` of arch's standardized Student-t (PREREG-003 §3 M2).

    ``ℓ_n = ln Γ((ν+1)/2) − ln Γ(ν/2) − ½ ln(π(ν−2)) − ½ ln σ²_n
    − ((ν+1)/2) ln(1 + r_n² / (σ²_n (ν−2)))``, evaluated by
    ``arch.univariate.StudentsT().loglikelihood``.

    Args:
        r: Returns.
        sigma2: Their conditional variances, in the squared units of ``r``.
        nu: Degrees of freedom, ν > 2.

    Returns:
        ``ℓ_n`` for every day.
    """
    terms = _STUDENTS_T.loglikelihood([nu], r, sigma2, individual=True)
    return np.asarray(terms, dtype="float64")


def _initial_variance(run_returns: np.ndarray) -> float:
    """``σ²₀``: the mean ``r²`` over a run's first ``B`` days (VOL-PRE-06)."""
    return float(np.mean(run_returns[:BURN_IN] ** 2))


def _run_slices(complete: np.ndarray) -> list[tuple[int, int]]:
    """``[start, stop)`` positions of each maximal block of True values."""
    edges = np.diff(np.concatenate(([0], complete.astype("int8"), [0])))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, stops, strict=True)]


def _segments(
    r: np.ndarray, complete: np.ndarray
) -> list[tuple[int, np.ndarray, float]]:
    """``(start, returns, σ²₀)`` per run with ``N ≥ B``, σ²₀ in ``r``'s units²."""
    segments: list[tuple[int, np.ndarray, float]] = []
    for start, stop in _run_slices(complete):
        if stop - start >= BURN_IN:
            returns = r[start:stop]
            segments.append((start, returns, _initial_variance(returns)))
    return segments


def _before(daily: pd.DataFrame, cutoff: date) -> tuple[np.ndarray, np.ndarray]:
    """Returns and completeness of the days before ``cutoff``."""
    frame = validate_daily_frame(daily, ("r",))
    keep = frame.index < utc_day(cutoff)
    r = frame["r"].to_numpy(dtype="float64")[keep]
    return r, frame["complete"].to_numpy()[keep]


def _loglik_sum(
    segments: list[tuple[int, np.ndarray, float]],
    omega: float,
    alpha: float,
    beta: float,
    nu: float,
) -> float:
    """``Σ_runs Σ_{n≥B} ℓ_n``: the recursion runs through each burn-in."""
    total = 0.0
    for _, returns, sigma2_0 in segments:
        path = garch_filter(returns, omega, alpha, beta, sigma2_0)
        terms = garch_t_loglik_terms(returns[BURN_IN:], path[BURN_IN:], nu)
        total += float(np.sum(terms))
    return total


def garch_runs(daily: pd.DataFrame) -> list[GarchRun]:
    """Split the days into runs and give each its ``σ²₀`` (PREREG-003 §3, VOL-PRE-06).

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.

    Returns:
        One :class:`GarchRun` per maximal block of consecutive complete days,
        in time order.
    """
    frame = validate_daily_frame(daily, ("r",))
    r = frame["r"].to_numpy(dtype="float64")
    runs: list[GarchRun] = []
    for start, stop in _run_slices(frame["complete"].to_numpy()):
        n_days = stop - start
        sigma2_0 = _initial_variance(r[start:stop]) if n_days >= BURN_IN else math.nan
        runs.append(
            GarchRun(
                first_day=frame.index[start],
                last_day=frame.index[stop - 1],
                n_days=n_days,
                sigma2_0=sigma2_0,
            )
        )
    return runs


def garch_t_loglik(
    daily: pd.DataFrame,
    cutoff: date,
    omega: float,
    alpha: float,
    beta: float,
    nu: float,
) -> float:
    """The QMLE objective ``Σ_runs Σ_{n≥B} ℓ_n(θ)`` before ``cutoff`` (PREREG-003 §3 M2).

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        cutoff: First day whose return is excluded.
        omega: ω, in decimal².
        alpha: α.
        beta: β.
        nu: ν.

    Returns:
        The log-likelihood of the decimal returns over the likelihood days;
        0.0 if there are none.
    """
    r, complete = _before(daily, cutoff)
    return _loglik_sum(_segments(r, complete), omega, alpha, beta, nu)


def _arch_start(segments: list[tuple[int, np.ndarray, float]]) -> np.ndarray | None:
    """Arch's fit of the longest run's post-burn-in returns, in pct units.

    The longest run is the earliest one among equally long runs. Returns
    None, and logs why, when arch raises or returns non-finite parameters.
    """
    _, returns, sigma2_0 = max(segments, key=lambda segment: segment[1].size)
    try:
        result = arch_model(
            returns[BURN_IN:],
            mean="Zero",
            vol="GARCH",
            p=1,
            q=1,
            dist="studentst",
            rescale=False,
        ).fit(disp="off", show_warning=False, backcast=sigma2_0)
        start = np.asarray(result.params, dtype="float64")
        usable = start.shape == (4,) and bool(np.isfinite(start).all())
        reason = f"non-finite parameters {start}"
    except Exception as error:  # arch raises many error types on a degenerate sample
        usable, reason = False, f"{type(error).__name__}: {error}"
    if usable:
        return start
    logger.warning(
        "arch's own GARCH-t fit is not usable (%s); grid starts only", reason
    )
    return None


def _starts(
    segments: list[tuple[int, np.ndarray, float]], v: float
) -> tuple[list[np.ndarray], bool]:
    """The pre-registered starts, in order, in pct units (Amendment A1).

    Returns:
        The starts, arch's fit first when it is usable, and whether it is.
    """
    grid = [
        np.array([v * (1.0 - persistence), alpha, persistence - alpha, nu])
        for alpha, persistence, nu in START_GRID
    ]
    arch = _arch_start(segments)
    return ([arch, *grid], True) if arch is not None else (grid, False)


def _succeeded(result: OptimizeResult) -> bool:
    """Scipy reported success, and the parameters and objective are finite."""
    return (
        bool(result.success)
        and bool(np.isfinite(result.x).all())
        and bool(np.isfinite(result.fun))
    )


def fit_garch_t(daily: pd.DataFrame, cutoff: date) -> GarchTFit:
    """QMLE of GARCH(1,1)-t on the daily returns before ``cutoff`` (PREREG-003 §3 M2).

    Minimises the mean negative log-likelihood over the likelihood days with
    ``scipy.optimize.minimize(method="SLSQP")``, on returns ×100, from each of
    the Amendment A1 starts: arch's own fit (when usable), then
    :data:`START_GRID` with ``ω = v·(1 − α − β)``. The bounds and the linear
    constraint are arch's own for GARCH(1,1)-t: ω ∈ [10⁻⁸ v, 10 v] with ``v``
    the mean ``r²`` over the likelihood days, α, β ∈ [0, 1], α + β ≤ 1,
    ν ∈ [2.05, 500]. The estimate is the lowest objective among the starts
    that succeed, the earlier start winning a tie.

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        cutoff: First day whose return is excluded (§4: refit on all data
            before a block start).

    Returns:
        :class:`GarchTFit`, in decimal units.

    Raises:
        ValueError: If no run before ``cutoff`` is longer than ``B``.
    """
    r, complete = _before(daily, cutoff)
    segments = _segments(PCT_SCALE * r, complete)
    likelihood_returns = np.concatenate(
        [returns[BURN_IN:] for _, returns, _ in segments] or [np.empty(0)]
    )
    n_lik = likelihood_returns.size
    if n_lik == 0:
        raise ValueError(f"no likelihood days before {cutoff}: no run is longer than B")

    volatility, distribution = GARCH(p=1, o=0, q=1), StudentsT()
    bounds = volatility.bounds(likelihood_returns) + distribution.bounds(
        likelihood_returns
    )
    a_vol, b_vol = volatility.constraints()
    a_dist, b_dist = distribution.constraints()
    a = block_diag(a_vol, a_dist)
    b = np.concatenate([b_vol, b_dist])
    lower, upper = np.array(bounds).T

    v = float(np.mean(likelihood_returns**2))
    starts, arch_usable = _starts(segments, v)
    starts = [np.clip(start, lower, upper) for start in starts]
    constraints = [
        {"type": "ineq", "fun": lambda theta: a @ theta - b, "jac": lambda _: a}
    ]

    def objective(theta: np.ndarray) -> float:
        return -_loglik_sum(segments, *(float(x) for x in theta)) / n_lik

    results = [
        minimize(
            objective,
            start,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": SLSQP_FTOL, "maxiter": SLSQP_MAXITER},
        )
        for start in starts
    ]
    ok = [i for i, result in enumerate(results) if _succeeded(result)]
    objectives = [
        float(result.fun) if np.isfinite(result.fun) else math.inf for result in results
    ]
    # min() keeps the first of equal values, so the earlier start wins a tie.
    # With no success, the best finite attempt is reported, not converged.
    chosen = min(ok or range(len(results)), key=objectives.__getitem__)
    opt, start = results[chosen], starts[chosen]
    spread = (
        n_lik * (max(objectives[i] for i in ok) - min(objectives[i] for i in ok))
        if ok
        else math.nan
    )

    omega_pct, alpha, beta, nu = (float(x) for x in opt.x)
    omega = omega_pct / PCT_SCALE**2
    return GarchTFit(
        omega=omega,
        alpha=alpha,
        beta=beta,
        nu=nu,
        converged=bool(ok),
        n_lik=n_lik,
        loglik=garch_t_loglik(daily, cutoff, omega, alpha, beta, nu),
        status=int(opt.status),
        message=str(opt.message),
        start=(
            float(start[0]) / PCT_SCALE**2,
            float(start[1]),
            float(start[2]),
            float(start[3]),
        ),
        start_from_arch=arch_usable and chosen == 0,
        n_starts=len(starts),
        n_starts_ok=len(ok),
        loglik_spread=float(spread),
    )


def forecast_garch_t(fit: GarchTFit, daily: pd.DataFrame) -> pd.Series:
    """One-step forecast ``σ²_{t+1|t} = ω + α r_t² + β σ²_t`` (PREREG-003 §3 M2).

    The recursion runs with the frozen ``θ̂`` from the start of each run
    through day ``t``. A forecast is defined iff day ``t`` is complete and the
    target's index in the run is ≥ B, i.e. ``t`` is at index ``B − 1`` or
    later. Whether day ``t + 1`` is complete is the scorer's concern.

    Args:
        fit: A :class:`GarchTFit`; only ω (decimal²), α and β are used.
        daily: A :func:`~src.stats.realized.daily_realized` frame.

    Returns:
        Series named ``"garch_1_1_t"`` on ``daily``'s index: the forecast of
        ``RV_{t+1}`` in decimal² made at the end of day ``t``, NaN where it
        is undefined.
    """
    frame = validate_daily_frame(daily, ("r",))
    r = frame["r"].to_numpy(dtype="float64")
    forecasts = np.full(len(frame), np.nan)
    for start, returns, sigma2_0 in _segments(r, frame["complete"].to_numpy()):
        path = garch_filter(returns, fit.omega, fit.alpha, fit.beta, sigma2_0)
        next_step = fit.omega + fit.alpha * returns**2 + fit.beta * path
        first = start + BURN_IN - 1
        forecasts[first : start + returns.size] = next_step[BURN_IN - 1 :]
    return pd.Series(forecasts, index=frame.index, name="garch_1_1_t")
