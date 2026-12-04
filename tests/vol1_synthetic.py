"""Seeded synthetic data for the PREREG-003 estimator tests.

Nothing here reads ``data/`` or the network. Every generator takes an explicit
``numpy.random.Generator``; the tests build it from :data:`SEED`, which was
fixed before any test was run.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schemas import PERP_MARKET

SEED = 20261021
"""PREREG-003 §5's bootstrap seed, reused for every synthetic draw."""

START = "2024-01-01"
"""First UTC day of every synthetic frame."""

PCT = 100.0
"""``arch``'s percentage scale: a decimal return times 100."""


def perp_frame(closes: np.ndarray, start: str = START) -> pd.DataFrame:
    """An hourly frame that passes ``validate_perp_frame``, one bar per close.

    The first bar opens at ``start`` 00:00 UTC; open, high and low equal the
    close, so only ``close`` carries information.
    """
    closes = np.asarray(closes, dtype="float64")
    index = pd.date_range(start, periods=closes.size, freq="h", tz="UTC")
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": np.ones(closes.size),
            "quote_volume": closes.copy(),
            "trades": np.ones(closes.size, dtype="int64"),
            "market": PERP_MARKET,
        },
        index=index,
    )


def hourly_closes(n_days: int, rng: np.random.Generator) -> np.ndarray:
    """``24 · n_days`` hourly closes whose daily volatility drifts slowly.

    The log daily variance follows a Gaussian AR(1), so RV clusters the way
    the estimators expect, and every hourly return is non-zero.
    """
    log_var = np.empty(n_days)
    log_var[0] = np.log(4e-4)
    shocks = rng.normal(0.0, 0.3, n_days)
    for t in range(1, n_days):
        log_var[t] = np.log(4e-4) + 0.9 * (log_var[t - 1] - np.log(4e-4)) + shocks[t]
    hourly_sd = np.repeat(np.sqrt(np.exp(log_var) / 24.0), 24)
    log_returns = rng.normal(0.0, 1.0, 24 * n_days) * hourly_sd
    closes: np.ndarray = 30_000.0 * np.exp(np.cumsum(log_returns))
    return closes


def daily_frame(
    rv: np.ndarray,
    r: np.ndarray,
    complete: np.ndarray | None = None,
    start: str = START,
) -> pd.DataFrame:
    """A frame in ``daily_realized``'s output format, from given daily values.

    ``rv`` and ``r`` are set to NaN on incomplete days, as the realized
    transform does.
    """
    rv = np.asarray(rv, dtype="float64")
    r = np.asarray(r, dtype="float64")
    flags = np.ones(rv.size, dtype=bool) if complete is None else np.asarray(complete)
    index = pd.date_range(start, periods=rv.size, freq="D", tz="UTC", name="day")
    return pd.DataFrame(
        {
            "rv": np.where(flags, rv, np.nan),
            "r": np.where(flags, r, np.nan),
            "complete": flags.astype(bool),
        },
        index=index,
    )


def simulate_garch_t(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    nu: float,
    rng: np.random.Generator,
    burn: int = 1_000,
) -> np.ndarray:
    """``n`` GARCH(1,1) returns with standardized Student-t(ν) innovations.

    ``σ²_t = ω + α r²_{t−1} + β σ²_{t−1}`` starts at the unconditional
    variance (or ``ω / 0.01`` when ``α + β ≥ 1``) and the first ``burn``
    draws are discarded. Units are those of ``omega``.
    """
    persistence = alpha + beta
    sigma2 = omega / (1.0 - persistence) if persistence < 1.0 else omega / 0.01
    z = rng.standard_t(nu, n + burn) / np.sqrt(nu / (nu - 2.0))
    out = np.empty(n + burn)
    for t in range(n + burn):
        out[t] = np.sqrt(sigma2) * z[t]
        sigma2 = omega + alpha * out[t] ** 2 + beta * sigma2
    returns: np.ndarray = out[burn:]
    return returns


def simulate_log_har(
    n_days: int,
    beta: tuple[float, float, float, float],
    sigma_eps: float,
    rng: np.random.Generator,
    windows: tuple[int, int, int] = (1, 7, 30),
    burn: int = 1_000,
) -> np.ndarray:
    """``n_days`` daily RV from a log-HAR with Gaussian errors.

    ``ln RV_{t+1} = β₀ + Σ_i β_i ln RV_t^{(k_i)} + ε_{t+1}``, with
    ``RV_t^{(k)} = (1/k) Σ_{i<k} RV_{t−i}`` (log of the mean) and
    ``ε ~ N(0, σ_ε²)``. The first ``burn`` days are discarded.
    """
    longest = max(windows)
    total = n_days + burn
    level = beta[0] / (1.0 - sum(beta[1:]))
    log_rv = np.full(total, level)
    rv = np.exp(log_rv)
    eps = rng.normal(0.0, sigma_eps, total)
    for t in range(longest - 1, total - 1):
        mean_logs = [np.log(np.mean(rv[t - k + 1 : t + 1])) for k in windows]
        log_rv[t + 1] = (
            beta[0]
            + beta[1] * mean_logs[0]
            + beta[2] * mean_logs[1]
            + beta[3] * mean_logs[2]
            + eps[t + 1]
        )
        rv[t + 1] = np.exp(log_rv[t + 1])
    simulated: np.ndarray = rv[burn:]
    return simulated


STUDY_START = "2023-09-12"
"""First UTC day of PREREG-003's data window (§1)."""

STUDY_DAYS = 1_096
"""Days in ``[2023-09-12, 2026-09-12)``: 26,304 hourly bars."""


def study_closes(rng: np.random.Generator, n_days: int = STUDY_DAYS) -> np.ndarray:
    """``24 · n_days`` hourly closes shaped like the PREREG-003 study.

    Day t's variance follows ``σ²_t = ω + α r²_{t−1} + β σ²_{t−1}`` in decimal²
    with (ω, α, β) = (3e-5, 0.08, 0.88), and hour j's return is
    ``√(σ²_t / 24) · z`` with z a unit-variance t(5); ``r_t`` is the day's sum.
    """
    omega, alpha, beta, nu = 3e-5, 0.08, 0.88, 5.0
    sigma2 = omega / (1.0 - alpha - beta)
    z = rng.standard_t(nu, (n_days, 24)) / np.sqrt(nu / (nu - 2.0))
    hourly = np.empty((n_days, 24))
    for t in range(n_days):
        hourly[t] = np.sqrt(sigma2 / 24.0) * z[t]
        sigma2 = omega + alpha * float(hourly[t].sum()) ** 2 + beta * sigma2
    closes: np.ndarray = 30_000.0 * np.exp(np.cumsum(hourly.ravel()))
    return closes


HAR_STUDY_BETA = (-0.6, 0.35, 0.35, 0.22)
"""log-HAR(1, 7, 30) coefficients of the HAR-shaped study."""


def har_study_closes(rng: np.random.Generator, n_days: int = STUDY_DAYS) -> np.ndarray:
    """``24 · n_days`` hourly closes whose daily RV follows a log-HAR.

    ``RV_t`` comes from :func:`simulate_log_har` with :data:`HAR_STUDY_BETA`
    and ``σ_ε = 0.5``; hour j of day t has return ``√(RV_t / 24) · z`` with
    z standard normal.
    """
    rv = simulate_log_har(n_days, HAR_STUDY_BETA, 0.5, rng)
    z = rng.standard_normal((n_days, 24))
    closes: np.ndarray = 30_000.0 * np.exp(
        np.cumsum((np.sqrt(rv / 24.0)[:, None] * z).ravel())
    )
    return closes
