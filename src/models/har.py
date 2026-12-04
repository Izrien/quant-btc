"""log-HAR-RV: features, OLS fit and mean-corrected forecast (PREREG-003 §3 M1).

Implements M1 of ``docs/prereg/003_vol1_volatility.md`` §3 (VOL-PRE-04)::

    ln RV_{t+1} = β₀ + β_d ln RV_t + β_w ln RV_t^{(7)} + β_m ln RV_t^{(30)} + ε_{t+1}
    RV_t^{(k)}  = (1/k) Σ_{i=0}^{k−1} RV_{t−i}

``RV_t^{(k)}`` is the log of the mean, not the mean of the logs. Features at
origin ``t`` are defined iff days ``t−29 … t`` (the longest window) are all
complete, so they use data up to the end of day ``t`` only. The fit is
ordinary least squares by ``np.linalg.lstsq``, with
``s² = SSR / (n − k)`` and ``k = 1 + len(windows)``. The forecast is the
conditional mean under log-normal errors::

    ĥ¹_{t+1} = exp(x_t' β̂ + s²/2)

QLIKE is minimised in expectation at the conditional mean (§5); without the
``s²/2`` term, ``exp(x_t' β̂)`` forecasts the median.

The calendar windows (1, 7, 30) are the pre-registered model; (1, 5, 22) is
the §7 robustness row.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from itertools import pairwise

import numpy as np
import pandas as pd

from src.stats.realized import utc_day, validate_daily_frame

HAR_WINDOWS: tuple[int, int, int] = (1, 7, 30)
"""Daily, weekly and monthly calendar windows (PREREG-003 §3, VOL-PRE-04)."""

HAR_WINDOWS_ROBUST: tuple[int, int, int] = (1, 5, 22)
"""Equity-style windows of the §7 robustness row."""


@dataclass(frozen=True)
class HarFit:
    """OLS fit of the log-HAR regression (PREREG-003 §3 M1).

    Attributes:
        beta: ``(β₀, β_1, …)``, intercept first, then one slope per window.
        s2: Residual variance ``SSR / (n − k)``.
        n_obs: Number of training pairs ``n``.
        windows: The feature windows, in days.
    """

    beta: tuple[float, ...]
    s2: float
    n_obs: int
    windows: tuple[int, ...]


def _check_windows(windows: tuple[int, ...]) -> None:
    if not windows or windows[0] < 1 or any(b <= a for a, b in pairwise(windows)):
        raise ValueError(
            f"windows must be strictly increasing positive day counts, got {windows}"
        )


def har_features(
    daily: pd.DataFrame, windows: tuple[int, ...] = HAR_WINDOWS
) -> pd.DataFrame:
    """Features ``x_t = (1, ln RV_t^{(k₁)}, ln RV_t^{(k₂)}, …)`` (PREREG-003 §3 M1).

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        windows: Strictly increasing window lengths in days.

    Returns:
        Frame on ``daily``'s index with columns ``const`` and ``log_rv_<k>``
        per window. Every column is NaN at origins where any of the last
        ``max(windows)`` days is incomplete.

    Raises:
        ValueError: If ``windows`` is invalid or ``daily`` is malformed.
    """
    _check_windows(windows)
    frame = validate_daily_frame(daily, ("rv",))
    rv = frame["rv"].to_numpy(dtype="float64")
    complete = frame["complete"].to_numpy()
    n, longest = rv.size, windows[-1]

    defined = np.zeros(n, dtype=bool)
    if n >= longest:
        view = np.lib.stride_tricks.sliding_window_view(complete, longest)
        defined[longest - 1 :] = view.all(axis=1)

    columns = {"const": np.where(defined, 1.0, np.nan)}
    for k in windows:
        feature = np.full(n, np.nan)
        if n >= k:
            means = np.full(n, np.nan)
            means[k - 1 :] = np.lib.stride_tricks.sliding_window_view(rv, k).mean(
                axis=1
            )
            feature[defined] = np.log(means[defined])
        columns[f"log_rv_{k}"] = feature
    return pd.DataFrame(columns, index=frame.index)


def fit_har(
    daily: pd.DataFrame, cutoff: date, windows: tuple[int, ...] = HAR_WINDOWS
) -> HarFit:
    """Fit the log-HAR regression by OLS on pairs before ``cutoff`` (PREREG-003 §3 M1).

    A pair ``(x_t, ln RV_{t+1})`` is used iff ``x_t`` is defined, day ``t+1``
    is complete, and day ``t+1`` is before ``cutoff`` (§4: a block starting
    at ``cutoff`` is fitted on targets before it).

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        cutoff: First day whose target is excluded.
        windows: Strictly increasing window lengths in days.

    Returns:
        :class:`HarFit` with ``β̂`` from ``np.linalg.lstsq`` and
        ``s² = SSR / (n − k)``.

    Raises:
        ValueError: If there are no more pairs than coefficients, or the
            design matrix is rank deficient.
    """
    features = har_features(daily, windows)
    k = len(windows) + 1
    x_all = features.to_numpy()
    rv = daily["rv"].to_numpy(dtype="float64")
    complete = daily["complete"].to_numpy()

    usable = np.zeros(len(features), dtype=bool)
    usable[:-1] = (
        ~np.isnan(x_all[:-1, 0]) & complete[1:] & (features.index[1:] < utc_day(cutoff))
    )
    x = x_all[usable]
    y = np.log(rv[1:][usable[:-1]])
    n = int(usable.sum())
    if n <= k:
        raise ValueError(f"{n} usable pairs for {k} coefficients; need more pairs")

    beta, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    if rank < k:
        raise ValueError(f"the HAR design has rank {rank} < {k}")
    resid = y - x @ beta
    return HarFit(
        beta=tuple(float(b) for b in beta),
        s2=float(resid @ resid) / (n - k),
        n_obs=n,
        windows=tuple(windows),
    )


def forecast_har(fit: HarFit, daily: pd.DataFrame) -> pd.Series:
    """Forecast ``ĥ¹_{t+1} = exp(x_t' β̂ + s²/2)`` at every origin (PREREG-003 §3 M1).

    The linear index is accumulated column by column rather than by a
    matrix product, so an origin's value is bit-identical whatever the frame's
    length or the BLAS code path (the no-look-ahead tests compare exactly).

    Args:
        fit: A :class:`HarFit`; its windows define the features.
        daily: A :func:`~src.stats.realized.daily_realized` frame.

    Returns:
        Series named ``"log_har_rv"`` on ``daily``'s index: the forecast of
        ``RV_{t+1}`` made at the end of day ``t``, NaN where ``x_t`` is
        undefined.

    Raises:
        ValueError: If ``fit.beta`` does not hold one coefficient per feature.
    """
    if len(fit.beta) != len(fit.windows) + 1:
        raise ValueError(
            f"{len(fit.beta)} coefficients for {len(fit.windows) + 1} features"
        )
    x = har_features(daily, fit.windows).to_numpy()
    linear = np.zeros(len(x))
    for j, coefficient in enumerate(fit.beta):
        linear = linear + coefficient * x[:, j]
    return pd.Series(
        np.exp(linear + fit.s2 / 2.0), index=daily.index, name="log_har_rv"
    )
