"""Daily realized variance, daily return and completeness, numpy only (PREREG-003 §1–2).

The same equations as :func:`src.stats.realized.daily_realized`, on numpy
arrays instead of a validated pandas frame. ``C_{t,j}`` is the close of the
1-hour bar opening at hour ``j`` of UTC day ``t``, and ``C_{t,−1} = C_{t−1,23}``::

    r_{t,j} = ln(C_{t,j} / C_{t,j−1}),              j = 0 … 23
    RV_t    = Σ_{j=0}^{23} r_{t,j}²
    r_t     = ln(C_{t,23} / C_{t−1,23}) = Σ_j r_{t,j}

Day ``t`` is complete iff all 25 closes ``C_{t−1,23}, C_{t,0}, …, C_{t,23}``
exist and ``RV_t > 0`` (§2: ``ln RV`` and QLIKE are undefined at zero). The
first day is therefore never complete. Nothing is interpolated: ``rv`` and
``r`` are NaN on incomplete days, and a day without any close is an incomplete
row, so consecutive complete rows are consecutive complete days.

The grid, the window view and the order of every operation follow
``daily_realized``. On the tested data both agree to the bit;
``tests/test_vol1_core.py`` requires rtol 1e-12.

Open times must already be on the hour, as ``datetime64[h]``: a finer unit is
refused rather than floored, since flooring would silently move a close to
another bar. (The service's schema puts every open time on the hour.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOURS_PER_DAY: int = 24
"""Hourly bars per UTC day."""

CLOSES_PER_DAY: int = HOURS_PER_DAY + 1
"""Closes a day needs: ``C_{t−1,23}`` plus ``C_{t,0} … C_{t,23}`` (§1)."""

_HOUR = np.timedelta64(1, "h")


@dataclass(frozen=True)
class DailySeries:
    """One row per UTC day, from the first close's day to the last close's day.

    Attributes:
        days: The days, ``datetime64[D]``, consecutive.
        rv: ``RV_t``; NaN where the day is incomplete.
        r: ``r_t``; NaN where the day is incomplete.
        complete: Whether the day has all 25 closes and ``RV_t > 0``.
    """

    days: np.ndarray
    rv: np.ndarray
    r: np.ndarray
    complete: np.ndarray


def as_hours(open_hours: np.ndarray) -> np.ndarray:
    """``open_hours`` as given, after checking it holds ``datetime64[h]`` values.

    Args:
        open_hours: Bar open times.

    Returns:
        The same values as a ``datetime64[h]`` array.

    Raises:
        ValueError: If the dtype is anything but ``datetime64[h]``.
    """
    hours = np.asarray(open_hours)
    if hours.dtype != np.dtype("datetime64[h]"):
        raise ValueError(f"open_hours must be datetime64[h], got {hours.dtype}")
    return hours


def daily_series(open_hours: np.ndarray, closes: np.ndarray) -> DailySeries:
    """Daily ``RV_t``, ``r_t`` and completeness from hourly closes (PREREG-003 §1–2).

    Args:
        open_hours: Bar open times as ``datetime64[h]`` in UTC, strictly
            increasing.
        closes: The bars' closes, strictly positive and finite.

    Returns:
        :class:`DailySeries` from the first close's day to the last close's day.

    Raises:
        ValueError: If ``open_hours`` is not ``datetime64[h]``, the arrays are
            empty, of different lengths or not one-dimensional, the times are
            not strictly increasing, or a close is not positive and finite.
    """
    hours = as_hours(open_hours)
    values = np.asarray(closes, dtype="float64")
    if hours.ndim != 1 or values.ndim != 1 or hours.size != values.size:
        raise ValueError("open_hours and closes must be 1-D arrays of one length")
    if hours.size == 0:
        raise ValueError("no closes")
    if hours.size > 1 and not (np.diff(hours) > np.timedelta64(0, "h")).all():
        raise ValueError("open_hours must be strictly increasing")
    if not (np.isfinite(values) & (values > 0.0)).all():
        raise ValueError("every close must be positive and finite")

    first_day = hours[0].astype("datetime64[D]")
    days = np.arange(first_day, hours[-1].astype("datetime64[D]") + 1)
    grid_start = first_day.astype("datetime64[h]") - _HOUR
    grid = np.full(days.size * HOURS_PER_DAY + 1, np.nan)
    grid[(hours - grid_start).astype("int64")] = values
    # Row k holds C_{t−1,23}, C_{t,0}, …, C_{t,23} for t = days[k]; a missing
    # bar is NaN and makes its row incomplete.
    windows = np.lib.stride_tricks.sliding_window_view(grid, CLOSES_PER_DAY)[
        ::HOURS_PER_DAY
    ]

    hourly = np.log(windows[:, 1:] / windows[:, :-1])
    rv = np.sum(hourly**2, axis=1)
    r = np.log(windows[:, -1] / windows[:, 0])
    complete = np.isfinite(windows).all(axis=1) & (rv > 0.0)

    return DailySeries(
        days=days,
        rv=np.where(complete, rv, np.nan),
        r=np.where(complete, r, np.nan),
        complete=complete,
    )


def trailing_run(complete: np.ndarray) -> int:
    """The number of consecutive complete days that end at the last day.

    Args:
        complete: The ``complete`` flags of consecutive days.

    Returns:
        The length of the run ending at the last day; 0 if that day is incomplete.
    """
    flags = np.asarray(complete, dtype=bool)
    incomplete = np.flatnonzero(~flags)
    return int(flags.size if incomplete.size == 0 else flags.size - 1 - incomplete[-1])
