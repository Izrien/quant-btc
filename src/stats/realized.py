"""Daily realized variance, daily return and day completeness (PREREG-003 §1–2).

Implements ``docs/prereg/003_vol1_volatility.md`` §1 (returns, complete day)
and §2 (VOL-PRE-02, the daily return for GARCH). ``C_{t,j}`` is the close of
the 1-hour bar opening at hour ``j`` of UTC day ``t``, so it is known at the
end of that hour; ``C_{t,−1} = C_{t−1,23}``. Then::

    r_{t,j} = ln(C_{t,j} / C_{t,j−1}),              j = 0 … 23
    RV_t    = Σ_{j=0}^{23} r_{t,j}²
    r_t     = ln(C_{t,23} / C_{t−1,23}) = Σ_j r_{t,j}

Day ``t`` is complete iff all 25 closes ``C_{t−1,23}, C_{t,0}, …, C_{t,23}``
exist and ``RV_t > 0`` (``ln RV`` and QLIKE are undefined at zero). The first
day of any frame is therefore incomplete. Nothing is interpolated: ``rv`` and
``r`` are NaN on incomplete days, and a calendar day without any bar is an
incomplete row, so a run of consecutive complete days is a run of rows.

Every row uses closes up to the end of its own day only.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

import numpy as np
import pandas as pd

from src.data.schemas import validate_perp_frame

HOURS_PER_DAY: int = 24
"""Hourly bars per UTC day."""

CLOSES_PER_DAY: int = HOURS_PER_DAY + 1
"""Closes a day needs: ``C_{t−1,23}`` plus ``C_{t,0} … C_{t,23}`` (§1)."""

_HOUR = pd.Timedelta(hours=1)
_DAY = pd.Timedelta(days=1)


def utc_day(day: date) -> pd.Timestamp:
    """The daily frame's index label for UTC day ``day`` (PREREG-003 §1).

    Args:
        day: A calendar date. A ``datetime`` is refused, because a time of day
            would make a cutoff ambiguous.

    Returns:
        ``day`` at 00:00 UTC.

    Raises:
        TypeError: If ``day`` is a ``datetime`` (or ``pd.Timestamp``).
    """
    if isinstance(day, datetime):
        raise TypeError(f"expected a date, not a datetime: {day!r}")
    return pd.Timestamp(day.year, day.month, day.day, tz="UTC")


def daily_realized(frame: pd.DataFrame) -> pd.DataFrame:
    """Daily ``RV_t``, ``r_t`` and completeness from hourly closes (PREREG-003 §1–2).

    Args:
        frame: Hourly perp klines indexed by bar open time; it must pass
            :func:`~src.data.schemas.validate_perp_frame`. Only ``close`` is
            used.

    Returns:
        One row per UTC day from the first bar's day to the last bar's day,
        indexed by ``utc_day`` labels (name ``"day"``), with columns ``rv``
        (``Σ_j r_{t,j}²``), ``r`` (``ln(C_{t,23} / C_{t−1,23})``) and
        ``complete``. ``rv`` and ``r`` are NaN where ``complete`` is False.

    Raises:
        ValueError: If the frame is empty or a bar does not open on the hour.
        pandera.errors.SchemaError: If the frame is not a valid perp frame.
    """
    if frame.empty:
        raise ValueError("the kline frame is empty")
    close = validate_perp_frame(frame)["close"]
    index = pd.DatetimeIndex(close.index)
    if not (index == index.floor("h")).all():
        raise ValueError("every 1-hour kline must open on the hour")

    days = pd.date_range(
        index[0].floor("D"), index[-1].floor("D"), freq="D", name="day"
    )
    grid = pd.date_range(days[0] - _HOUR, days[-1] + (_DAY - _HOUR), freq="h")
    closes = close.reindex(grid).to_numpy(dtype="float64")
    # Row k holds C_{t−1,23}, C_{t,0}, …, C_{t,23} for t = days[k]; a missing
    # bar is NaN and makes its row incomplete.
    windows = np.lib.stride_tricks.sliding_window_view(closes, CLOSES_PER_DAY)[
        ::HOURS_PER_DAY
    ]

    hourly = np.log(windows[:, 1:] / windows[:, :-1])
    rv = np.sum(hourly**2, axis=1)
    r = np.log(windows[:, -1] / windows[:, 0])
    complete = np.isfinite(windows).all(axis=1) & (rv > 0.0)

    return pd.DataFrame(
        {
            "rv": np.where(complete, rv, np.nan),
            "r": np.where(complete, r, np.nan),
            "complete": complete,
        },
        index=days,
    )


def validate_daily_frame(daily: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Check that ``daily`` has the :func:`daily_realized` layout (PREREG-003 §1).

    The estimators rely on rows being consecutive UTC days, so that a run of
    complete rows is a run of complete days and a window of ``k`` rows is a
    window of ``k`` days.

    Args:
        daily: Candidate daily frame.
        columns: The value columns the caller reads (``"rv"``, ``"r"``). Each
            must be finite on complete days, and ``rv`` also positive.

    Returns:
        ``daily`` itself, unchanged.

    Raises:
        ValueError: If the frame is empty, its index is not consecutive UTC
            midnights, ``complete`` is missing or not boolean, or a requested
            column is missing or invalid on a complete day.
    """
    if daily.empty:
        raise ValueError("the daily frame is empty")
    index = daily.index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValueError("the daily frame needs a DatetimeIndex of UTC days")
    if index.tz is None or str(index.tz) != "UTC":
        raise ValueError("the daily index must be tz-aware UTC")
    if not (index == index.normalize()).all():
        raise ValueError("every daily label must be a UTC midnight")
    if len(index) > 1 and not ((index[1:] - index[:-1]) == _DAY).all():
        raise ValueError("daily labels must be consecutive days")
    for name in ("complete", *columns):
        if name not in daily.columns:
            raise ValueError(f"the daily frame has no {name!r} column")
    if daily["complete"].dtype != bool:
        raise ValueError("'complete' must be a bool column")
    complete = daily["complete"].to_numpy()
    for name in columns:
        values = daily[name].to_numpy(dtype="float64")[complete]
        if not np.isfinite(values).all():
            raise ValueError(f"{name!r} must be finite on complete days")
        if name == "rv" and not (values > 0.0).all():
            raise ValueError("'rv' must be positive on complete days")
    return daily
