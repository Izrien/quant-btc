"""The request contract and the forecast of both models at one origin (ADR-014).

A request carries hourly closes ``C_{t,j}`` (PREREG-003 §1). The rules below
run in this order, and the first that fails raises :class:`ContractError`,
which the service answers with 422:

1. ``origin_not_bar_23``: the last close must be bar 23 (23:00 UTC) of its
   UTC day; that day is the origin ``t``. ``target_out_of_range``: day
   ``t + 1`` must be a representable date (``t`` is not 9999-12-31).
2. ``origin_incomplete`` / ``origin_rv_zero``: day ``t`` must have all 25
   closes and ``RV_t > 0`` (§1–2).
3. ``origin_before_as_of``: ``t`` must not precede the served fits' as-of
   date. The fits used every target up to that date, so an earlier origin's
   forecast would use its own target (research rule 4).
4. ``har_shortfall``: days ``t − 29 … t`` must be complete, which needs at
   least 30·24 + 1 = 721 closes (§3 M1).
5. ``garch_shortfall``: the run of consecutive complete days ending at ``t``
   must hold at least ``B = 104`` days, which needs at least 104·24 + 1 = 2,497
   closes (§3 M2, VOL-PRE-06). GARCH runs on that run only, from its own σ²₀.
6. ``forecast_undefined``: ``RV`` and ``r`` must be finite on the days the
   forecasts use, and both forecasts positive and finite. Closes whose ratios
   overflow float64 break this; PREREG-003 bounds no price, so no range is
   imposed, and such a request is refused rather than answered with a 500.

Rule 5 implies rule 4, so a forecast needs at least 2,497 closes; rule 4 only
decides which shortfall a short request is told about. Both forecasts are
returned or neither (§6). The most closes a request may carry,
:data:`MAX_CLOSES`, is enforced by the service's schema, not here, so the
gate-2 check can run the full history through this function.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from typing import Literal

import numpy as np

from src.vol1_core.garch import BURN_IN, GarchParams, garch_forecast
from src.vol1_core.har import HAR_WINDOWS, HarParams, har_forecast
from src.vol1_core.realized import (
    CLOSES_PER_DAY,
    HOURS_PER_DAY,
    as_hours,
    daily_series,
    trailing_run,
)


def closes_for(days: int) -> int:
    """Closes that ``days`` complete consecutive days need: 24 each, plus the one before.

    Args:
        days: Consecutive complete days.

    Returns:
        ``24·days + 1``.
    """
    return days * HOURS_PER_DAY + 1


LAST_BAR: int = HOURS_PER_DAY - 1
"""The origin's last close is bar 23 of day ``t``."""

HAR_DAYS: int = HAR_WINDOWS[-1]
"""Complete days log-HAR needs, ending at ``t``: its longest window (§3 M1)."""

MIN_HAR_CLOSES: int = closes_for(HAR_DAYS)
"""721: days ``t − 29 … t`` plus ``C_{t−30,23}``."""

MIN_GARCH_CLOSES: int = closes_for(BURN_IN)
"""2,497: ``B`` consecutive complete days ending at ``t``, plus the close before them."""

MAX_DAYS: int = 366
"""The longest window a request may carry, in days (ADR-014).

The GARCH window error is ``β̂^L |σ²₀′ − σ²_research,s|``; at ``L = 366``,
``β̂^L ≤ 1.5·10⁻⁵`` for any ``β̂ ≤ 0.97``, so a longer window buys nothing.
"""

MAX_CLOSES: int = closes_for(MAX_DAYS)
"""8,785: :data:`MAX_DAYS` days of closes plus the close before them."""

ContractCode = Literal[
    "origin_not_bar_23",
    "origin_incomplete",
    "origin_rv_zero",
    "origin_before_as_of",
    "har_shortfall",
    "garch_shortfall",
    "target_out_of_range",
    "forecast_undefined",
]


class ContractError(ValueError):
    """A request the contract refuses; the service answers it with 422.

    Attributes:
        code: Which rule failed (see the module docstring).
    """

    def __init__(self, code: ContractCode, message: str) -> None:
        """Record the failed rule and a message that names the shortfall.

        Args:
            code: Which rule failed.
            message: What is wrong, with the days and counts involved.
        """
        super().__init__(message)
        self.code: ContractCode = code


@dataclass(frozen=True)
class Forecast:
    """Both PREREG-003 forecasts of ``RV_{t+1}`` at one origin, unranked (§6).

    Attributes:
        origin: UTC day ``t``.
        log_har_rv: M1's forecast, decimal².
        garch_1_1_t: M2's forecast, decimal².
        garch_run_days: ``L``, the days of the run the GARCH recursion used;
            the forecast differs from research's by ``β̂^L (σ²₀′ − σ²_research,s)``.
    """

    origin: date
    log_har_rv: float
    garch_1_1_t: float
    garch_run_days: int


def _day(value: np.datetime64) -> date:
    day: date = value.astype("datetime64[D]").item()
    return day


def forecast_both(
    har: HarParams,
    garch: GarchParams,
    open_hours: np.ndarray,
    closes: np.ndarray,
    *,
    earliest_origin: date | None = None,
) -> Forecast:
    """Apply the request contract, then forecast ``RV_{t+1}`` with both models.

    Args:
        har: Frozen log-HAR parameters.
        garch: Frozen GARCH(1,1)-t parameters.
        open_hours: Bar open times as ``datetime64[h]`` in UTC, strictly increasing.
        closes: The bars' closes, positive and finite.
        earliest_origin: The served fits' as-of date; an earlier origin is
            refused. None skips rule 3 (the parity checks against research).

    Returns:
        :class:`Forecast` at the origin ``t``, the UTC day of the last close.

    Raises:
        ContractError: If a contract rule fails.
        ValueError: If the arrays themselves are malformed (see
            :func:`~src.vol1_core.realized.daily_series`).
    """
    hours = as_hours(open_hours)
    if hours.size == 0:
        raise ValueError("no closes")
    last = hours[-1]
    bar = int((last - last.astype("datetime64[D]")).astype("int64"))
    if bar != LAST_BAR:
        raise ContractError(
            "origin_not_bar_23",
            f"the last close opens at {last}:00Z, bar {bar} of its day; it must be "
            f"bar {LAST_BAR} (23:00 UTC), which closes the origin day",
        )

    daily = daily_series(hours, closes)
    origin = _day(daily.days[-1])
    if origin == date.max:
        raise ContractError(
            "target_out_of_range",
            f"origin {origin} is the last representable day, so the target day "
            "t + 1 does not exist",
        )
    if not daily.complete[-1]:
        start = last - np.timedelta64(CLOSES_PER_DAY - 1, "h")
        present = int(np.count_nonzero(hours >= start))
        if present < CLOSES_PER_DAY:
            raise ContractError(
                "origin_incomplete",
                f"origin day {origin} has {present} of its {CLOSES_PER_DAY} closes "
                f"(bar 23 of the day before, then bars 0 to 23); "
                f"{CLOSES_PER_DAY - present} are missing",
            )
        raise ContractError(
            "origin_rv_zero",
            f"RV = 0 on origin day {origin}: its {CLOSES_PER_DAY} closes are equal, "
            "and ln RV is undefined there (PREREG-003 §2)",
        )
    if earliest_origin is not None and origin < earliest_origin:
        raise ContractError(
            "origin_before_as_of",
            f"origin {origin} precedes the served fits' as-of date {earliest_origin}; "
            "the fits used data after it, so the forecast would be in-sample",
        )

    run = trailing_run(daily.complete)
    first_of_run = _day(daily.days[-run])
    needed = har.windows[-1]
    if run < needed:
        raise ContractError(
            "har_shortfall",
            f"log-HAR needs the {needed} days ending at {origin} complete "
            f"(at least {closes_for(needed):,} closes); "
            f"{_day(daily.days[-run - 1])} is incomplete, so only {run} complete "
            f"days end at {origin}",
        )
    if run < BURN_IN:
        raise ContractError(
            "garch_shortfall",
            f"GARCH needs {BURN_IN} consecutive complete days ending at {origin} "
            f"(at least {MIN_GARCH_CLOSES:,} closes); the run ending there starts "
            f"{first_of_run} and has {run} days, {BURN_IN - run} short",
        )

    rv, r = daily.rv[-needed:], daily.r[-run:]
    if not (np.isfinite(rv).all() and np.isfinite(r).all()):
        raise ContractError(
            "forecast_undefined",
            f"RV or r is not finite on a complete day ending at {origin}: the "
            "ratio of two closes overflows float64",
        )
    log_har_rv, garch_1_1_t = har_forecast(har, rv), garch_forecast(garch, r)
    if not all(math.isfinite(h) and h > 0.0 for h in (log_har_rv, garch_1_1_t)):
        raise ContractError(
            "forecast_undefined",
            f"the forecasts at {origin} are not both positive and finite "
            f"({log_har_rv!r}, {garch_1_1_t!r}): the closes are out of float64's range",
        )
    return Forecast(
        origin=origin,
        log_har_rv=log_har_rv,
        garch_1_1_t=garch_1_1_t,
        garch_run_days=run,
    )
