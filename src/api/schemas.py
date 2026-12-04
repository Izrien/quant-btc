"""Request and response contracts of the forecasting service (PREREG-003 §1, §2, §6).

``POST /forecast`` validates its body against :class:`ForecastRequest`, applies
the request contract of ADR-014 (``src.vol1_core.contract``) and answers both
PREREG-003 forecasts in a :class:`ForecastResponse`.

Input (§1)
----------
A request carries closes of the BTCUSDT perpetual's 1-hour klines, keyed by
the bar's UTC open time: the bar opening at ``t + j h`` holds ``C_{t,j}``, the
close of hourly bar ``j`` of UTC day ``t``. Returns
``r_{t,j} = ln(C_{t,j} / C_{t,j−1})`` and ``RV_t`` are not accepted from the
client; the service derives them with the numpy core, whose parity with the
research transform is tested (``tests/test_vol1_core.py``).

The schema checks each close and the order of the open times, and caps the
span from the first to the last open time at 366 days (``MAX_SPAN``), hence
the count at ``MAX_CLOSES`` (8,785). Gaps between closes are not
rejected here. Whether a day is complete, which day is the origin ``t``, and
whether the request is long enough for each model are the contract's calls
(``src.vol1_core.contract``), answered with 422 and the rule that failed. An
incomplete day is never interpolated.

Output (§2, §6)
---------------
At origin ``t`` (end of UTC day ``t``) each model forecasts
``RV_{t+1} = Σ_{j=0}^{23} r_{t+1,j}²`` (horizon one day, VOL-PRE-03). Both
forecasts are returned side by side and unranked, each with the registered
model it came from.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from itertools import pairwise
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    field_validator,
    model_validator,
)

from src.vol1_core.contract import MAX_CLOSES, MAX_DAYS
from src.vol1_core.garch import BURN_IN

Symbol = Literal["BTCUSDT"]
"""The one series PREREG-003 §1 admits."""

Prereg = Literal["PREREG-003"]
"""The pre-registration both served models come from."""

HarModelName = Literal["vol1-log-har-rv"]
"""Registered name of M1, log-HAR-RV (ADR-014)."""

GarchModelName = Literal["vol1-garch-1-1-t"]
"""Registered name of M2, GARCH(1,1)-t (ADR-014)."""

HORIZON = timedelta(days=1)
"""Forecast horizon, PREREG-003 §2 (VOL-PRE-03)."""

MAX_SPAN = timedelta(hours=MAX_CLOSES - 1)
"""8,784 hours: the most the first and last open times may be apart (366 days).

The core builds one grid cell per hour between the first and the last close,
so the span, not the count, bounds a request's memory. With strictly
increasing hourly open times it also caps the count at ``MAX_CLOSES``.
"""

PositiveFinite = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
"""A strictly positive, finite float: a price, or a variance forecast."""

_CONTRACT = ConfigDict(extra="forbid", frozen=True)


class HourlyClose(BaseModel):
    """The close of one 1-hour kline (PREREG-003 §1).

    Attributes:
        open_time: The bar's open time, in UTC and on the hour. The bar opening
            at ``t + j h`` holds ``C_{t,j}``.
        close: ``C_{t,j}``. Strictly positive and finite, because the service
            takes ``ln C``.
    """

    model_config = _CONTRACT

    open_time: AwareDatetime
    close: PositiveFinite

    @field_validator("open_time")
    @classmethod
    def require_utc_hour(cls, value: datetime) -> datetime:
        """Reject an open time that is not UTC or not on the hour.

        A non-zero offset is rejected rather than converted: UTC days define
        ``t`` in §1, and a client sending local time has misread the contract.

        Raises:
            ValueError: If the offset is not zero, or the time is not on the hour.
        """
        if value.utcoffset() != timedelta(0):
            raise ValueError("open_time must be in UTC (offset +00:00)")
        if (value.minute, value.second, value.microsecond) != (0, 0, 0):
            raise ValueError("open_time must fall on the hour (1-hour klines)")
        return value


class ForecastRequest(BaseModel):
    """Body of ``POST /forecast``.

    Attributes:
        symbol: The series; only ``"BTCUSDT"`` is admitted.
        closes: Hourly closes in strictly increasing ``open_time`` order, at
            most ``MAX_CLOSES``. Gaps are allowed (see the module docstring);
            the contract needs at least 2,497 closes for a forecast.
    """

    model_config = _CONTRACT

    symbol: Symbol
    closes: list[HourlyClose] = Field(min_length=1, max_length=MAX_CLOSES)

    @field_validator("closes")
    @classmethod
    def require_increasing_times(cls, value: list[HourlyClose]) -> list[HourlyClose]:
        """Reject duplicate or out-of-order open times instead of sorting them.

        Raises:
            ValueError: If any open time is not later than the one before it.
        """
        if any(b.open_time <= a.open_time for a, b in pairwise(value)):
            raise ValueError("closes must be in strictly increasing open_time order")
        return value

    @field_validator("closes")
    @classmethod
    def require_span_within_max_days(
        cls, value: list[HourlyClose]
    ) -> list[HourlyClose]:
        """Reject closes whose first and last open times are more than 366 days apart.

        Runs after :meth:`require_increasing_times`, so the first and last
        closes are the earliest and the latest.

        Raises:
            ValueError: If the span exceeds ``MAX_SPAN``.
        """
        if value and value[-1].open_time - value[0].open_time > MAX_SPAN:
            raise ValueError(
                f"closes must span at most {MAX_DAYS} days: the first and last "
                f"open times may be at most {MAX_CLOSES - 1:,} hours apart"
            )
        return value


class RVForecasts(BaseModel):
    """The two PREREG-003 forecasts of ``RV_{t+1}``, side by side, unranked (§6).

    Both are strictly positive by construction: M1 is an exponential, and M2
    satisfies ``σ²_{t+1|t} = ω + α r_t² + β σ²_t ≥ ω > 0`` under ω > 0 and
    α, β ≥ 0 (§3). Units are those of ``RV``: squared daily log return, not
    annualised.

    Attributes:
        log_har_rv: M1, log-HAR-RV, ``ĥ¹_{t+1} = exp(μ̂_{t+1} + s²/2)``
            (§3, VOL-PRE-04).
        garch_1_1_t: M2, GARCH(1,1) with Student-t innovations,
            ``ĥ²_{t+1} = σ²_{t+1|t}`` (§3, VOL-PRE-05).
    """

    model_config = _CONTRACT

    log_har_rv: PositiveFinite
    garch_1_1_t: PositiveFinite


class HarModelRef(BaseModel):
    """The registered M1 version a forecast came from (ADR-014).

    Attributes:
        name: The registered name.
        registry_version: Its version in the MLflow registry.
        as_of: The last day of data its fit used.
    """

    model_config = _CONTRACT

    name: HarModelName
    registry_version: PositiveInt
    as_of: date


class GarchModelRef(BaseModel):
    """The registered M2 version a forecast came from (ADR-014).

    Attributes:
        name: The registered name.
        registry_version: Its version in the MLflow registry.
        as_of: The last day of data its fit used.
    """

    model_config = _CONTRACT

    name: GarchModelName
    registry_version: PositiveInt
    as_of: date


class ServedModelRefs(BaseModel):
    """Both registered models, keyed like :class:`RVForecasts`, so no order is implied.

    Attributes:
        log_har_rv: M1's registered version.
        garch_1_1_t: M2's registered version.
    """

    model_config = _CONTRACT

    log_har_rv: HarModelRef
    garch_1_1_t: GarchModelRef


class ForecastResponse(BaseModel):
    """Body of a successful ``POST /forecast``.

    Attributes:
        symbol: The request's series.
        origin: UTC day ``t``; the forecasts use data up to its end and no later.
        target_day: UTC day ``t + 1``, whose ``RV`` is forecast.
        prereg: The pre-registration the models come from.
        forecasts: Both models' forecasts of ``RV_{t+1}``.
        models: The registered version behind each forecast.
        garch_run_days: ``L``, the consecutive complete days ending at ``t``
            that the GARCH recursion ran over. With research's own run start
            the forecast would differ by exactly ``β̂^L (σ²₀′ − σ²_research,s)``
            (ADR-014); HAR does not depend on it.
    """

    model_config = _CONTRACT

    symbol: Symbol
    origin: date
    target_day: date
    prereg: Prereg
    forecasts: RVForecasts
    models: ServedModelRefs
    garch_run_days: Annotated[int, Field(ge=BURN_IN)]

    @model_validator(mode="after")
    def require_one_day_horizon(self) -> Self:
        """Reject a target day other than ``origin + 1`` (§2, VOL-PRE-03).

        Raises:
            ValueError: If ``target_day`` is not ``origin`` plus one day.
        """
        if self.target_day != self.origin + HORIZON:
            raise ValueError("target_day must be origin + 1 day (PREREG-003 §2)")
        return self


class HealthResponse(BaseModel):
    """Body of ``GET /health``.

    Attributes:
        status: Always ``"ok"``; the endpoint answers only while the process serves.
    """

    status: Literal["ok"]


class ErrorDetail(BaseModel):
    """FastAPI's body for an ``HTTPException``: ``{"detail": "<message>"}``.

    Attributes:
        detail: Human-readable reason.
    """

    detail: str
