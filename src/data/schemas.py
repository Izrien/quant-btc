"""Data contracts for the perpetual-futures data layer (SA-0, PREREG-000 §2).

Why a schema with a *constant* column
-------------------------------------
The original defect was silent: Binance's spot (``/api/v3/klines``) and
USDⓈ-M perpetual (``/fapi/v1/klines``) responses are field-for-field
identical, so nothing in a kline DataFrame reveals which market produced it.
``PerpKlineSchema`` makes market confusion structurally impossible by
requiring a column ``market`` whose every value equals :data:`PERP_MARKET`.
A spot frame does not carry the column and fails validation on the missing
column, before any statistic is computed on it.

Every DataFrame entering ``src/stats/`` or ``src/models/signals/statarb.py``
must pass :func:`validate_perp_frame`.  The perp loaders attach the column at
fetch time; nothing else in the repo may set it.

Index convention (unchanged from the spot loader): the index is
the bar's UTC **open** time; ``close``/``high``/``low``/``volume`` are
end-of-bar quantities known only at the next bar.  Consumers lag by one bar.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.typing.pandas import Series

PERP_MARKET: str = "um_perp"
"""The only admissible value of the ``market`` column on a perp frame."""


def epoch_ms(index: pd.DatetimeIndex) -> np.ndarray:
    """Milliseconds since the epoch for every stamp, independent of index resolution.

    pandas 2 stores tz-aware indexes at nanosecond resolution; pandas 3 keeps
    the unit the data was built with (``unit="ms"`` stays ms), so
    ``index.asi8 // 10**6`` is only correct for nanoseconds. Normalising to
    nanoseconds first makes the conversion exact under both.

    Args:
        index: tz-aware ``DatetimeIndex``.

    Returns:
        ``int64`` array of ms since the epoch.
    """
    ms: np.ndarray = np.asarray(index.as_unit("ns").asi8, dtype="int64") // 10**6
    return ms


class PerpKlineSchema(pa.DataFrameModel):
    """Contract for a USDⓈ-M perpetual kline frame.

    Columns are the seven kept by the loaders plus the required constant
    ``market`` column.  Extra columns are tolerated (``strict = False``) so
    that derived fields can travel with the frame; missing or wrong-valued
    required columns are not.

    Attributes:
        open: Bar open price, strictly positive.
        high: Bar high, strictly positive and >= ``low``.
        low: Bar low, strictly positive.
        close: Bar close, strictly positive.
        volume: Base-asset volume, non-negative.
        quote_volume: Quote-asset (USDT) volume, non-negative.
        trades: Trade count, non-negative integer.
        market: Constant ``"um_perp"`` on every row.
    """

    open: Series[float] = pa.Field(gt=0)
    high: Series[float] = pa.Field(gt=0)
    low: Series[float] = pa.Field(gt=0)
    close: Series[float] = pa.Field(gt=0)
    volume: Series[float] = pa.Field(ge=0)
    quote_volume: Series[float] = pa.Field(ge=0)
    trades: Series[int] = pa.Field(ge=0)
    market: Series[str] = pa.Field(eq=PERP_MARKET)

    class Config:
        """pandera configuration: no coercion, extra columns tolerated."""

        coerce = False
        strict = False

    @pa.dataframe_check
    @classmethod
    def index_is_unique_utc_datetime(cls, df: pd.DataFrame) -> bool:
        """Index must be a unique, monotonic, tz-aware UTC DatetimeIndex."""
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
            return False
        return (
            str(idx.tz) == "UTC" and bool(idx.is_monotonic_increasing) and idx.is_unique
        )

    @pa.dataframe_check
    @classmethod
    def high_bounds_low(cls, df: pd.DataFrame) -> bool:
        """``high >= low`` on every bar."""
        return bool((df["high"] >= df["low"]).all())


def validate_perp_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate ``df`` against :class:`PerpKlineSchema` and return it.

    Args:
        df: Candidate perp kline frame.

    Returns:
        The same frame (pandera returns the validated object) if it passes.

    Raises:
        pandera.errors.SchemaError: On the first failing check — a missing
            ``market`` column (i.e. a spot frame), a wrong market value, a
            non-positive price, or a malformed index.
    """
    validated: pd.DataFrame = PerpKlineSchema.validate(df, lazy=False)
    return validated


PREMIUM_COLUMNS: list[str] = ["open", "high", "low", "close", "market"]
"""Columns of a premium-index frame: signed OHLC of the premium plus ``market``."""


class PremiumIndexSchema(pa.DataFrameModel):
    """Contract for a USDⓈ-M premium-index kline frame (``/fapi/v1/premiumIndexKlines``).

    Binance's own premium index replaces the
    perp-vs-spot proxy. The endpoint returns the 12-field kline layout with
    the volume fields at zero and ``trades`` holding the per-bar sample
    count, so only the OHLC of the premium are kept. The premium is a signed
    fraction (``(impact mid − index) / index``, e.g. ``-0.00045``), hence no
    sign bound on the price columns — the one structural difference from
    :class:`PerpKlineSchema`, which is why this is a separate contract.

    Attributes:
        open: Premium at bar open (signed fraction).
        high: Bar high, ``>= low``.
        low: Bar low.
        close: Premium at bar close (signed fraction).
        market: Constant ``"um_perp"`` on every row.
    """

    open: Series[float]
    high: Series[float]
    low: Series[float]
    close: Series[float]
    market: Series[str] = pa.Field(eq=PERP_MARKET)

    class Config:
        """pandera configuration: no coercion, extra columns tolerated."""

        coerce = False
        strict = False

    @pa.dataframe_check
    @classmethod
    def index_is_unique_utc_datetime(cls, df: pd.DataFrame) -> bool:
        """Index must be a unique, monotonic, tz-aware UTC DatetimeIndex."""
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
            return False
        return (
            str(idx.tz) == "UTC" and bool(idx.is_monotonic_increasing) and idx.is_unique
        )

    @pa.dataframe_check
    @classmethod
    def high_bounds_low(cls, df: pd.DataFrame) -> bool:
        """``high >= low`` on every bar."""
        return bool((df["high"] >= df["low"]).all())


def validate_premium_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate ``df`` against :class:`PremiumIndexSchema` and return it.

    Args:
        df: Candidate premium-index frame.

    Returns:
        The same frame if it passes.

    Raises:
        pandera.errors.SchemaError: On a missing ``market`` column, a wrong
            market value, ``high < low``, or a malformed index.
    """
    validated: pd.DataFrame = PremiumIndexSchema.validate(df, lazy=False)
    return validated


class FundingSchema(pa.DataFrameModel):
    """Contract for a funding-rate frame (PREREG-000 §2, T1-c as amended by A3).

    Attributes:
        funding_rate: Settled rate as a fraction per settlement.
        mark_price: Mark price at settlement (NaN if the API omitted it).
        funding_time_raw: Raw API stamp in ms; the index holds the 1h-snapped stamp.
        interval_hours: Derived settlement interval in force for the row (1, 2, 4 or 8; A5).
        funding_cap: Per-symbol ``adjustedFundingRateCap`` (NaN if unpublished).
        funding_floor: Per-symbol ``adjustedFundingRateFloor`` (NaN if unpublished).
        market: Constant ``"um_perp"`` on every row.
    """

    funding_rate: Series[float]
    mark_price: Series[float] = pa.Field(nullable=True)
    funding_time_raw: Series[int] = pa.Field(ge=0)
    interval_hours: Series[int] = pa.Field(isin=[1, 2, 4, 8])
    funding_cap: Series[float] = pa.Field(nullable=True)
    funding_floor: Series[float] = pa.Field(nullable=True)
    market: Series[str] = pa.Field(eq=PERP_MARKET)

    class Config:
        """pandera configuration: no coercion, extra columns tolerated."""

        coerce = False
        strict = False

    @pa.dataframe_check
    @classmethod
    def index_is_unique_utc_hour_boundaries(cls, df: pd.DataFrame) -> bool:
        """Unique, monotonic, tz-aware UTC index with every stamp on a 1h boundary."""
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
            return False
        on_hour = bool((epoch_ms(idx) % 3_600_000 == 0).all())
        return (
            str(idx.tz) == "UTC"
            and bool(idx.is_monotonic_increasing)
            and idx.is_unique
            and on_hour
        )


def validate_funding_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate ``df`` against :class:`FundingSchema` and return it.

    Raises:
        pandera.errors.SchemaError: On the first failing check.
    """
    validated: pd.DataFrame = FundingSchema.validate(df, lazy=False)
    return validated
