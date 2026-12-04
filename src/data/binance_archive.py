"""Archive fallback for USDⓈ-M perpetual klines (PREREG-000 A4, §0 source).

Binance REST answers ``-1121 Invalid symbol`` for symbols that went through
settlement, so their history is reachable only through the bulk archive at
``https://data.binance.vision``. A recorded check established exact equality between
REST and archive bars, so this is the same data through a second transport,
not a second source. Rows are reshaped into the 12-field API layout and go
through the same :func:`src.data.binance_client._raw_klines_to_df` path and
the same :class:`~src.data.schemas.PerpKlineSchema` as the REST loader.

Archive quirks handled here: newer daily files carry a header row; some carry
microsecond ``open_time`` stamps (normalised to ms).
"""

from __future__ import annotations

import csv
import io
import logging
import zipfile
from collections.abc import Callable
from datetime import date, timedelta

import pandas as pd
import requests

from src.data.binance_client import _raw_klines_to_df, _to_ms, _with_retry
from src.data.schemas import PERP_MARKET, validate_perp_frame

logger = logging.getLogger(__name__)

ARCHIVE_BASE = "https://data.binance.vision/data/futures/um/daily/klines"
MONTHLY_ARCHIVE_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
_HTTP_TIMEOUT_S = 30
_HTTP_NOT_FOUND = 404
_MICROSECOND_MAGNITUDE = 10**14
"""Stamps above this are microseconds (ms stamps stay below 10^13 until 2286)."""
_KLINE_FIELDS = 12

DownloadFn = Callable[[str, str, date], bytes | None]
"""``download(symbol, interval, day) -> zip bytes, or None if the archive has no file``."""


def archive_url(symbol: str, interval: str, day: date) -> str:
    """``<base>/<SYMBOL>/<interval>/<SYMBOL>-<interval>-<YYYY-MM-DD>.zip``."""
    return (
        f"{ARCHIVE_BASE}/{symbol}/{interval}/{symbol}-{interval}-{day.isoformat()}.zip"
    )


def monthly_archive_url(symbol: str, interval: str, day: date) -> str:
    """``<monthly base>/<SYMBOL>/<interval>/<SYMBOL>-<interval>-<YYYY-MM>.zip`` for ``day``'s month."""
    return (
        f"{MONTHLY_ARCHIVE_BASE}/{symbol}/{interval}/"
        f"{symbol}-{interval}-{day.strftime('%Y-%m')}.zip"
    )


def _download(url: str, what: str) -> bytes | None:
    def _get() -> requests.Response:
        resp = requests.get(url, timeout=_HTTP_TIMEOUT_S)
        if resp.status_code == _HTTP_NOT_FOUND:
            return resp
        resp.raise_for_status()
        return resp

    resp = _with_retry(_get, what)
    if resp.status_code == _HTTP_NOT_FOUND:
        return None
    return bytes(resp.content)


def download_monthly_zip(symbol: str, interval: str, day: date) -> bytes | None:
    """Fetch the monthly archive zip covering ``day`` (A5 fallback for absent daily files).

    Args:
        symbol: Perpetual symbol.
        interval: Kline interval, e.g. ``"1h"``.
        day: Any UTC day of the wanted month.

    Returns:
        Zip bytes, or ``None`` when the archive answers 404.
    """
    return _download(
        monthly_archive_url(symbol, interval, day),
        f"archive monthly {symbol} {day.strftime('%Y-%m')}",
    )


def rows_for_day(rows: list[list], day: date) -> list[list]:
    """Rows (as from :func:`rows_from_zip`) whose ``open_time`` falls on ``day`` (UTC)."""
    lo = int(pd.Timestamp(day, tz="UTC").value // 10**6)
    hi = lo + 24 * 3600 * 1000
    return [r for r in rows if lo <= int(r[0]) < hi]


def download_daily_zip(symbol: str, interval: str, day: date) -> bytes | None:
    """Fetch one daily archive zip, with the client's bounded retry.

    Args:
        symbol: Perpetual symbol.
        interval: Kline interval, e.g. ``"1h"``.
        day: UTC day.

    Returns:
        Zip bytes, or ``None`` when the archive answers 404 (no file for that
        day — before listing, after delisting, or an archive outage).

    Raises:
        requests.HTTPError: On any non-404 HTTP error after retries.
    """
    return _download(
        archive_url(symbol, interval, day), f"archive {symbol} {day.isoformat()}"
    )


def rows_from_zip(payload: bytes) -> list[list]:
    """Parse a daily archive zip into 12-field rows shaped like the REST response.

    Args:
        payload: Zip bytes holding one CSV.

    Returns:
        List of rows ``[open_time_ms, open, high, low, close, volume,
        close_time_ms, quote_volume, trades, taker_buy_base, taker_buy_quote,
        ignore]`` with numeric fields as strings, as the API returns them.
    """
    zf = zipfile.ZipFile(io.BytesIO(payload))
    text = zf.read(zf.namelist()[0]).decode("utf-8")
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    if rows and not rows[0][0].strip().lstrip("-").isdigit():
        rows = rows[1:]  # header row on newer files
    out: list[list] = []
    for r in rows:
        row: list[object] = list(r[:_KLINE_FIELDS])
        open_ms = int(r[0])
        close_ms = int(r[6])
        if open_ms > _MICROSECOND_MAGNITUDE:
            open_ms //= 1000
            close_ms //= 1000
        row[0], row[6] = open_ms, close_ms
        out.append(row)
    return out


def get_perp_klines_archive(
    symbol: str,
    interval: str,
    start: str,
    end: str | None = None,
    *,
    download: DownloadFn = download_daily_zip,
    download_monthly: DownloadFn = download_monthly_zip,
) -> pd.DataFrame:
    """Fetch perp klines from the archive for ``[start, end]``, validated.

    Same call shape as :func:`src.data.binance_client.get_perp_klines`. A day
    whose daily file is absent is taken from the month's file (PREREG-000
    A5, admitted on the recorded daily-vs-monthly equality check); the
    monthly file is fetched at most once per month. Days absent from both
    are skipped and logged; the completeness log attributes the gaps.

    Args:
        symbol: Perpetual symbol.
        interval: Kline interval, e.g. ``"1h"``.
        start: Start date string (UTC), inclusive.
        end: End date string (UTC), inclusive of the bar opening at that
            instant; ``None`` means through today.
        download: Daily-zip fetcher; injectable so tests run on the committed
            fixture without the network.
        download_monthly: Monthly-zip fetcher used when the daily file is
            absent; injectable likewise.

    Returns:
        Validated perp frame with the ``market`` column (may be empty).
    """
    start_ts = pd.Timestamp(start, tz="UTC")
    end_ts = pd.Timestamp(end, tz="UTC") if end else pd.Timestamp.now(tz="UTC")
    if end_ts.tzinfo is None:
        end_ts = end_ts.tz_localize("UTC")
    if start_ts.tzinfo is None:
        start_ts = start_ts.tz_localize("UTC")
    rows: list[list] = []
    missing_days = 0
    from_monthly = 0
    monthly_cache: dict[tuple[int, int], list[list] | None] = {}
    day = start_ts.date()
    while day <= end_ts.date():
        payload = download(symbol, interval, day)
        if payload is not None:
            rows.extend(rows_from_zip(payload))
        else:
            key = (day.year, day.month)
            if key not in monthly_cache:
                monthly = download_monthly(symbol, interval, day)
                monthly_cache[key] = (
                    rows_from_zip(monthly) if monthly is not None else None
                )
            month_rows = monthly_cache[key]
            day_rows = rows_for_day(month_rows, day) if month_rows is not None else []
            if day_rows:
                rows.extend(day_rows)
                from_monthly += 1
            else:
                missing_days += 1
        day += timedelta(days=1)
    df = _raw_klines_to_df(rows)
    if not df.empty:
        lo, hi = _to_ms(start), _to_ms(end) if end else None
        mask = df.index >= pd.Timestamp(lo, unit="ms", tz="UTC")
        if hi is not None:
            mask &= df.index <= pd.Timestamp(hi, unit="ms", tz="UTC")
        df = df.loc[mask]
    df["market"] = PERP_MARKET
    logger.info(
        "archive %s %s: %d rows from %s to %s (%d days from monthly files, %d days absent)",
        symbol,
        interval,
        len(df),
        start_ts.date(),
        end_ts.date(),
        from_monthly,
        missing_days,
    )
    return validate_perp_frame(df)
