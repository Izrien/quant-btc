"""Binance market data client with local parquet caching.

This module handles fetching historical kline (candlestick) data from the
Binance REST API, with automatic pagination and local parquet caching for
fast repeat access.

Why parquet caching?
    A full BTC/USDT hourly history (~70k+ rows from 2017) takes several
    minutes to paginate through the API (1000 rows per request). Caching
    locally means the first fetch is slow, but every subsequent call is
    instant — and your notebooks work offline.

Why per-call client instantiation?
    Each public function creates its own ``Client`` instance. This avoids
    hidden module-level state, makes testing straightforward (mock at the
    call site), and keeps import-time side effects to zero. The connection
    overhead per call is negligible for the batch-fetch pattern used here.

Usage:
    from src.data.binance_client import get_klines

    df = get_klines("BTCUSDT", "1h", start="2017-08-17")
    df["close"].plot(title="BTC/USDT Hourly Close")

Module location: ``src/data/binance_client.py``
"""

from __future__ import annotations

import pathlib
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import pandas as pd
import requests
from binance.client import Client
from binance.exceptions import BinanceAPIException

from src.data.schemas import (
    PERP_MARKET,
    PREMIUM_COLUMNS,
    epoch_ms,
    validate_funding_frame,
    validate_perp_frame,
    validate_premium_frame,
)
from src.utils.config import PATHS
from src.utils.logging import get_logger

logger = get_logger(__name__)

_T = TypeVar("_T")

# ── Column schema ────────────────────────────────────────────────────────
# Binance returns 12 fields per kline. We keep the 8 that matter for
# statistical analysis and research. The rest (close_time,
# taker_buy_base_vol, taker_buy_quote_vol, ignore) are dropped.

_KLINE_COLUMNS: list[str] = [
    "open_time",  # ms timestamp — will become the DatetimeIndex
    "open",
    "high",
    "low",
    "close",
    "volume",  # base asset volume (BTC)
    "close_time",  # dropped after parsing
    "quote_volume",  # quote asset volume (USDT) — more meaningful for $
    "trades",  # number of trades in the candle
    "taker_buy_base",  # dropped
    "taker_buy_quote",  # dropped
    "ignore",  # dropped
]

_KEEP_COLUMNS: list[str] = [
    "open",
    "high",
    "low",
    "close",
    "volume",
    "quote_volume",
    "trades",
]

# Dtypes for the columns we keep. Explicit casting prevents silent bugs
# from Binance returning strings for numeric fields.
_DTYPES: dict[str, str] = {
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "float64",
    "quote_volume": "float64",
    "trades": "int64",
}


# ── Private helpers ──────────────────────────────────────────────────────


def _create_client() -> Client:
    """Create a Binance API client with no credentials.

    Only public endpoints (``get_klines``) are exercised by this module,
    so the client is built without a key or a secret: reproducing the
    research needs no exchange account. Binance checks a key only when a
    request is *signed*, and nothing in this module signs.

    Returns:
        ``binance.client.Client`` instance with no credentials.
    """
    # ``Client.__init__`` pings the API (DNS + TLS warm-up); that ping is a
    # network call like any other and can fail with a
    # ConnectionResetError inside the constructor, so it is retried.
    return _with_retry(Client, "Client()")


# ── Bounded retry ────────────────────────────────────────────────────────
#
# Transient failures (connection resets, read timeouts, 5xx, 429) are retried
# with exponential backoff; everything else propagates on the first attempt.
# HTTP 418 is Binance's IP ban: retrying extends the ban, so it never retries.

_RETRY_MAX_ATTEMPTS: int = 5
"""Total attempts per call, the first one included."""

_RETRY_BASE_S: float = 1.0
"""Backoff for retry ``k`` (0-based) is ``min(_RETRY_BASE_S · 2**k, _RETRY_CAP_S)``."""

_RETRY_CAP_S: float = 30.0

_RETRY_JITTER_S: float = 1.0
"""Uniform jitter in ``[0, _RETRY_JITTER_S)`` added to every backoff step."""

_HTTP_IP_BANNED: int = 418
_HTTP_TOO_MANY_REQUESTS: int = 429
_HTTP_SERVER_ERROR_MIN: int = 500

_TRANSIENT_ERRORS: tuple[type[Exception], ...] = (
    requests.exceptions.ConnectionError,
    requests.exceptions.ReadTimeout,
)

_jitter = random.Random()
"""Jitter only spreads retry timing across processes; it never touches data,
so it is deliberately unseeded."""


def _backoff_s(retry_index: int) -> float:
    """Sleep before retry ``retry_index`` (0-based): ``min(1·2^k, 30) + U[0, 1)``.

    Args:
        retry_index: Number of failed attempts so far minus one.

    Returns:
        Seconds to sleep.
    """
    return min(_RETRY_BASE_S * 2.0**retry_index, _RETRY_CAP_S) + _jitter.uniform(
        0.0, _RETRY_JITTER_S
    )


def _retry_after_s(exc: BinanceAPIException) -> float | None:
    """``Retry-After`` header of a 429 response in seconds, or ``None`` if absent."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    value = headers.get("Retry-After")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _with_retry(call: Callable[[], _T], what: str) -> _T:
    """Run ``call`` with a bounded retry on transient failures.

    Policy (up to :data:`_RETRY_MAX_ATTEMPTS` attempts in total):

    * ``requests`` ``ConnectionError`` / ``ReadTimeout`` and HTTP 5xx: retry
      after :func:`_backoff_s`.
    * HTTP 429: sleep for the ``Retry-After`` header (the backoff step if
      the header is absent), then retry; counts toward the attempt limit.
    * HTTP 418 (IP ban): raise immediately, logging the ban duration.
    * Any other 4xx, or any other exception: raise immediately.

    On the final attempt the original exception propagates unchanged.

    Args:
        call: Zero-argument callable performing one request.
        what: Short label for the log line (endpoint and symbol).

    Returns:
        Whatever ``call`` returns.
    """
    for attempt in range(1, _RETRY_MAX_ATTEMPTS + 1):
        try:
            return call()
        except _TRANSIENT_ERRORS as exc:
            if attempt == _RETRY_MAX_ATTEMPTS:
                raise
            delay = _backoff_s(attempt - 1)
            cause = f"{type(exc).__name__}: {exc}"
        except BinanceAPIException as exc:
            status = exc.status_code
            if status == _HTTP_IP_BANNED:
                logger.error(
                    "%s: HTTP 418 IP ban, not retrying (Retry-After=%s s; %s)",
                    what,
                    _retry_after_s(exc),
                    exc.message,
                )
                raise
            if status == _HTTP_TOO_MANY_REQUESTS:
                if attempt == _RETRY_MAX_ATTEMPTS:
                    raise
                header = _retry_after_s(exc)
                delay = header if header is not None else _backoff_s(attempt - 1)
                cause = f"HTTP 429 (Retry-After={header})"
            elif status >= _HTTP_SERVER_ERROR_MIN:
                if attempt == _RETRY_MAX_ATTEMPTS:
                    raise
                delay = _backoff_s(attempt - 1)
                cause = f"HTTP {status}: {exc.message}"
            else:
                raise
        logger.warning(
            "%s: attempt %d/%d failed (%s); retrying in %.1f s",
            what,
            attempt,
            _RETRY_MAX_ATTEMPTS,
            cause,
            delay,
        )
        time.sleep(delay)
    raise AssertionError("unreachable: loop returns or raises")  # pragma: no cover


def _to_ms(date_str: str) -> int:
    """Convert a date string to millisecond Unix timestamp.

    Accepts any format ``pd.Timestamp`` understands: 'YYYY-MM-DD',
    'YYYY-MM-DD HH:MM:SS', ISO 8601, etc.

    Args:
        date_str: Human-readable date string.

    Returns:
        Milliseconds since Unix epoch (what Binance expects).

    Examples:
        >>> _to_ms("2017-08-17")
        1502928000000
    """
    # .value is nanoseconds → divide by 10**6 for milliseconds
    return int(pd.Timestamp(date_str, tz="UTC").value // 10**6)


def _raw_klines_to_df(raw: list[list]) -> pd.DataFrame:
    """Convert raw Binance API response to a clean DataFrame.

    This function handles the messy part: Binance returns a list of lists
    where every value is a string. We assign column names, cast types,
    set the DatetimeIndex, and drop unnecessary columns — all in one place.

    Args:
        raw: List of kline lists from Binance API.

    Returns:
        Cleaned DataFrame with DatetimeIndex on ``open_time``.
    """
    df = pd.DataFrame(raw, columns=_KLINE_COLUMNS)

    # Convert open_time from ms int (Binance returns as int already in
    # get_historical_klines, but as string from get_klines — be safe)
    df["open_time"] = pd.to_datetime(
        pd.to_numeric(df["open_time"]), unit="ms", utc=True
    )
    # LATENT CONVENTION (documented): the index is the bar's
    # OPEN time, but each row's close/high/low/volume are END-of-bar
    # quantities — the value indexed at t is only known at t+1h.
    # Consumers MUST lag by one bar before acting (the backtest engine's
    # shift(1) does this); close_time is dropped below, so this comment is
    # the only in-code record of the convention.
    df = df.set_index("open_time")

    # Keep only the columns we need
    df = df[_KEEP_COLUMNS]

    # Cast types — Binance returns strings for all numeric fields
    for col, dtype in _DTYPES.items():
        df[col] = df[col].astype(dtype)

    return df


def _cache_path(symbol: str, interval: str) -> pathlib.Path:
    """Build the parquet cache file path for a symbol/interval pair.

    Args:
        symbol: Trading pair, e.g. ``"BTCUSDT"``.
        interval: Candle interval, e.g. ``"1h"``.

    Returns:
        ``pathlib.Path`` to the cache file.
    """
    return PATHS.raw_data / f"{symbol}_{interval}.parquet"


def _fetch_all_klines(
    client: Client,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Paginate through Binance API to fetch all klines in a date range.

    Binance returns a maximum of 1000 candles per request. This function
    loops, advancing the start time after each batch, until it reaches
    ``end_ms`` or runs out of data.

    Why sleep between requests?
        Binance rate-limits at 1200 requests/minute. A 70k-row fetch
        needs ~70 requests — well within limits. But a 100ms pause per
        request costs only ~7 seconds total and avoids any risk of a
        429 response that would require retry logic.

    Args:
        client: Authenticated Binance client.
        symbol: Trading pair, e.g. ``"BTCUSDT"``.
        interval: Candle interval, e.g. ``"1h"``.
        start_ms: Start time in ms since epoch.
        end_ms: End time in ms since epoch. ``None`` means up to now.

    Returns:
        DataFrame with all fetched klines, or empty DataFrame if no data.
    """
    all_chunks: list[list[list]] = []
    current_start = start_ms
    request_count = 0

    while True:
        # Build API call kwargs — only include endTime if specified
        kwargs: dict = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "limit": 1000,
        }
        if end_ms is not None:
            kwargs["endTime"] = end_ms

        chunk = client.get_klines(**kwargs)
        request_count += 1

        if not chunk:
            logger.debug("No more data returned after %d requests", request_count)
            break

        all_chunks.extend(chunk)

        # Advance to 1ms after the last candle's open_time.
        # Why +1? To avoid re-fetching the last candle of the previous batch.
        # Why open_time (index 0)? It's the canonical timestamp for the row.
        last_open_time_ms = int(chunk[-1][0])
        current_start = last_open_time_ms + 1

        # If we got fewer than 1000 rows, we've reached the end
        if len(chunk) < 1000:
            logger.debug("Final batch: %d rows (< 1000). Fetch complete.", len(chunk))
            break

        # If end_ms is set and we've passed it, stop
        if end_ms is not None and current_start >= end_ms:
            break

        # Conservative rate limiting — 100ms between requests
        time.sleep(0.1)

        # Progress logging every 10 requests (~10k rows)
        if request_count % 10 == 0:
            logger.info(
                "Fetching %s %s: %d requests, ~%d rows so far",
                symbol,
                interval,
                request_count,
                len(all_chunks),
            )

    if not all_chunks:
        logger.warning("No kline data returned for %s %s", symbol, interval)
        return pd.DataFrame()

    logger.info(
        "Fetched %s %s: %d rows in %d API requests",
        symbol,
        interval,
        len(all_chunks),
        request_count,
    )
    return _raw_klines_to_df(all_chunks)


# ── Public API ───────────────────────────────────────────────────────────


def get_klines(
    symbol: str,
    interval: str,
    start: str,
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch historical kline data with automatic parquet caching.

    On first call, fetches the full range from Binance API and caches
    locally. Subsequent calls read from cache and only fetch new data
    since the last cached timestamp (incremental update).

    Args:
        symbol: Trading pair, e.g. ``"BTCUSDT"``.
        interval: Candle interval, e.g. ``"1h"``, ``"1d"``, ``"15m"``.
        start: Start date as a string, e.g. ``"2017-08-17"``.
        end: End date string. ``None`` means up to the current time.
        use_cache: If ``True``, read from / write to local parquet cache.
            Set ``False`` to force a full re-fetch from the API.

    Returns:
        DataFrame with DatetimeIndex (``open_time``, UTC) and columns:
        ``open``, ``high``, ``low``, ``close``, ``volume``,
        ``quote_volume``, ``trades``.

    Examples:
        >>> df = get_klines("BTCUSDT", "1h", start="2017-08-17")
        >>> df.shape
        (70000+, 7)
    """
    cache_file = _cache_path(symbol, interval)
    start_ms = _to_ms(start)
    end_ms = _to_ms(end) if end is not None else None

    # ── Try cache first ──────────────────────────────────────────────
    if use_cache and cache_file.exists():
        cached_df = pd.read_parquet(cache_file)
        cached_df.index = (
            cached_df.index.tz_localize("UTC")
            if cached_df.index.tz is None
            else cached_df.index
        )
        cached_end_ms = int(cached_df.index.max().value // 10**6)

        # Check if cache fully covers the requested range
        target_end_ms = (
            end_ms
            if end_ms is not None
            else int(pd.Timestamp.now(tz="UTC").value // 10**6)
        )

        if cached_end_ms >= target_end_ms:
            logger.info(
                "Cache hit for %s %s — %d rows, fully covers request",
                symbol,
                interval,
                len(cached_df),
            )
            return _filter_range(cached_df, start_ms, end_ms)

        # Cache is stale — fetch only the missing portion
        logger.info(
            "Cache partial for %s %s — fetching from %s onward",
            symbol,
            interval,
            pd.Timestamp(cached_end_ms + 1, unit="ms", tz="UTC"),
        )
        client = _create_client()
        new_data = _fetch_all_klines(
            client,
            symbol,
            interval,
            start_ms=cached_end_ms + 1,
            end_ms=end_ms,
        )

        if not new_data.empty:
            combined = pd.concat([cached_df, new_data])
            combined = combined[~combined.index.duplicated(keep="last")]
            combined = combined.sort_index()
            _save_cache(combined, cache_file)
            return _filter_range(combined, start_ms, end_ms)

        return _filter_range(cached_df, start_ms, end_ms)

    # ── No cache — full fetch ────────────────────────────────────────
    logger.info("No cache for %s %s — starting full fetch", symbol, interval)
    PATHS.ensure_dirs()  # make sure data/raw/ exists

    client = _create_client()
    df = _fetch_all_klines(client, symbol, interval, start_ms, end_ms)

    if not df.empty and use_cache:
        _save_cache(df, cache_file)

    return df


def _filter_range(
    df: pd.DataFrame,
    start_ms: int,
    end_ms: int | None,
) -> pd.DataFrame:
    """Filter a DataFrame to a timestamp range.

    Args:
        df: DataFrame with DatetimeIndex in UTC.
        start_ms: Start time in ms since epoch (inclusive).
        end_ms: End time in ms since epoch (inclusive). ``None`` = no upper bound.

    Returns:
        Filtered DataFrame.
    """
    start_ts = pd.Timestamp(start_ms, unit="ms", tz="UTC")
    mask = df.index >= start_ts

    if end_ms is not None:
        end_ts = pd.Timestamp(end_ms, unit="ms", tz="UTC")
        mask = mask & (df.index <= end_ts)

    return df.loc[mask]


def _save_cache(df: pd.DataFrame, path: pathlib.Path) -> None:
    """Save DataFrame to parquet cache with logging.

    Args:
        df: DataFrame to cache.
        path: Target file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow")
    logger.info("Cache saved: %s (%d rows)", path.name, len(df))


# ── USDⓈ-M perpetual futures (SA-0, PREREG-000 §2) ────────────────────────
#
# Separate functions, separate storage, NOT a flag on get_klines:
#   - get_klines keeps its spot semantics for the ~20 notebook call sites
#     that are a dated historical record.
#   - /api/v3/klines (spot) and /fapi/v1/klines (perp) return identical
#     12-column rows, so a boolean flag would preserve the silence that
#     caused the original market-identity error. These functions attach the
#     constant ``market == "um_perp"`` column and validate it, so a perp
#     frame is distinguishable from a spot frame by construction.
#   - No parquet cache here. Storage under data/perp/um/<SYMBOL>/ is the
#     loaders' job (src/data/perp_loader.py, funding_loader.py), so the path
#     encodes the market too.

_FUTURES_KLINE_LIMIT: int = 1500
"""Max rows per /fapi/v1/klines request (verified empirically: 1500 returned)."""

_FUNDING_LIMIT: int = 1000
"""Requested rows per /fapi/v1/fundingRate call; the API may return fewer."""

_HOUR_MS: int = 3600 * 1000
"""Funding stamps snap to the nearest 1h boundary (PREREG-000 A3): intervals
are per symbol and change over a symbol's life (1h / 4h / 8h), so no fixed
settlement grid is assumed anywhere."""

_FUNDING_JITTER_TOLERANCE_MS: int = 60_000
"""Raw ``fundingTime`` stamps carry ms jitter (e.g. …200001). Anything further
than this from a 1h boundary is not jitter and raises."""

_DEFAULT_FUNDING_INTERVAL_HOURS: int = 8
"""Interval for symbols absent from /fapi/v1/fundingInfo (default config)."""

_ALLOWED_INTERVALS_H: tuple[int, ...] = (1, 2, 4, 8)
"""Settlement intervals Binance runs (PREREG-000 A3/A4; 2h admitted by A5)."""

_REQUEST_PAUSE_S: float = 0.1

FUNDING_COLUMNS: list[str] = [
    "funding_rate",
    "mark_price",
    "funding_time_raw",
    "interval_hours",
    "funding_cap",
    "funding_floor",
    "market",
]


def _paginate_klines(
    call: Callable[..., list],
    what: str,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Paginate a kline-shaped futures endpoint over a date range.

    Shared by ``/fapi/v1/klines`` and ``/fapi/v1/premiumIndexKlines``, which
    return the same 12-field rows. Page size is :data:`_FUTURES_KLINE_LIMIT`;
    the loop stops when a page comes back shorter than that, when ``end_ms``
    is passed, or when the API returns nothing. Every request goes through
    :func:`_with_retry`.

    Args:
        call: Client method taking the kline query kwargs.
        what: Endpoint label for logs, e.g. ``"futures_klines"``.
        symbol: USDⓈ-M perpetual symbol, e.g. ``"BTCUSDT"``.
        interval: Kline interval, e.g. ``"1h"``.
        start_ms: Start open_time in ms since epoch (inclusive).
        end_ms: End open_time in ms since epoch (inclusive); ``None`` = now.

    Returns:
        Kline frame from :func:`_raw_klines_to_df` (no ``market`` column yet),
        or an empty frame if the API returned nothing.
    """
    all_chunks: list[list] = []
    current_start = start_ms
    request_count = 0

    while True:
        kwargs: dict = {
            "symbol": symbol,
            "interval": interval,
            "startTime": current_start,
            "limit": _FUTURES_KLINE_LIMIT,
        }
        if end_ms is not None:
            kwargs["endTime"] = end_ms

        chunk = _with_retry(lambda: call(**kwargs), f"{what} {symbol}")
        request_count += 1
        if not chunk:
            break

        all_chunks.extend(chunk)
        last_open_time_ms = int(chunk[-1][0])
        current_start = last_open_time_ms + 1

        if len(chunk) < _FUTURES_KLINE_LIMIT:
            break
        if end_ms is not None and current_start >= end_ms:
            break
        time.sleep(_REQUEST_PAUSE_S)

    if not all_chunks:
        logger.warning("No %s data returned for %s %s", what, symbol, interval)
        return _raw_klines_to_df([])

    logger.info(
        "Fetched %s %s %s: %d rows in %d API requests",
        what,
        symbol,
        interval,
        len(all_chunks),
        request_count,
    )
    return _raw_klines_to_df(all_chunks)


def _fetch_all_futures_klines(
    client: Client,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Paginate ``GET /fapi/v1/klines`` over a date range.

    Mirrors :func:`_fetch_all_klines` for the perp endpoint. Kept separate on
    purpose so the spot path is untouched (PREREG-000 §2). See
    :func:`_paginate_klines` for the loop.

    Args:
        client: ``binance.client.Client`` (public endpoint, no signing).
        symbol: USDⓈ-M perpetual symbol, e.g. ``"BTCUSDT"``.
        interval: Kline interval, e.g. ``"1h"``.
        start_ms: Start open_time in ms since epoch (inclusive).
        end_ms: End open_time in ms since epoch (inclusive); ``None`` = now.

    Returns:
        Kline frame from :func:`_raw_klines_to_df` (no ``market`` column yet),
        or an empty frame if the API returned nothing.
    """
    return _paginate_klines(
        client.futures_klines, "futures_klines", symbol, interval, start_ms, end_ms
    )


def _fetch_all_premium_index_klines(
    client: Client,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int | None = None,
) -> pd.DataFrame:
    """Paginate ``GET /fapi/v1/premiumIndexKlines`` over a date range.

    Args:
        client: ``binance.client.Client`` (public endpoint, no signing).
        symbol: USDⓈ-M perpetual symbol.
        interval: Kline interval, e.g. ``"1h"``.
        start_ms: Start open_time in ms since epoch (inclusive).
        end_ms: End open_time in ms since epoch (inclusive); ``None`` = now.

    Returns:
        Raw 12-field frame from :func:`_raw_klines_to_df`; the volume fields
        are zero on this endpoint and are dropped by the caller.
    """
    return _paginate_klines(
        client.futures_premium_index_klines,
        "premiumIndexKlines",
        symbol,
        interval,
        start_ms,
        end_ms,
    )


def get_perp_klines(
    symbol: str,
    interval: str,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch USDⓈ-M perpetual klines (``GET /fapi/v1/klines``), validated.

    This is the perp counterpart of :func:`get_klines`. It does **not**
    cache; persist through ``src/data/perp_loader.py`` so that storage lives
    under ``data/perp/um/`` and the path encodes the market.

    Args:
        symbol: Perpetual symbol, e.g. ``"BTCUSDT"``.
        interval: Kline interval, e.g. ``"1h"``.
        start: Start date string (UTC), e.g. ``"2024-01-01"``.
        end: End date string (UTC), inclusive of the bar opening at that
            instant; ``None`` means up to now.

    Returns:
        DataFrame with UTC ``open_time`` index and columns ``open``,
        ``high``, ``low``, ``close``, ``volume``, ``quote_volume``,
        ``trades``, ``market`` (constant ``"um_perp"``). Validated against
        :class:`src.data.schemas.PerpKlineSchema`.

    Raises:
        pandera.errors.SchemaError: If the fetched frame violates the
            contract (should not happen for a well-formed API response).
    """
    client = _create_client()
    df = _fetch_all_futures_klines(
        client, symbol, interval, _to_ms(start), _to_ms(end) if end else None
    )
    df["market"] = PERP_MARKET
    return validate_perp_frame(df)


def get_premium_index_klines(
    symbol: str,
    interval: str,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch premium-index klines (``GET /fapi/v1/premiumIndexKlines``), validated.

    Same call shape and pagination as
    :func:`get_perp_klines`; storage is the loader's job
    (``src/data/premium_loader.py``, under ``data/perp/um/``).

    Args:
        symbol: Perpetual symbol, e.g. ``"BTCUSDT"``.
        interval: Kline interval, e.g. ``"1h"``.
        start: Start date string (UTC).
        end: End date string (UTC), inclusive of the bar opening at that
            instant; ``None`` means up to now.

    Returns:
        DataFrame with UTC ``open_time`` index and columns ``open``, ``high``,
        ``low``, ``close`` (signed premium fractions) and ``market``
        (constant ``"um_perp"``), validated against
        :class:`src.data.schemas.PremiumIndexSchema`.
    """
    client = _create_client()
    raw = _fetch_all_premium_index_klines(
        client, symbol, interval, _to_ms(start), _to_ms(end) if end else None
    )
    df = raw[["open", "high", "low", "close"]].copy()
    df["market"] = PERP_MARKET
    return validate_premium_frame(df[PREMIUM_COLUMNS])


# ── Funding (PREREG-000 §2, T1-c as amended by A3) ────────────────────────


@dataclass(frozen=True)
class FundingInfo:
    """Per-symbol funding configuration from ``GET /fapi/v1/fundingInfo``.

    Attributes:
        interval_hours: Current settlement interval (1, 4 or 8). Symbols
            absent from the endpoint use the default of 8.
        cap: ``adjustedFundingRateCap`` as a fraction per settlement, or NaN
            if the symbol is absent from the endpoint.
        floor: ``adjustedFundingRateFloor`` likewise.
        listed: Whether the symbol appeared in the endpoint response.
    """

    interval_hours: int
    cap: float
    floor: float
    listed: bool


def fetch_funding_info(client: Client, symbol: str) -> FundingInfo:
    """Current funding interval, cap and floor for ``symbol``.

    ``python-binance`` 1.0.35 has no wrapper for this endpoint, so the
    client's futures request path is used directly. Symbols not listed by
    the endpoint run the default configuration (8h; cap/floor unpublished).

    Args:
        client: ``binance.client.Client``.
        symbol: Perpetual symbol.

    Returns:
        :class:`FundingInfo`.
    """
    rows = _with_retry(
        lambda: client._request_futures_api("get", "fundingInfo"),
        f"fundingInfo {symbol}",
    )
    for row in rows:
        if row.get("symbol") == symbol:
            return FundingInfo(
                interval_hours=int(row["fundingIntervalHours"]),
                cap=float(row["adjustedFundingRateCap"]),
                floor=float(row["adjustedFundingRateFloor"]),
                listed=True,
            )
    return FundingInfo(
        interval_hours=_DEFAULT_FUNDING_INTERVAL_HOURS,
        cap=float("nan"),
        floor=float("nan"),
        listed=False,
    )


def _snap_to_hour(raw_ms: pd.Series) -> pd.Series:
    """Snap raw ``fundingTime`` stamps to the nearest 1h boundary (A3).

    Args:
        raw_ms: Integer ms stamps as returned by the API.

    Returns:
        Integer ms stamps that are exact multiples of 1h.

    Raises:
        ValueError: If any stamp is further than
            :data:`_FUNDING_JITTER_TOLERANCE_MS` from a 1h boundary — that is
            a data problem, not jitter, and must not be silently rounded.
    """
    nearest = ((raw_ms + _HOUR_MS // 2) // _HOUR_MS) * _HOUR_MS
    offset = (raw_ms - nearest).abs()
    if bool((offset > _FUNDING_JITTER_TOLERANCE_MS).any()):
        worst = int(offset.max())
        raise ValueError(
            f"fundingTime is {worst} ms from a 1h boundary "
            f"(tolerance {_FUNDING_JITTER_TOLERANCE_MS} ms); refusing to round."
        )
    return nearest.astype("int64")


def derive_interval_hours(stamps_ms: pd.Series) -> pd.Series:
    """Per-row settlement interval: hours to the next stamp, transition-aware (A4).

    A row's interval is the difference to the next stamp. At an interval
    migration the last stamp of the old grid is followed by a *transition*
    difference that is not itself an interval (PREREG-000 A4: e.g. 0GUSDT
    1h→4h on 2026-02-15, 02:00 → 04:00 = 2 h); such a row keeps the interval
    of the segment it belongs to, i.e. the previous row's. The last row takes
    the difference from the previous stamp.

    Args:
        stamps_ms: Sorted, de-duplicated 1h-boundary stamps in ms.

    Returns:
        Int64 series of interval hours, same index as ``stamps_ms``, every
        value in :data:`_ALLOWED_INTERVALS_H` when the input satisfies A4. A
        single-row input has no neighbour and gets
        :data:`_DEFAULT_FUNDING_INTERVAL_HOURS`.
    """
    if len(stamps_ms) < 2:
        return pd.Series(
            [_DEFAULT_FUNDING_INTERVAL_HOURS] * len(stamps_ms),
            index=stamps_ms.index,
            dtype="int64",
        )
    diffs = stamps_ms.diff().shift(-1)  # to next stamp
    diffs.iloc[-1] = stamps_ms.iloc[-1] - stamps_ms.iloc[-2]  # last: from previous
    hours = (diffs // _HOUR_MS).astype("int64")
    is_interval = hours.isin(_ALLOWED_INTERVALS_H)
    # A transition row (difference not an interval) belongs to the segment
    # before it; carry the previous interval forward. A leading transition has
    # no previous segment and takes the next interval instead.
    carried = hours.where(is_interval).ffill().bfill()
    return carried.astype("int64")


def _funding_records_to_df(records: list[dict], info: FundingInfo) -> pd.DataFrame:
    """Convert raw ``/fapi/v1/fundingRate`` records to the funding frame (A3).

    Args:
        records: List of dicts with ``fundingTime``, ``fundingRate`` and
            (usually) ``markPrice``.
        info: Per-symbol funding configuration for the cap/floor columns.

    Returns:
        DataFrame indexed by ``funding_time`` (UTC, on a 1h boundary) with
        columns ``funding_rate`` (float), ``mark_price`` (float, NaN if
        absent), ``funding_time_raw`` (int64 ms), ``interval_hours``
        (int64, derived from the stamps), ``funding_cap`` / ``funding_floor``
        (float, per symbol) and ``market``. Sorted, de-duplicated on the
        boundary (last wins).
    """
    if not records:
        empty = pd.DataFrame(
            {
                "funding_rate": pd.Series(dtype="float64"),
                "mark_price": pd.Series(dtype="float64"),
                "funding_time_raw": pd.Series(dtype="int64"),
                "interval_hours": pd.Series(dtype="int64"),
                "funding_cap": pd.Series(dtype="float64"),
                "funding_floor": pd.Series(dtype="float64"),
            }
        )
        # Scalar assignment, exactly as on the non-empty path, so the column takes
        # the platform string dtype (object on pandas 2, str on pandas 3).
        empty["market"] = PERP_MARKET
        empty.index = pd.DatetimeIndex([], tz="UTC", name="funding_time")
        return empty[FUNDING_COLUMNS]

    raw = pd.DataFrame(records)
    raw_ms = pd.to_numeric(raw["fundingTime"]).astype("int64")
    boundary_ms = _snap_to_hour(raw_ms)
    out = pd.DataFrame(
        {
            "funding_rate": pd.to_numeric(raw["fundingRate"]).astype("float64"),
            "mark_price": pd.to_numeric(
                raw["markPrice"] if "markPrice" in raw else pd.Series(dtype=float),
                errors="coerce",
            ).astype("float64"),
            "funding_time_raw": raw_ms,
        }
    )
    out.index = pd.to_datetime(boundary_ms, unit="ms", utc=True)
    out.index.name = "funding_time"
    out = out[~out.index.duplicated(keep="last")].sort_index()
    stamps = pd.Series(epoch_ms(out.index), index=out.index)
    out["interval_hours"] = derive_interval_hours(stamps)
    out["funding_cap"] = info.cap
    out["funding_floor"] = info.floor
    out["market"] = PERP_MARKET
    return out[FUNDING_COLUMNS]


def get_funding_rates(
    symbol: str,
    start: str,
    end: str | None = None,
) -> pd.DataFrame:
    """Fetch funding-rate history (``GET /fapi/v1/fundingRate``), A3 layout.

    Paginates on whatever page size the API actually returns (the request
    asks for :data:`_FUNDING_LIMIT`; the endpoint has been observed to
    return 500). ``fundingInfo`` is fetched once per call for the cap /
    floor columns. The settlement interval is **derived from the stamps**,
    never assumed: 1h, 4h and 8h symbols all load.

    Args:
        symbol: Perpetual symbol, e.g. ``"BTCUSDT"``.
        start: Start date string (UTC), inclusive.
        end: End date string (UTC), inclusive; ``None`` means up to now.

    Returns:
        See :func:`_funding_records_to_df`, validated against
        :class:`src.data.schemas.FundingSchema`.

    Raises:
        ValueError: If a raw settlement stamp is not within jitter tolerance
            of a 1h boundary.
    """
    client = _create_client()
    info = fetch_funding_info(client, symbol)
    start_ms = _to_ms(start)
    end_ms = _to_ms(end) if end else None
    records: list[dict] = []
    current_start = start_ms

    while True:
        kwargs: dict = {
            "symbol": symbol,
            "startTime": current_start,
            "limit": _FUNDING_LIMIT,
        }
        if end_ms is not None:
            kwargs["endTime"] = end_ms
        chunk = _with_retry(
            lambda: client.futures_funding_rate(**kwargs),
            f"futures_funding_rate {symbol}",
        )
        if not chunk:
            break
        records.extend(chunk)
        last_ms = int(chunk[-1]["fundingTime"])
        current_start = last_ms + 1
        if end_ms is not None and current_start > end_ms:
            break
        time.sleep(_REQUEST_PAUSE_S)

    df = _funding_records_to_df(records, info)
    logger.info(
        "Fetched funding %s: %d settlements (current interval %dh, listed=%s)",
        symbol,
        len(df),
        info.interval_hours,
        info.listed,
    )
    return validate_funding_frame(df)
