"""Backfill USDⓈ-M perpetual klines to ``data/perp/um/<SYMBOL>/<interval>.parquet``.

SA-0 (PREREG-000 §2): the storage path encodes the market, and every frame
is validated against :class:`~src.data.schemas.PerpKlineSchema` before it is
written and again when it is read. Spot data stays under ``data/raw/``.

The fetcher is injected (``fetch=``) so the orchestration is testable with a
real stub function and no network; the default is
:func:`src.data.binance_client.get_perp_klines`.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd
from binance.exceptions import BinanceAPIException

from src.data.binance_archive import get_perp_klines_archive
from src.data.binance_client import get_perp_klines
from src.data.schemas import validate_perp_frame
from src.utils.config import PATHS

logger = logging.getLogger(__name__)

FetchFn = Callable[[str, str, str, str | None], pd.DataFrame]
"""``fetch(symbol, interval, start, end) -> validated perp frame``."""

_INVALID_SYMBOL = -1121
"""Binance error code for a symbol REST no longer serves (settled); PREREG-000 A4."""


def perp_kline_path(symbol: str, interval: str, root: Path | None = None) -> Path:
    """``<root>/<SYMBOL>/<interval>.parquet`` with ``root`` defaulting to ``PATHS.perp_data``."""
    base = root if root is not None else PATHS.perp_data
    return base / symbol / f"{interval}.parquet"


def load_perp_klines(
    symbol: str, interval: str, root: Path | None = None
) -> pd.DataFrame:
    """Read a stored perp kline frame and re-validate it.

    Args:
        symbol: Perpetual symbol.
        interval: Kline interval.
        root: Storage root; defaults to ``PATHS.perp_data``.

    Returns:
        Validated frame with UTC ``open_time`` index.

    Raises:
        FileNotFoundError: If nothing has been backfilled for the pair.
        pandera.errors.SchemaError: If the stored frame no longer conforms.
    """
    path = perp_kline_path(symbol, interval, root)
    if not path.exists():
        raise FileNotFoundError(f"No perp klines stored at {path}")
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index.name = "open_time"
    return validate_perp_frame(df)


def _utc(stamp: str) -> pd.Timestamp:
    """Parse a date string as UTC (tz-aware input kept, naive input localised)."""
    ts = pd.Timestamp(stamp)
    return ts if ts.tzinfo is not None else ts.tz_localize("UTC")


def _merge(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    if existing is None or existing.empty:
        return new
    if new.empty:
        return existing
    combined = pd.concat([existing, new])
    combined = combined[~combined.index.duplicated(keep="last")].sort_index()
    return combined


def backfill_perp_klines(
    symbols: Iterable[str],
    interval: str,
    start: str,
    end: str | None = None,
    *,
    root: Path | None = None,
    fetch: FetchFn = get_perp_klines,
    archive_fetch: FetchFn = get_perp_klines_archive,
) -> dict[str, Path]:
    """Fetch, validate and persist perp klines for each symbol.

    Incremental: if a parquet already exists and its last bar is at or after
    ``start``, only bars after the last stored bar are fetched and merged.
    Otherwise the full ``[start, end]`` range is fetched.

    Args:
        symbols: Perpetual symbols to backfill.
        interval: Kline interval, e.g. ``"1h"``.
        start: Start date string (UTC).
        end: End date string (UTC), inclusive; ``None`` = now.
        root: Storage root; defaults to ``PATHS.perp_data``.
        fetch: Fetcher with the ``get_perp_klines`` signature.
        archive_fetch: Fallback with the same signature, used when ``fetch``
            raises Binance ``-1121 Invalid symbol`` (a settled symbol REST no
            longer serves; PREREG-000 A4 §0 source).

    Returns:
        Mapping ``symbol -> parquet path`` for every symbol written.
    """
    written: dict[str, Path] = {}
    for symbol in symbols:
        path = perp_kline_path(symbol, interval, root)
        existing: pd.DataFrame | None = None
        fetch_start = start
        if path.exists():
            existing = load_perp_klines(symbol, interval, root)
            last = existing.index.max()
            if last >= pd.Timestamp(start, tz="UTC"):
                fetch_start = str((last + pd.Timedelta(milliseconds=1)).isoformat())
                logger.info(
                    "%s %s: incremental fetch from %s", symbol, interval, fetch_start
                )

        if end is not None and _utc(fetch_start) > _utc(end):
            # Store already reaches ``end``: a fetch would start after it and
            # Binance rejects that with -1023.
            logger.info(
                "%s %s: store reaches %s, nothing to fetch", symbol, interval, end
            )
            new = pd.DataFrame()
        else:
            try:
                new = fetch(symbol, interval, fetch_start, end)
            except BinanceAPIException as exc:
                if exc.code != _INVALID_SYMBOL:
                    raise
                logger.warning(
                    "%s %s: REST -1121 (settled symbol); reading the archive",
                    symbol,
                    interval,
                )
                new = archive_fetch(symbol, interval, fetch_start, end)
        merged = validate_perp_frame(_merge(existing, new))
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(path, engine="pyarrow")
        logger.info("%s %s: wrote %d rows -> %s", symbol, interval, len(merged), path)
        written[symbol] = path
    return written
