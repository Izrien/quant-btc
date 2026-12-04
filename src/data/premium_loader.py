"""Backfill premium-index klines to ``data/perp/um/<SYMBOL>/premium_<interval>.parquet``.

Binance's own premium index
(``/fapi/v1/premiumIndexKlines``) replaces the perp-vs-spot proxy. Same
storage pattern as :mod:`src.data.perp_loader` — the path encodes the market,
every frame is validated against :class:`~src.data.schemas.PremiumIndexSchema`
on write and on read, and the fetcher is injected so the orchestration is
testable with a real stub function and no network.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from pathlib import Path

import pandas as pd

from src.data.binance_client import get_premium_index_klines
from src.data.schemas import validate_premium_frame
from src.utils.config import PATHS

logger = logging.getLogger(__name__)

FetchFn = Callable[[str, str, str, str | None], pd.DataFrame]
"""``fetch(symbol, interval, start, end) -> validated premium frame``."""


def premium_path(symbol: str, interval: str, root: Path | None = None) -> Path:
    """``<root>/<SYMBOL>/premium_<interval>.parquet``, ``root`` defaulting to ``PATHS.perp_data``."""
    base = root if root is not None else PATHS.perp_data
    return base / symbol / f"premium_{interval}.parquet"


def load_premium_index(
    symbol: str, interval: str, root: Path | None = None
) -> pd.DataFrame:
    """Read a stored premium-index frame and re-validate it.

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
    path = premium_path(symbol, interval, root)
    if not path.exists():
        raise FileNotFoundError(f"No premium-index klines stored at {path}")
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index.name = "open_time"
    return validate_premium_frame(df)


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


def backfill_premium_index(
    symbols: Iterable[str],
    interval: str,
    start: str,
    end: str | None = None,
    *,
    root: Path | None = None,
    fetch: FetchFn = get_premium_index_klines,
) -> dict[str, Path]:
    """Fetch, validate and persist premium-index klines for each symbol.

    Incremental exactly like :func:`src.data.perp_loader.backfill_perp_klines`:
    if a parquet exists and its last bar is at or after ``start``, only bars
    after the last stored bar are fetched and merged.

    Args:
        symbols: Perpetual symbols to backfill.
        interval: Kline interval, e.g. ``"1h"``.
        start: Start date string (UTC).
        end: End date string (UTC), inclusive; ``None`` = now.
        root: Storage root; defaults to ``PATHS.perp_data``.
        fetch: Fetcher with the ``get_premium_index_klines`` signature.

    Returns:
        Mapping ``symbol -> parquet path`` for every symbol written.
    """
    written: dict[str, Path] = {}
    for symbol in symbols:
        path = premium_path(symbol, interval, root)
        existing: pd.DataFrame | None = None
        fetch_start = start
        if path.exists():
            existing = load_premium_index(symbol, interval, root)
            last = existing.index.max()
            if last >= pd.Timestamp(start, tz="UTC"):
                fetch_start = str((last + pd.Timedelta(milliseconds=1)).isoformat())
                logger.info(
                    "%s premium %s: incremental fetch from %s",
                    symbol,
                    interval,
                    fetch_start,
                )
        if end is not None and _utc(fetch_start) > _utc(end):
            # Store already reaches ``end``: a fetch would start after it and
            # Binance rejects that with -1023.
            logger.info(
                "%s %s: store reaches %s, nothing to fetch", symbol, interval, end
            )
            new = pd.DataFrame()
        else:
            new = fetch(symbol, interval, fetch_start, end)
        merged = validate_premium_frame(_merge(existing, new))
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(path, engine="pyarrow")
        logger.info(
            "%s premium %s: wrote %d rows -> %s", symbol, interval, len(merged), path
        )
        written[symbol] = path
    return written
