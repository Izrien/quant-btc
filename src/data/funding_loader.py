"""Backfill funding-rate history to ``data/perp/um/<SYMBOL>/funding.parquet``.

SA-0 (PREREG-000 §2, T1-c as amended by A3). Settlement intervals are per
symbol (1h / 4h / 8h) and change over a symbol's life, so no fixed grid is
assumed: :func:`check_funding_complete` reads the interval off the stamps,
requires contiguous constant-interval segments with no flip-backs, and
derives the expected row count from those segments. The T1-c test asserts
it on committed 8h (BTCUSDT) and 4h (ENAUSDT) fixtures; the loader logs it
on every backfill.

Open interest and long/short ratio are out of scope for SA-0 (PREREG-000
§5); this module is funding only.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.data.binance_client import get_funding_rates
from src.data.schemas import epoch_ms
from src.utils.config import PATHS

logger = logging.getLogger(__name__)

HOUR = pd.Timedelta(hours=1)
ALLOWED_INTERVALS_H: frozenset[int] = frozenset({1, 2, 4, 8})
"""Settlement intervals Binance uses (PREREG-000 A3; 2h admitted by A5)."""

FundingFetchFn = Callable[[str, str, str | None], pd.DataFrame]
"""``fetch(symbol, start, end) -> funding frame`` (see ``get_funding_rates``)."""


def funding_path(symbol: str, root: Path | None = None) -> Path:
    """``<root>/<SYMBOL>/funding.parquet`` with ``root`` defaulting to ``PATHS.perp_data``."""
    base = root if root is not None else PATHS.perp_data
    return base / symbol / "funding.parquet"


@dataclass(frozen=True)
class FundingSegment:
    """A maximal run of settlements sharing one interval.

    Attributes:
        start: First stamp of the segment (UTC).
        end: Last stamp of the segment (UTC).
        interval_hours: Interval in force across the segment.
        n_rows: Stamps in the segment.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    interval_hours: int
    n_rows: int


@dataclass(frozen=True)
class FundingCompleteness:
    """Result of :func:`check_funding_complete` (T1-c as amended by A3).

    Attributes:
        n_rows: Rows in the window.
        n_expected: Derived from the segments: ``Σ (span / interval + 1)``.
        n_off_boundary: Rows whose stamp is not on a 1h boundary.
        n_duplicates: Duplicated stamps.
        n_bad_diffs: Invalid transitions (A4): a between-segment difference
            that is non-positive, longer than ``max(old, new)`` intervals, or
            whose new stamp is off the new grid; plus any leading/trailing
            transition edge.
        segments: Contiguous constant-interval segments, in order.
        n_flipbacks: Times an interval value re-appears after a different one
            (data under A4, not a failure).
        n_single_diff_segments: Segments of exactly two stamps (one
            difference), reported as data with no minimum length (A5).
        current_interval_hours: fundingInfo's current interval, if supplied.
        final_interval_matches_current: ``None`` if not supplied.
    """

    n_rows: int
    n_expected: int
    n_off_boundary: int
    n_duplicates: int
    n_bad_diffs: int
    segments: tuple[FundingSegment, ...]
    n_flipbacks: int
    current_interval_hours: int | None
    final_interval_matches_current: bool | None
    n_single_diff_segments: int = 0

    @property
    def complete(self) -> bool:
        """True iff every T1-c condition as amended by A4 holds on the window.

        Flip-backs (``n_flipbacks``) are reported as data and no longer fail
        the window (PREREG-000 A4, 2026-09-12).
        """
        return (
            self.n_rows >= 2
            and self.n_rows == self.n_expected
            and self.n_off_boundary == 0
            and self.n_duplicates == 0
            and self.n_bad_diffs == 0
            and self.final_interval_matches_current is not False
        )


def _segments(
    stamps: pd.DatetimeIndex,
) -> tuple[list[FundingSegment], int, int, int]:
    """Split sorted unique stamps into constant-interval segments (A4).

    Consecutive differences in :data:`ALLOWED_INTERVALS_H` form segments; a
    segment boundary is placed where the difference changes. A difference
    outside the allowed set is a *transition edge* between two segments (the
    first boundary of the new grid), valid iff it is positive, at most
    ``max(old, new)`` intervals long, and the new stamp lies on the new grid
    (``stamp % (new · 1h) == 0``). An adjacent pair of segments without a
    transition edge (e.g. 8h → 4h where the 4h difference is itself the
    first step) shares its boundary stamp and must also start on the new
    grid.

    Returns:
        ``(segments, n_bad, n_flipbacks, n_shared)``: the segments in order,
        the number of invalid transitions, the number of flip-backs (an
        interval recurring after a different one — data under A4, not a
        defect), and the number of adjacent segment pairs that share their
        boundary stamp (needed for the expected-row count).
    """
    if len(stamps) < 2:
        return [], 0, 0, 0
    diffs_h = [int(d / HOUR) for d in stamps[1:] - stamps[:-1]]
    allowed = set(ALLOWED_INTERVALS_H)
    hour_ms = int(HOUR.total_seconds() * 1000)
    segments: list[FundingSegment] = []
    edge_after: dict[
        int, int
    ] = {}  # index of the segment before the edge -> diff hours
    n_bad = 0
    i, n = 0, len(diffs_h)
    while i < n:
        if diffs_h[i] not in allowed:
            if not segments:
                n_bad += 1  # a leading transition has no segment before it
            elif (len(segments) - 1) in edge_after:
                # Two transitions in a row: the stamp between them belongs to no
                # segment (e.g. a 2h grid, which is not an allowed interval).
                n_bad += 1
            else:
                edge_after[len(segments) - 1] = diffs_h[i]
            i += 1
            continue
        j = i
        while j + 1 < n and diffs_h[j + 1] == diffs_h[i]:
            j += 1
        segments.append(
            FundingSegment(
                start=stamps[i],
                end=stamps[j + 1],
                interval_hours=diffs_h[i],
                n_rows=j - i + 2,
            )
        )
        i = j + 1
    if segments and (len(segments) - 1) in edge_after:
        n_bad += 1  # a trailing transition has no segment after it
        del edge_after[len(segments) - 1]
    n_shared = 0
    for k in range(1, len(segments)):
        prev, nxt = segments[k - 1], segments[k]
        new_h = nxt.interval_hours
        on_grid = (
            int(epoch_ms(pd.DatetimeIndex([nxt.start]))[0]) % (new_h * hour_ms) == 0
        )
        if (k - 1) in edge_after:
            d = edge_after[k - 1]
            if not (0 < d <= max(prev.interval_hours, new_h)) or not on_grid:
                n_bad += 1
        else:
            n_shared += 1
            if not on_grid:
                n_bad += 1
    seen: list[int] = []
    flipbacks = 0
    for seg in segments:
        if seen and seg.interval_hours != seen[-1] and seg.interval_hours in seen:
            flipbacks += 1
        if not seen or seg.interval_hours != seen[-1]:
            seen.append(seg.interval_hours)
    return segments, n_bad, flipbacks, n_shared


def check_funding_complete(
    df: pd.DataFrame,
    start: str,
    end: str,
    current_interval_hours: int | None = None,
) -> FundingCompleteness:
    """T1-c as amended by A4 on the window ``[start 00:00, end 24:00)`` UTC.

    No fixed grid: the interval is read off the stamps. Conditions: every
    stamp on a 1h boundary; no duplicates; within each segment every
    consecutive difference equals the segment interval ∈ {1, 4, 8} h; at a
    segment boundary the difference is positive, at most ``max(old, new)``
    intervals, with the new stamp on the new grid; if
    ``current_interval_hours`` is given, the final segment matches it.
    Flip-backs and the segment count are reported as data (A4 retracted the
    no-flip-back condition). The expected row count is derived from the
    segments. Known limit, recorded in A4's tests: a single missing stamp
    that lands on a coarser allowed grid reads as a one-difference segment.

    Args:
        df: Funding frame indexed by UTC ``funding_time``.
        start: First UTC day of the window.
        end: Last UTC day of the window (inclusive).
        current_interval_hours: ``fundingInfo.fundingIntervalHours`` today.

    Returns:
        :class:`FundingCompleteness`.
    """
    first = pd.Timestamp(start, tz="UTC").floor("D")
    last = pd.Timestamp(end, tz="UTC").floor("D") + pd.Timedelta(days=1)
    idx = df.index
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
    in_window = idx[(idx >= first) & (idx < last)]

    stamps_ms = epoch_ms(in_window)
    off_boundary = int((stamps_ms % int(HOUR.total_seconds() * 1000) != 0).sum())
    duplicates = int(in_window.duplicated().sum())
    uniq = pd.DatetimeIndex(in_window.unique()).sort_values()

    segments, bad_diffs, flipbacks, n_shared = _segments(uniq)
    # Expected rows: each segment contributes span/interval + 1 stamps; adjacent
    # segments without a transition edge share their boundary stamp (A4).
    if segments:
        n_expected = (
            sum(
                int((seg.end - seg.start) / (seg.interval_hours * HOUR)) + 1
                for seg in segments
            )
            - n_shared
        )
    else:
        n_expected = len(uniq)
    if current_interval_hours is None or not segments:
        matches: bool | None = None
    else:
        matches = segments[-1].interval_hours == current_interval_hours

    return FundingCompleteness(
        n_rows=len(in_window),
        n_expected=n_expected,
        n_off_boundary=off_boundary,
        n_duplicates=duplicates,
        n_bad_diffs=bad_diffs,
        segments=tuple(segments),
        n_flipbacks=flipbacks,
        current_interval_hours=current_interval_hours,
        final_interval_matches_current=matches,
        n_single_diff_segments=sum(1 for seg in segments if seg.n_rows == 2),
    )


def load_funding(symbol: str, root: Path | None = None) -> pd.DataFrame:
    """Read a stored funding frame.

    Raises:
        FileNotFoundError: If nothing has been backfilled for the symbol.
    """
    path = funding_path(symbol, root)
    if not path.exists():
        raise FileNotFoundError(f"No funding stored at {path}")
    df = pd.read_parquet(path)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index.name = "funding_time"
    return df


def backfill_funding(
    symbols: Iterable[str],
    start: str,
    end: str | None = None,
    *,
    root: Path | None = None,
    fetch: FundingFetchFn = get_funding_rates,
) -> dict[str, Path]:
    """Fetch and persist funding history for each symbol.

    Merges with any existing parquet; on duplicate boundaries the new row wins.

    Args:
        symbols: Perpetual symbols.
        start: Start date string (UTC), inclusive.
        end: End date string (UTC), inclusive; ``None`` = now.
        root: Storage root; defaults to ``PATHS.perp_data``.
        fetch: Fetcher with the ``get_funding_rates`` signature.

    Returns:
        Mapping ``symbol -> parquet path``.
    """
    written: dict[str, Path] = {}
    for symbol in symbols:
        path = funding_path(symbol, root)
        new = fetch(symbol, start, end)
        if path.exists():
            existing = load_funding(symbol, root)
            merged = pd.concat([existing, new])
            merged = merged[~merged.index.duplicated(keep="last")].sort_index()
        else:
            merged = new
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(path, engine="pyarrow")
        if end is not None:
            report = check_funding_complete(merged, start, end)
            if not report.complete:
                logger.warning("%s funding window incomplete: %s", symbol, report)
        logger.info("%s: wrote %d funding rows -> %s", symbol, len(merged), path)
        written[symbol] = path
    return written
