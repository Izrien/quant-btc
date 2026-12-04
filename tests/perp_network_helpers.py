"""Shared helpers for the SA-0 network-marked gates (PREREG-000 §3, §7).

Everything here talks to the public internet and is used only by tests
marked ``network`` (deselected in CI). Nothing in ``src/`` imports this module.

Sources
-------
- Binance USDⓈ-M REST (``python-binance`` ``Client``): symbol universe,
  30-day ADV ranking.
- Binance bulk archive ``https://data.binance.vision`` — Tier-1 source of
  truth (same venue, same matching engine, zero tolerance).
- Second venue for Tier 2: Bybit v5 linear perps, with OKX swaps as the
  fallback if Bybit is unreachable. The venue actually used is recorded in
  the evidence output.
"""

from __future__ import annotations

import csv
import io
import logging
import time
import zipfile
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd
import requests
from binance.client import Client

from src.data.schemas import epoch_ms

logger = logging.getLogger(__name__)

ARCHIVE_BASE = "https://data.binance.vision/data/futures/um/daily/klines"
BYBIT_KLINE_URL = "https://api.bybit.com/v5/market/kline"
OKX_KLINE_URL = "https://www.okx.com/api/v5/market/history-candles"
FAPI_EXCHANGE_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"

_HTTP_TIMEOUT_S = 30
_PAUSE_S = 0.05


# ---------------------------------------------------------------------------
# Symbol universe and ADV ranking
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdvRow:
    """One symbol's 30-day average daily quote volume."""

    symbol: str
    adv_usdt: float
    n_days: int


def public_client() -> Client:
    """Unsigned ``Client`` — every call here is a public endpoint."""
    return Client("", "")


def usdt_perp_symbols(client: Client) -> list[str]:
    """Currently trading USDT-margined PERPETUAL symbols from ``exchangeInfo``."""
    info = client.futures_exchange_info()
    return sorted(
        s["symbol"]
        for s in info["symbols"]
        if s.get("contractType") == "PERPETUAL"
        and s.get("quoteAsset") == "USDT"
        and s.get("status") == "TRADING"
    )


def rank_by_adv(client: Client, symbols: list[str], days: int = 30) -> list[AdvRow]:
    """Rank symbols by mean daily quote volume over the last ``days`` 1d bars.

    One ``/fapi/v1/klines`` call per symbol (``interval=1d``). Quote volume
    is column 7 of the raw kline row.
    """
    rows: list[AdvRow] = []
    for sym in symbols:
        raw = client.futures_klines(symbol=sym, interval="1d", limit=days)
        if not raw:
            continue
        qv = np.array([float(r[7]) for r in raw], dtype="float64")
        rows.append(AdvRow(symbol=sym, adv_usdt=float(qv.mean()), n_days=len(qv)))
        time.sleep(_PAUSE_S)
    return sorted(rows, key=lambda r: r.adv_usdt, reverse=True)


def top_adv_symbols(n: int = 10, days: int = 30) -> list[AdvRow]:
    """The ``n`` largest-ADV USDT perps (PREREG-000 T1-a symbol set)."""
    client = public_client()
    return rank_by_adv(client, usdt_perp_symbols(client), days=days)[:n]


# ---------------------------------------------------------------------------
# Seeded day sampling
# ---------------------------------------------------------------------------


def sample_utc_days(
    seed: int,
    n_days: int = 30,
    lookback_days: int = 365,
    min_age_days: int = 2,
    today: date | None = None,
) -> list[date]:
    """``n_days`` distinct UTC dates sampled without replacement, seeded.

    The window is ``[today - lookback_days, today - min_age_days]`` so that
    every sampled day has a complete daily archive file (the archive lags
    about one day).
    """
    today = today or pd.Timestamp.now(tz="UTC").date()
    last = today - timedelta(days=min_age_days)
    first = today - timedelta(days=lookback_days)
    span = (last - first).days + 1
    rng = np.random.default_rng(seed)
    offsets = np.sort(rng.choice(span, size=n_days, replace=False))
    return [first + timedelta(days=int(o)) for o in offsets]


def day_bounds_ms(day: date) -> tuple[int, int]:
    """``[00:00:00.000, 23:59:59.999]`` UTC of ``day`` in ms since epoch."""
    start = pd.Timestamp(day, tz="UTC")
    start_ms = int(start.value // 10**6)
    end_ms = start_ms + 24 * 3600 * 1000 - 1
    return start_ms, end_ms


# ---------------------------------------------------------------------------
# Binance bulk archive (Tier-1 source of truth)
# ---------------------------------------------------------------------------

_ARCHIVE_COLS = [
    "open_time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time",
    "quote_volume",
    "count",
    "taker_buy_volume",
    "taker_buy_quote_volume",
    "ignore",
]


def archive_url(symbol: str, interval: str, day: date) -> str:
    return (
        f"{ARCHIVE_BASE}/{symbol}/{interval}/{symbol}-{interval}-{day.isoformat()}.zip"
    )


def _normalise_epoch_ms(values: pd.Series) -> pd.Series:
    """Archive stamps are ms for older files and µs for newer ones."""
    v = pd.to_numeric(values).astype("int64")
    if len(v) and int(v.iloc[0]) > 10**14:  # µs magnitude
        v = v // 1000
    return v


def archive_daily_klines(symbol: str, interval: str, day: date) -> pd.DataFrame:
    """Download and parse one daily archive zip.

    Returns:
        DataFrame with ``open_time_ms`` (int64 ms) and float64 ``open``,
        ``high``, ``low``, ``close``, ``volume`` columns, sorted by time.

    Raises:
        requests.HTTPError: If the archive does not serve the file.
    """
    resp = requests.get(archive_url(symbol, interval, day), timeout=_HTTP_TIMEOUT_S)
    resp.raise_for_status()
    zf = zipfile.ZipFile(io.BytesIO(resp.content))
    text = zf.read(zf.namelist()[0]).decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    rows = [r for r in reader if r]
    if rows and not rows[0][0].strip().lstrip("-").isdigit():
        rows = rows[1:]  # newer files carry a header row
    df = pd.DataFrame(rows, columns=_ARCHIVE_COLS[: len(rows[0])])
    out = pd.DataFrame(
        {
            "open_time_ms": _normalise_epoch_ms(df["open_time"]),
            "open": df["open"].astype("float64"),
            "high": df["high"].astype("float64"),
            "low": df["low"].astype("float64"),
            "close": df["close"].astype("float64"),
            "volume": df["volume"].astype("float64"),
        }
    )
    return out.sort_values("open_time_ms").reset_index(drop=True)


def api_frame_to_comparable(df: pd.DataFrame) -> pd.DataFrame:
    """Project a loader frame (UTC ``open_time`` index) onto the archive layout."""
    out = pd.DataFrame(
        {
            "open_time_ms": epoch_ms(df.index).astype("int64"),
            "open": df["open"].astype("float64").to_numpy(),
            "high": df["high"].astype("float64").to_numpy(),
            "low": df["low"].astype("float64").to_numpy(),
            "close": df["close"].astype("float64").to_numpy(),
            "volume": df["volume"].astype("float64").to_numpy(),
        }
    )
    return out.sort_values("open_time_ms").reset_index(drop=True)


@dataclass(frozen=True)
class MismatchReport:
    """Result of an exact bar-by-bar comparison."""

    n_bars_archive: int
    n_bars_api: int
    n_time_mismatch: int
    n_value_mismatch: int

    @property
    def total(self) -> int:
        return self.n_time_mismatch + self.n_value_mismatch


def compare_exact(archive: pd.DataFrame, api: pd.DataFrame) -> MismatchReport:
    """Zero-tolerance comparison of ``open_time_ms`` and OHLCV (float64)."""
    merged = archive.merge(
        api, on="open_time_ms", how="outer", suffixes=("_a", "_b"), indicator=True
    )
    time_mismatch = int((merged["_merge"] != "both").sum())
    both = merged[merged["_merge"] == "both"]
    value_mismatch = 0
    for col in ("open", "high", "low", "close", "volume"):
        value_mismatch += int(
            (both[f"{col}_a"].to_numpy() != both[f"{col}_b"].to_numpy()).sum()
        )
    return MismatchReport(
        n_bars_archive=len(archive),
        n_bars_api=len(api),
        n_time_mismatch=time_mismatch,
        n_value_mismatch=value_mismatch,
    )


# ---------------------------------------------------------------------------
# Second venue (Tier 2)
# ---------------------------------------------------------------------------


class VenueUnavailableError(RuntimeError):
    """The venue could not be reached or does not list the symbol."""


def bybit_hourly_closes(symbol: str, day: date) -> pd.Series:
    """Bybit v5 linear-perp 1h closes for one UTC day, indexed by open_time (ms)."""
    start_ms, end_ms = day_bounds_ms(day)
    resp = requests.get(
        BYBIT_KLINE_URL,
        params={
            "category": "linear",
            "symbol": symbol,
            "interval": "60",
            "start": start_ms,
            "end": end_ms,
            "limit": 200,
        },
        timeout=_HTTP_TIMEOUT_S,
    )
    resp.raise_for_status()
    body = resp.json()
    if body.get("retCode") != 0:
        raise VenueUnavailableError(
            f"bybit {symbol}: {body.get('retCode')} {body.get('retMsg')}"
        )
    rows = body["result"]["list"]
    if not rows:
        raise VenueUnavailableError(f"bybit {symbol}: no rows for {day}")
    idx = [int(r[0]) for r in rows]
    closes = [float(r[4]) for r in rows]
    return pd.Series(closes, index=idx, name="close_venue").sort_index()


def okx_hourly_closes(symbol: str, day: date) -> pd.Series:
    """OKX USDT-swap 1h closes for one UTC day (fallback venue)."""
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    inst = f"{base}-USDT-SWAP"
    start_ms, end_ms = day_bounds_ms(day)
    resp = requests.get(
        OKX_KLINE_URL,
        params={
            "instId": inst,
            "bar": "1H",
            "after": end_ms + 1,
            "before": start_ms - 1,
            "limit": 100,
        },
        timeout=_HTTP_TIMEOUT_S,
    )
    resp.raise_for_status()
    body = resp.json()
    if body.get("code") != "0" or not body.get("data"):
        raise VenueUnavailableError(f"okx {inst}: {body.get('code')} {body.get('msg')}")
    rows = body["data"]
    idx = [int(r[0]) for r in rows]
    closes = [float(r[4]) for r in rows]
    return pd.Series(closes, index=idx, name="close_venue").sort_index()


def gap_bps(binance_close: pd.Series, venue_close: pd.Series) -> pd.Series:
    """``d_t = 1e4 · |ln(close_binance / close_venue)|`` on the common bars."""
    joined = pd.concat(
        [binance_close.rename("b"), venue_close.rename("v")], axis=1, join="inner"
    )
    return (1e4 * np.log(joined["b"] / joined["v"]).abs()).rename("gap_bps")


FUNDING_INTEREST_BPS_8H = 1.0
"""Binance interest component: 0.03%/day = 1.0 bp per 8h; I_h = 1.0 * (h / 8)."""

FUNDING_CLAMP_BPS = 5.0
"""Clamp half-width on (I − P): ±0.05% per settlement under H0 (fixed)."""


def interest_bps(interval_hours: int) -> float:
    """``I_h = 1.0 * (h / 8)`` bp per settlement (PREREG-000 A3)."""
    return FUNDING_INTEREST_BPS_8H * interval_hours / 8.0


def clamp_bps(interval_hours: int, scale_with_interval: bool = False) -> float:
    """Clamp half-width: H0 fixed ±5 bp; H1 scaled ±5·(h/8) bp."""
    return FUNDING_CLAMP_BPS * (interval_hours / 8.0 if scale_with_interval else 1.0)


def predicted_funding_bps(
    p_hat_bps: float,
    interval_hours: int = 8,
    cap_bps: float = float("inf"),
    floor_bps: float = float("-inf"),
    *,
    scale_clamp: bool = False,
) -> float:
    """A3: ``F_pred = clip(P̂ + clamp(I_h − P̂, −c, +c), floor, cap)`` in bps.

    ``c = 5`` under H0 (``scale_clamp=False``, pre-committed) or ``5·(h/8)``
    under the alternative H1. ``cap_bps`` / ``floor_bps`` are the symbol's
    published limits; pass ±inf when unpublished.
    """
    c = clamp_bps(interval_hours, scale_clamp)
    inner = min(max(interest_bps(interval_hours) - p_hat_bps, -c), c)
    return min(max(p_hat_bps + inner, floor_bps), cap_bps)


def funding_regime(p_hat_bps: float, interval_hours: int = 8) -> str:
    """Which branch of the H0 clamp ``P̂`` falls in for interval ``h``.

    ``clamp low``  : I_h − P̂ > +5  → F = P̂ + 5
    ``interior``   : |I_h − P̂| ≤ 5 → F = I_h regardless of P̂
    ``clamp high`` : I_h − P̂ < −5  → F = P̂ − 5
    """
    gap = interest_bps(interval_hours) - p_hat_bps
    if gap > FUNDING_CLAMP_BPS:
        return "clamp low"
    if gap < -FUNDING_CLAMP_BPS:
        return "clamp high"
    return "interior"


def h0_h1_discriminating(p_hat_bps: float, interval_hours: int) -> bool:
    """True iff H0 and H1 predict different funding: ``|I_h − P̂| > 5·(h/8)``."""
    if interval_hours == 8:
        return False
    return abs(interest_bps(interval_hours) - p_hat_bps) > clamp_bps(
        interval_hours, True
    )


def basis_bps(perp_close: pd.Series, spot_close: pd.Series) -> pd.Series:
    """``1e4 · (perp − spot) / spot`` on the common bars (signed)."""
    joined = pd.concat(
        [perp_close.rename("p"), spot_close.rename("s")], axis=1, join="inner"
    )
    return (1e4 * (joined["p"] - joined["s"]) / joined["s"]).rename("basis_bps")
