"""Premium-index loader tests — no network.

The committed fixture ``BTCUSDT_premium_1h_2026-09-03_2026-09-09.csv`` is a
verbatim ``/fapi/v1/premiumIndexKlines`` window (168 hourly bars, OHLC of
the signed premium, volume fields dropped because the endpoint returns them
as zero).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pandera.errors
import pytest

import src.data.binance_client as bc
import src.data.premium_loader as pl
from src.data.schemas import (
    PERP_MARKET,
    PREMIUM_COLUMNS,
    validate_perp_frame,
    validate_premium_frame,
)

FIXTURES = Path(__file__).parent / "fixtures" / "perp"
_H = 3_600_000
_T0 = 1_756_684_800_000  # 2025-09-01 00:00:00 UTC


@pytest.fixture(scope="module")
def premium_fixture() -> pd.DataFrame:
    df = pd.read_csv(
        FIXTURES / "BTCUSDT_premium_1h_2026-09-03_2026-09-09.csv",
        index_col="open_time",
        parse_dates=["open_time"],
    )
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df


def _raw_premium_row(open_ms: int, close: float = -0.00045) -> list:
    """One raw 12-field premiumIndexKlines row as the API returns it."""
    return [
        open_ms,
        f"{close - 1e-4:.8f}",
        f"{close + 2e-4:.8f}",
        f"{close - 3e-4:.8f}",
        f"{close:.8f}",
        "0",
        open_ms + 3_599_999,
        "0",
        720,
        "0",
        "0",
        "0",
    ]


class _StubPremiumClient:
    """Real stand-in serving ``futures_premium_index_klines`` pages in order."""

    def __init__(self, pages: list[list]) -> None:
        self._pages = list(pages)
        self.calls: list[dict] = []

    def futures_premium_index_klines(self, **params: object) -> list:
        self.calls.append(dict(params))
        return self._pages.pop(0) if self._pages else []


class TestPremiumIndexSchema:
    def test_fixture_validates_and_is_signed(
        self, premium_fixture: pd.DataFrame
    ) -> None:
        df = validate_premium_frame(premium_fixture)
        assert len(df) == 168
        assert list(df.columns) == PREMIUM_COLUMNS
        assert (df["close"] < 0).any(), "the premium fixture carries negative values"
        assert (df.index == pd.date_range(df.index[0], periods=168, freq="h")).all()

    def test_perp_schema_rejects_premium_frame(
        self, premium_fixture: pd.DataFrame
    ) -> None:
        """A premium frame is not a perp kline frame (no volume, signed prices)."""
        with pytest.raises(pandera.errors.SchemaError):
            validate_perp_frame(premium_fixture)

    def test_missing_market_rejected(self, premium_fixture: pd.DataFrame) -> None:
        with pytest.raises(pandera.errors.SchemaError):
            validate_premium_frame(premium_fixture.drop(columns=["market"]))

    def test_wrong_market_rejected(self, premium_fixture: pd.DataFrame) -> None:
        bad = premium_fixture.copy()
        bad["market"] = "spot"
        with pytest.raises(pandera.errors.SchemaError):
            validate_premium_frame(bad)

    def test_high_below_low_rejected(self, premium_fixture: pd.DataFrame) -> None:
        bad = premium_fixture.copy()
        bad.iloc[3, bad.columns.get_loc("high")] = bad["low"].iloc[3] - 1e-6
        with pytest.raises(pandera.errors.SchemaError):
            validate_premium_frame(bad)


class TestGetPremiumIndexKlines:
    def test_returns_signed_ohlc_with_market(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubPremiumClient([[_raw_premium_row(_T0 + i * _H) for i in range(24)]])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_premium_index_klines(
            "BTCUSDT", "1h", "2025-09-01", "2025-09-01 23:59:59"
        )
        assert len(df) == 24
        assert list(df.columns) == PREMIUM_COLUMNS
        assert (df["market"] == PERP_MARKET).all()
        assert (df["close"] < 0).all()
        assert stub.calls[0]["limit"] == 1500 and stub.calls[0]["startTime"] == _T0

    def test_paginates_until_short_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        full = [_raw_premium_row(_T0 + i * _H) for i in range(1500)]
        tail = [_raw_premium_row(_T0 + (1500 + i) * _H) for i in range(5)]
        stub = _StubPremiumClient([full, tail])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        monkeypatch.setattr(bc.time, "sleep", lambda _s: None)
        df = bc.get_premium_index_klines("ETHUSDT", "1h", "2025-09-01")
        assert len(df) == 1505 and len(stub.calls) == 2
        assert stub.calls[1]["startTime"] == _T0 + 1499 * _H + 1

    def test_empty_response_is_empty_validated_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubPremiumClient([[]])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_premium_index_klines("NOPEUSDT", "1h", "2025-09-01")
        assert df.empty and list(df.columns) == PREMIUM_COLUMNS


class TestPremiumLoader:
    def test_backfill_writes_and_load_round_trips(
        self, tmp_path: Path, premium_fixture: pd.DataFrame
    ) -> None:
        calls: list[tuple[str, str, str, str | None]] = []

        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            calls.append((symbol, interval, start, end))
            return premium_fixture

        written = pl.backfill_premium_index(
            ["BTCUSDT"],
            "1h",
            "2026-09-03",
            "2026-09-09 23:59:59",
            root=tmp_path,
            fetch=fetch,
        )
        assert written["BTCUSDT"] == tmp_path / "BTCUSDT" / "premium_1h.parquet"
        back = pl.load_premium_index("BTCUSDT", "1h", root=tmp_path)
        pd.testing.assert_frame_equal(back, premium_fixture, check_freq=False)
        assert calls == [("BTCUSDT", "1h", "2026-09-03", "2026-09-09 23:59:59")]

    def test_incremental_fetch_starts_after_last_bar(
        self, tmp_path: Path, premium_fixture: pd.DataFrame
    ) -> None:
        first, second = premium_fixture.iloc[:100], premium_fixture.iloc[100:]
        served = [first, second]
        starts: list[str] = []

        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            starts.append(start)
            return served.pop(0)

        pl.backfill_premium_index(
            ["BTCUSDT"], "1h", "2026-09-03", root=tmp_path, fetch=fetch
        )
        pl.backfill_premium_index(
            ["BTCUSDT"], "1h", "2026-09-03", root=tmp_path, fetch=fetch
        )
        merged = pl.load_premium_index("BTCUSDT", "1h", root=tmp_path)
        assert len(merged) == 168
        assert pd.Timestamp(starts[1]) == first.index[-1] + pd.Timedelta(milliseconds=1)

    def test_incremental_skips_fetch_when_store_reaches_end(
        self, tmp_path: Path, premium_fixture: pd.DataFrame
    ) -> None:
        """Resume bug: no fetch may start after ``end`` (Binance -1023)."""
        calls: list[str] = []

        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            calls.append(start)
            return premium_fixture

        pl.backfill_premium_index(
            ["BTCUSDT"], "1h", "2026-09-03", root=tmp_path, fetch=fetch
        )
        pl.backfill_premium_index(
            ["BTCUSDT"],
            "1h",
            "2026-09-03",
            "2026-09-09 23:00:00",
            root=tmp_path,
            fetch=fetch,
        )
        assert len(calls) == 1

    def test_load_missing_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            pl.load_premium_index("BTCUSDT", "1h", root=tmp_path)
