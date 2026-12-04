"""Archive fallback (PREREG-000 A4 §0 source): daily zips from data.binance.vision.

The committed fixture ``SRMUSDT-1h-2022-11-01.zip`` is the exact archive file
that was verified (HTTP 200, 24 rows; SRMUSDT is delisted and absent from
exchangeInfo). Parsing goes through the same ``_raw_klines_to_df`` path and
the same ``PerpKlineSchema`` as the REST loader.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

import src.data.binance_archive as ba
from src.data.schemas import PERP_MARKET, validate_perp_frame

FIXTURES = Path(__file__).parent / "fixtures" / "perp"


@pytest.fixture(scope="module")
def srm_zip() -> bytes:
    return (FIXTURES / "SRMUSDT-1h-2022-11-01.zip").read_bytes()


def test_zip_parses_to_24_api_shaped_rows(srm_zip: bytes) -> None:
    rows = ba.rows_from_zip(srm_zip)
    assert len(rows) == 24
    assert len(rows[0]) == 12
    assert int(rows[0][0]) == int(pd.Timestamp("2022-11-01", tz="UTC").value // 10**6)
    assert int(rows[-1][0]) == int(
        pd.Timestamp("2022-11-01 23:00", tz="UTC").value // 10**6
    )


def test_archive_url_layout() -> None:
    assert ba.archive_url("SRMUSDT", "1h", date(2022, 11, 1)) == (
        "https://data.binance.vision/data/futures/um/daily/klines/SRMUSDT/1h/SRMUSDT-1h-2022-11-01.zip"
    )


def test_get_perp_klines_archive_validates_with_market(srm_zip: bytes) -> None:
    served: dict[date, bytes | None] = {
        date(2022, 11, 1): srm_zip,
        date(2022, 11, 2): None,
    }

    def download(symbol: str, interval: str, day: date) -> bytes | None:
        return served[day]

    df = ba.get_perp_klines_archive(
        "SRMUSDT",
        "1h",
        "2022-11-01",
        "2022-11-02 23:00:00",
        download=download,
        download_monthly=lambda *_: None,  # A5: no monthly fetch in a unit test
    )
    validate_perp_frame(df)
    assert len(df) == 24 and (df["market"] == PERP_MARKET).all()
    assert df.index[0] == pd.Timestamp("2022-11-01", tz="UTC")
    assert df["open"].dtype == "float64" and df["trades"].dtype == "int64"


def test_missing_day_is_skipped_not_fatal(srm_zip: bytes) -> None:
    df = ba.get_perp_klines_archive(
        "SRMUSDT",
        "1h",
        "2022-11-01",
        "2022-11-01 23:00:00",
        download=lambda *_: None,
        download_monthly=lambda *_: None,
    )
    assert df.empty and "market" in df.columns


@pytest.mark.network
def test_live_srm_day_matches_fixture(srm_zip: bytes) -> None:
    live = ba.download_daily_zip("SRMUSDT", "1h", date(2022, 11, 1))
    assert live is not None and ba.rows_from_zip(live) == ba.rows_from_zip(srm_zip)


# ---------------------------------------------------------------------------
# PREREG-000 Amendment A5 — monthly file as fallback, equality-checked
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sxp_daily_1004() -> bytes:
    return (FIXTURES / "SXPUSDT-1h-2025-10-04.zip").read_bytes()


@pytest.fixture(scope="module")
def sxp_monthly_2510() -> bytes:
    return (FIXTURES / "SXPUSDT-1h-2025-10.zip").read_bytes()


def test_a5_equality_check_daily_vs_monthly_on_2025_10_04(
    sxp_daily_1004: bytes, sxp_monthly_2510: bytes
) -> None:
    """A5's recorded check: the daily file and the monthly file agree on every field for 2025-10-04."""
    daily = ba.rows_from_zip(sxp_daily_1004)
    monthly_day = ba.rows_for_day(ba.rows_from_zip(sxp_monthly_2510), date(2025, 10, 4))
    assert len(daily) == 24 and len(monthly_day) == 24
    assert daily == monthly_day


def test_a5_monthly_url_layout() -> None:
    assert ba.monthly_archive_url("SXPUSDT", "1h", date(2025, 10, 5)) == (
        "https://data.binance.vision/data/futures/um/monthly/klines/SXPUSDT/1h/SXPUSDT-1h-2025-10.zip"
    )


def test_a5_daily_404_falls_back_to_the_monthly_file(sxp_monthly_2510: bytes) -> None:
    """SXPUSDT 2025-10-05: daily file absent → the day's 24 bars come from the monthly file."""
    monthly_calls: list[tuple[str, str, date]] = []

    def download_daily(symbol: str, interval: str, day: date) -> bytes | None:
        return None  # every daily file absent in this window

    def download_monthly(symbol: str, interval: str, day: date) -> bytes | None:
        monthly_calls.append((symbol, interval, day))
        return sxp_monthly_2510

    df = ba.get_perp_klines_archive(
        "SXPUSDT",
        "1h",
        "2025-10-05",
        "2025-10-05 23:00:00",
        download=download_daily,
        download_monthly=download_monthly,
    )
    validate_perp_frame(df)
    assert len(df) == 24
    assert df.index[0] == pd.Timestamp("2025-10-05", tz="UTC")
    assert df.index[-1] == pd.Timestamp("2025-10-05 23:00", tz="UTC")
    assert len(monthly_calls) == 1  # one month, fetched once


def test_a5_day_absent_from_both_files_stays_missing() -> None:
    df = ba.get_perp_klines_archive(
        "SXPUSDT",
        "1h",
        "2025-10-05",
        "2025-10-05 23:00:00",
        download=lambda *_: None,
        download_monthly=lambda *_: None,
    )
    assert df.empty
