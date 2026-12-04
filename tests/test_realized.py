"""Hourly closes to daily RV, return and completeness (PREREG-003 §1–2)."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date, datetime

import numpy as np
import pandas as pd
import pandera.errors
import pytest

from src.stats.realized import daily_realized, utc_day, validate_daily_frame
from tests.vol1_synthetic import SEED, daily_frame, hourly_closes, perp_frame


def _three_day_closes() -> np.ndarray:
    """72 closes whose hourly log returns are known and all non-zero."""
    k = np.arange(72)
    increments = 0.004 * np.sin(1.7 * k + 0.3) + 0.001
    return 100.0 * np.exp(np.cumsum(increments))


def _hand_rv_and_r(window: list[float]) -> tuple[float, float]:
    """``Σ_j ln(C_j / C_{j−1})²`` and ``ln(C_23 / C_{−1})`` over 25 closes."""
    rv = sum(math.log(window[j] / window[j - 1]) ** 2 for j in range(1, 25))
    return rv, math.log(window[24] / window[0])


def test_three_day_frame_has_one_incomplete_first_day() -> None:
    daily = daily_realized(perp_frame(_three_day_closes()))

    assert list(daily.index) == list(
        pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    )
    assert daily["complete"].tolist() == [False, True, True]
    assert np.isnan(daily["rv"].iloc[0]) and np.isnan(daily["r"].iloc[0])


# Day 1 uses closes 23 … 47 (C_{0,23} … C_{1,23}); day 2 uses 47 … 71.
@pytest.mark.parametrize(("row", "start"), [(1, 23), (2, 47)])
def test_rv_and_r_equal_a_hand_computation(row: int, start: int) -> None:
    closes = _three_day_closes()

    daily = daily_realized(perp_frame(closes))

    rv, r = _hand_rv_and_r(closes[start : start + 25].tolist())
    # rtol 1e-12: the loop and the vectorized sum round differently,
    # by a few ulp over 24 terms.
    np.testing.assert_allclose(daily["rv"].iloc[row], rv, rtol=1e-12)
    np.testing.assert_allclose(daily["r"].iloc[row], r, rtol=1e-12)


@pytest.mark.parametrize(("row", "start"), [(1, 23), (2, 47)])
def test_daily_return_is_the_sum_of_hourly_returns(row: int, start: int) -> None:
    closes = _three_day_closes()

    daily = daily_realized(perp_frame(closes))

    window = closes[start : start + 25]
    hourly_sum = float(np.sum(np.log(window[1:] / window[:-1])))
    # atol 1e-14: 24 log ratios, each below 0.01 and exact to ~1 ulp,
    # telescope to ln(C_23 / C_{-1}).
    np.testing.assert_allclose(daily["r"].iloc[row], hourly_sum, rtol=0.0, atol=1e-14)


@pytest.mark.parametrize("hour", [0, 11, 22])
def test_missing_bar_before_hour_23_makes_only_its_day_incomplete(hour: int) -> None:
    frame = perp_frame(hourly_closes(4, np.random.default_rng(SEED)))
    frame = frame.drop(frame.index[2 * 24 + hour])

    daily = daily_realized(frame)

    assert daily["complete"].tolist() == [False, True, False, True]
    assert np.isnan(daily["rv"].iloc[2]) and np.isnan(daily["r"].iloc[2])


def test_missing_bar_at_hour_23_makes_its_day_and_the_next_incomplete() -> None:
    frame = perp_frame(hourly_closes(5, np.random.default_rng(SEED)))
    frame = frame.drop(frame.index[1 * 24 + 23])

    daily = daily_realized(frame)

    assert daily["complete"].tolist() == [False, False, False, True, True]


def test_flat_day_is_incomplete() -> None:
    closes = hourly_closes(3, np.random.default_rng(SEED))
    closes[24:48] = closes[23]  # C_{t−1,23} = C_{t,0} = … = C_{t,23}: RV_t = 0

    daily = daily_realized(perp_frame(closes))

    assert daily["complete"].tolist() == [False, False, True]
    assert np.isnan(daily["rv"].iloc[1])


@pytest.mark.parametrize("first_hour", [0, 23])
def test_first_day_of_any_frame_is_incomplete(first_hour: int) -> None:
    frame = perp_frame(hourly_closes(3, np.random.default_rng(SEED))).iloc[first_hour:]

    daily = daily_realized(frame)

    assert not daily["complete"].iloc[0]
    assert daily["complete"].iloc[1:].all()


def test_a_day_without_bars_is_an_incomplete_row() -> None:
    frame = perp_frame(hourly_closes(5, np.random.default_rng(SEED)))
    frame = frame.drop(frame.index[2 * 24 : 3 * 24])

    daily = daily_realized(frame)

    assert len(daily) == 5
    assert daily["complete"].tolist() == [False, True, False, False, True]


def test_output_columns_and_dtypes() -> None:
    daily = daily_realized(perp_frame(hourly_closes(3, np.random.default_rng(SEED))))

    assert list(daily.columns) == ["rv", "r", "complete"]
    assert daily["rv"].dtype == np.float64 and daily["r"].dtype == np.float64
    assert daily["complete"].dtype == bool
    assert daily.index.name == "day"


@pytest.mark.parametrize("origin", [3, 40, 99])
def test_closes_after_day_t_change_no_earlier_row(origin: int) -> None:
    rng = np.random.default_rng(SEED)
    closes = hourly_closes(100, rng)
    perturbed = closes.copy()
    after = slice(24 * (origin + 1), None)  # bars opening after day t ends
    perturbed[after] *= np.exp(rng.normal(0.0, 0.05, perturbed[after].size))

    base = daily_realized(perp_frame(closes))
    moved = daily_realized(perp_frame(perturbed))

    pd.testing.assert_frame_equal(
        base.iloc[: origin + 1], moved.iloc[: origin + 1], check_exact=True
    )


def test_a_spot_frame_is_rejected() -> None:
    frame = perp_frame(hourly_closes(3, np.random.default_rng(SEED)))

    with pytest.raises(pandera.errors.SchemaError):
        daily_realized(frame.drop(columns="market"))


def test_a_bar_off_the_hour_is_rejected() -> None:
    frame = perp_frame(hourly_closes(3, np.random.default_rng(SEED)))
    frame.index = frame.index + pd.Timedelta(minutes=30)

    with pytest.raises(ValueError, match="on the hour"):
        daily_realized(frame)


def test_an_empty_frame_is_rejected() -> None:
    frame = perp_frame(hourly_closes(1, np.random.default_rng(SEED))).iloc[:0]

    with pytest.raises(ValueError, match="empty"):
        daily_realized(frame)


def test_utc_day_is_the_daily_index_label() -> None:
    assert utc_day(date(2024, 9, 11)) == pd.Timestamp("2024-09-11", tz="UTC")


def test_utc_day_rejects_a_datetime() -> None:
    with pytest.raises(TypeError, match="date"):
        utc_day(datetime(2024, 9, 11, 12))


def test_validate_daily_frame_accepts_the_realized_output() -> None:
    daily = daily_realized(perp_frame(hourly_closes(4, np.random.default_rng(SEED))))

    assert validate_daily_frame(daily, ("rv", "r")) is daily


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.iloc[:0], "empty"),
        (lambda f: f.tz_convert("Europe/Madrid"), "UTC"),
        (lambda f: f.set_axis(f.index + pd.Timedelta(hours=1)), "midnight"),
        (lambda f: f.drop(f.index[2]), "consecutive"),
        (lambda f: f.drop(columns="rv"), "rv"),
        (lambda f: f.assign(complete=f["complete"].astype(int)), "bool"),
        (lambda f: f.assign(rv=f["rv"].where(f.index != f.index[1], np.inf)), "finite"),
        (lambda f: f.assign(rv=f["rv"].where(f.index != f.index[1], -1.0)), "positive"),
        (lambda f: f.set_axis(np.arange(len(f))), "DatetimeIndex"),
    ],
)
def test_validate_daily_frame_rejects_a_malformed_frame(
    mutate: Callable[[pd.DataFrame], pd.DataFrame], message: str
) -> None:
    bad = mutate(daily_frame(np.full(5, 1e-4), np.full(5, 0.01)))

    with pytest.raises(ValueError, match=message):
        validate_daily_frame(bad, ("rv", "r"))


def test_repeated_calls_are_bit_identical() -> None:
    frame = perp_frame(hourly_closes(30, np.random.default_rng(SEED)))

    pd.testing.assert_frame_equal(
        daily_realized(frame), daily_realized(frame), check_exact=True
    )
