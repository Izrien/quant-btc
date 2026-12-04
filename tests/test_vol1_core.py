"""Parity of the numpy forecast core with the research code (PREREG-003 §1–3).

The service runs ``src/vol1_core``; the research functions produced the
recorded PREREG-003 result and stay as reviewed. Every comparison runs both on
one seeded synthetic study with two missing bars on one day, one more missing
bar, and a day whose 25 closes are equal (RV = 0), so runs restart after gaps
and the four incomplete days are handled the same way.

Tolerance: the core evaluates the same operations in the same order as the
research code, so agreement to a few ulp is expected; rtol 1e-12 leaves room
for nothing larger.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.garch_t import GarchTFit, forecast_garch_t, garch_runs
from src.models.garch_t import garch_filter as research_garch_filter
from src.models.har import HAR_WINDOWS as RESEARCH_HAR_WINDOWS
from src.models.har import HarFit, forecast_har
from src.stats.realized import daily_realized
from src.vol1_core.garch import (
    BURN_IN,
    GarchParams,
    garch_filter,
    garch_forecast,
    initial_variance,
)
from src.vol1_core.har import HAR_WINDOWS, HarParams, har_forecast
from src.vol1_core.realized import DailySeries, daily_series, trailing_run
from tests.vol1_synthetic import (
    HAR_STUDY_BETA,
    SEED,
    STUDY_START,
    perp_frame,
    study_closes,
)

RTOL = 1e-12
"""Same operations in the same order: a few ulp at most (module docstring)."""

HAR = HarParams(beta=HAR_STUDY_BETA, s2=0.25)
GARCH = GarchParams(omega=3e-5, alpha=0.08, beta=0.88, nu=5.0)
"""``study_closes``' own (ω, α, β, ν)."""

DROPPED_BARS = (2_000, 2_001, 15_000)
"""Bar positions removed: two on 2023-12-04, one on 2025-05-29."""

ZERO_RV_DAY = 600
"""Day index (2025-05-04) whose 25 closes are set equal."""

INCOMPLETE_DAYS = ("2023-09-12", "2023-12-04", "2025-05-04", "2025-05-29")
"""The first day, the two gap days and the zero-RV day."""


def _research_har(params: HarParams) -> HarFit:
    return HarFit(beta=params.beta, s2=params.s2, n_obs=1_000, windows=params.windows)


def _research_garch(params: GarchParams) -> GarchTFit:
    return GarchTFit(
        omega=params.omega,
        alpha=params.alpha,
        beta=params.beta,
        nu=params.nu,
        converged=True,
        n_lik=1_000,
        loglik=0.0,
        status=0,
        message="synthetic",
        start=(params.omega, params.alpha, params.beta, params.nu),
        start_from_arch=False,
        n_starts=49,
        n_starts_ok=49,
        loglik_spread=0.0,
    )


def _hours_and_closes(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    hours = pd.DatetimeIndex(frame.index).tz_convert(None).to_numpy()
    return hours.astype("datetime64[h]"), frame["close"].to_numpy(dtype="float64")


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    closes = study_closes(np.random.default_rng(SEED))
    first = ZERO_RV_DAY * 24 - 1  # C_{d−1,23}, then C_{d,0} … C_{d,23}
    closes[first : first + 25] = closes[first]
    full = perp_frame(closes, start=STUDY_START)
    return full.drop(full.index[list(DROPPED_BARS)])


@pytest.fixture(scope="module")
def research_daily(frame: pd.DataFrame) -> pd.DataFrame:
    return daily_realized(frame)


@pytest.fixture(scope="module")
def core_daily(frame: pd.DataFrame) -> DailySeries:
    return daily_series(*_hours_and_closes(frame))


def test_core_and_research_share_the_prereg_constants() -> None:
    assert (HAR_WINDOWS, BURN_IN) == (RESEARCH_HAR_WINDOWS, 104)


def test_daily_series_matches_daily_realized(
    research_daily: pd.DataFrame, core_daily: DailySeries
) -> None:
    days = pd.DatetimeIndex(research_daily.index).tz_convert(None).to_numpy()

    np.testing.assert_array_equal(core_daily.days, days.astype("datetime64[D]"))
    np.testing.assert_array_equal(core_daily.complete, research_daily["complete"])
    np.testing.assert_allclose(core_daily.rv, research_daily["rv"], rtol=RTOL)
    np.testing.assert_allclose(core_daily.r, research_daily["r"], rtol=RTOL)
    incomplete = core_daily.days[~core_daily.complete].astype(str)
    assert tuple(incomplete) == INCOMPLETE_DAYS


def test_har_forecast_matches_forecast_har_at_every_defined_origin(
    research_daily: pd.DataFrame, core_daily: DailySeries
) -> None:
    research = forecast_har(_research_har(HAR), research_daily).to_numpy()
    defined = np.flatnonzero(np.isfinite(research))
    longest = HAR.windows[-1]

    core = np.array(
        [har_forecast(HAR, core_daily.rv[i - longest + 1 : i + 1]) for i in defined]
    )

    assert defined.size > 900  # every run longer than 30 days contributes
    np.testing.assert_allclose(core, research[defined], rtol=RTOL)


def test_garch_filter_matches_the_research_garch_filter() -> None:
    r = np.random.default_rng(SEED).standard_t(5.0, 500) * 0.02

    core = garch_filter(r, GARCH.omega, GARCH.alpha, GARCH.beta, 4e-4)
    research = research_garch_filter(r, GARCH.omega, GARCH.alpha, GARCH.beta, 4e-4)

    np.testing.assert_allclose(core, research, rtol=RTOL)


@pytest.mark.parametrize(
    ("run", "position"),
    [(1, "first"), (1, "middle"), (1, "last"), (3, "first"), (3, "last")],
    ids=[
        "run-after-gap-first-origin",
        "run-after-gap-mid",
        "run-after-gap-last",
        "run-after-the-second-gap-first-origin",
        "last-run-last-origin",
    ],
)
def test_garch_forecast_matches_forecast_garch_t_from_the_same_run_start(
    research_daily: pd.DataFrame,
    core_daily: DailySeries,
    run: int,
    position: str,
) -> None:
    span = garch_runs(research_daily)[run]
    start = research_daily.index.get_loc(span.first_day)
    stop = research_daily.index.get_loc(span.last_day) + 1
    origin = {
        "first": start + BURN_IN - 1,  # the first origin with a forecast
        "middle": (start + BURN_IN - 1 + stop - 1) // 2,
        "last": stop - 1,
    }[position]
    research = forecast_garch_t(_research_garch(GARCH), research_daily).to_numpy()

    core = garch_forecast(GARCH, core_daily.r[start : origin + 1])

    np.testing.assert_allclose(core, research[origin], rtol=RTOL)


def test_garch_forecast_is_defined_at_alpha_plus_beta_one(
    research_daily: pd.DataFrame, core_daily: DailySeries
) -> None:
    unit = GarchParams(omega=3e-5, alpha=0.1, beta=0.9, nu=5.0)  # 0.1 + 0.9 == 1.0
    span = garch_runs(research_daily)[1]
    start = research_daily.index.get_loc(span.first_day)
    stop = research_daily.index.get_loc(span.last_day) + 1
    research = forecast_garch_t(_research_garch(unit), research_daily).to_numpy()

    core = garch_forecast(unit, core_daily.r[start:stop])

    assert np.isfinite(core)
    np.testing.assert_allclose(core, research[stop - 1], rtol=RTOL)


@pytest.mark.parametrize("length", [104, 200])
def test_window_garch_forecast_attains_the_parity_identity(
    research_daily: pd.DataFrame, core_daily: DailySeries, length: int
) -> None:
    # A window that starts s days into research's run moves the forecast by
    # exactly β^L (σ²₀′ − σ²_research,s) (ADR-014): Δ_n = β Δ_{n−1}.
    theta = GarchParams(omega=1e-5, alpha=0.04, beta=0.95, nu=5.0)
    span = garch_runs(research_daily)[1]
    start = research_daily.index.get_loc(span.first_day)
    origin = research_daily.index.get_loc(span.last_day)
    s = origin - length + 1
    r_run = core_daily.r[start : origin + 1]
    # The full run's path, from research's run start: the core's filter, which
    # equals research's (test_garch_filter_matches_the_research_garch_filter).
    full_path = garch_filter(
        r_run, theta.omega, theta.alpha, theta.beta, initial_variance(r_run)
    )
    full = garch_forecast(theta, r_run)
    delta_0 = initial_variance(core_daily.r[s : origin + 1]) - full_path[s - start]

    windowed = garch_forecast(theta, core_daily.r[s : origin + 1])

    # Each recursion carries its own rounding: e_k ≤ u·σ²_k per step, damped
    # by β per day, so each forecast errs by O(u·max σ²/(1 − β)), about 20 u·h
    # here. The gap h_L − h is 1.7e-3·h at L = 104 and 1.9e-6·h at L = 200 on
    # this sample, so 3–6 digits cancel; the identity held to 5e-14 and 7e-11
    # when this test was written. rtol 1e-6 sits far above both.
    assert abs(windowed - full) > 1e-8 * full  # the identity is not vacuous
    np.testing.assert_allclose(windowed - full, theta.beta**length * delta_0, rtol=1e-6)


def test_har_forecast_does_not_depend_on_the_window_length(
    core_daily: DailySeries,
) -> None:
    longest = HAR.windows[-1]
    end = len(core_daily.rv)

    short = har_forecast(HAR, core_daily.rv[end - longest : end])
    long = har_forecast(HAR, core_daily.rv[end - 300 : end])

    assert short == long


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([False, True, True, True], 3),
        ([True, True, False, True], 1),
        ([True, True, True], 3),
        ([True, False], 0),
    ],
    ids=["run-after-first-day", "run-after-gap", "all-complete", "last-incomplete"],
)
def test_trailing_run_counts_complete_days_ending_at_the_last(
    flags: list[bool], expected: int
) -> None:
    assert trailing_run(np.array(flags)) == expected


@pytest.mark.parametrize(
    ("hours", "closes"),
    [
        (["2026-01-01T01", "2026-01-01T00"], [1.0, 1.0]),
        (["2026-01-01T00", "2026-01-01T00"], [1.0, 1.0]),
        (["2026-01-01T00"], [0.0]),
        (["2026-01-01T00"], [np.nan]),
        (["2026-01-01T00", "2026-01-01T01"], [1.0]),
        ([], []),
    ],
    ids=[
        "decreasing",
        "duplicate",
        "zero-close",
        "nan-close",
        "length-mismatch",
        "empty",
    ],
)
def test_daily_series_refuses_malformed_arrays(
    hours: list[str], closes: list[float]
) -> None:
    with pytest.raises(ValueError):
        daily_series(np.array(hours, dtype="datetime64[h]"), np.array(closes))


def test_daily_series_refuses_open_times_finer_than_an_hour() -> None:
    # Flooring 00:30 to 00:00 would silently move a close to another bar.
    minutes = np.array(["2026-01-01T00:30"], dtype="datetime64[m]")

    with pytest.raises(ValueError, match=r"datetime64\[h\]"):
        daily_series(minutes, np.array([1.0]))


def test_garch_forecast_refuses_a_run_shorter_than_b() -> None:
    with pytest.raises(ValueError, match="at least 104"):
        garch_forecast(GARCH, np.full(BURN_IN - 1, 0.01))
