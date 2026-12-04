"""log-HAR-RV features, fit and forecast (PREREG-003 §3 M1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from src.models import har
from src.models.har import HarFit, fit_har, forecast_har, har_features
from src.stats.realized import daily_realized
from tests.vol1_synthetic import (
    SEED,
    daily_frame,
    hourly_closes,
    perp_frame,
    simulate_log_har,
)

TRUE_BETA = (-0.8, 0.35, 0.30, 0.25)
SIGMA_EPS = 0.5
N_PAIRS = 20_000


@dataclass(frozen=True)
class _Simulation:
    daily: pd.DataFrame
    fit: HarFit
    x: np.ndarray  # features at the usable origins
    y: np.ndarray  # ln RV_{t+1} at those origins


def _after_last_day(daily: pd.DataFrame) -> date:
    last: pd.Timestamp = daily.index[-1]
    return (last + pd.Timedelta(days=1)).date()


@pytest.fixture(scope="module")
def simulation() -> _Simulation:
    rng = np.random.default_rng(SEED)
    rv = simulate_log_har(N_PAIRS + 30, TRUE_BETA, SIGMA_EPS, rng)
    daily = daily_frame(rv, np.sqrt(rv))
    fit = fit_har(daily, _after_last_day(daily))
    features = har_features(daily)
    usable = features["const"].notna().to_numpy()[:-1]
    x = features.to_numpy()[:-1][usable]
    y = np.log(rv[1:][usable])
    return _Simulation(daily=daily, fit=fit, x=x, y=y)


def test_features_are_logs_of_trailing_means() -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 40))
    daily = daily_frame(rv, np.sqrt(rv))

    features = har_features(daily)

    t = 35
    expected = [
        1.0,
        math.log(rv[t]),
        math.log(np.mean(rv[t - 6 : t + 1])),
        math.log(np.mean(rv[t - 29 : t + 1])),
    ]
    assert list(features.columns) == ["const", "log_rv_1", "log_rv_7", "log_rv_30"]
    # rtol 1e-13: a window mean summed in a different order differs by a few ulp.
    np.testing.assert_allclose(features.iloc[t].to_numpy(), expected, rtol=1e-13)


def test_features_need_every_day_of_the_longest_window() -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 120))
    complete = np.ones(120, dtype=bool)
    complete[50] = False
    daily = daily_frame(rv, np.sqrt(rv), complete)

    defined = har_features(daily)["const"].notna().to_numpy()

    expected = np.zeros(120, dtype=bool)
    expected[29:50] = True  # t−29 … t inside days 0 … 49
    expected[80:] = True  # t−29 ≥ 51
    np.testing.assert_array_equal(defined, expected)


def test_robustness_windows_set_the_columns_and_the_requirement() -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 60))
    daily = daily_frame(rv, np.sqrt(rv))

    features = har_features(daily, har.HAR_WINDOWS_ROBUST)

    assert har.HAR_WINDOWS_ROBUST == (1, 5, 22)
    assert list(features.columns) == ["const", "log_rv_1", "log_rv_5", "log_rv_22"]
    assert features["const"].notna().to_numpy().argmax() == 21


def test_fit_uses_only_pairs_whose_target_is_before_the_cutoff() -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 200))
    complete = np.ones(200, dtype=bool)
    complete[100] = False
    daily = daily_frame(rv, np.sqrt(rv), complete)
    cutoff = daily.index[150].date()

    fit = fit_har(daily, cutoff)

    # Origins 29 … 98 (70 pairs) and 130 … 148 (19): origin 99 targets the
    # incomplete day 100, origins 100 … 129 have it in their window, and
    # origin 149 targets the cutoff day itself, which `<=` would admit (90).
    assert fit.n_obs == 89
    assert fit == fit_har(daily.iloc[:150], cutoff)


def test_recovers_simulated_log_har_coefficients(simulation: _Simulation) -> None:
    ols = sm.OLS(simulation.y, simulation.x).fit()

    assert simulation.fit.n_obs == N_PAIRS
    assert simulation.fit.windows == (1, 7, 30)
    errors = np.abs(np.asarray(simulation.fit.beta) - np.asarray(TRUE_BETA))
    # 4 SE and 4σ²√(2/n): spec test 3's bands.
    assert np.all(errors < 4.0 * ols.bse), (simulation.fit.beta, ols.bse)
    s2_tolerance = 4.0 * SIGMA_EPS**2 * math.sqrt(2.0 / N_PAIRS)
    assert abs(simulation.fit.s2 - SIGMA_EPS**2) < s2_tolerance, simulation.fit.s2


def test_fit_equals_ordinary_least_squares(simulation: _Simulation) -> None:
    ols = sm.OLS(simulation.y, simulation.x).fit()

    # rtol 1e-10: lstsq (SVD) and statsmodels (pinv) solve the same
    # well-conditioned normal equations by different factorizations.
    np.testing.assert_allclose(simulation.fit.beta, ols.params, rtol=1e-10)
    np.testing.assert_allclose(simulation.fit.s2, ols.ssr / (N_PAIRS - 4), rtol=1e-10)


def test_mean_correction_removes_the_lognormal_bias(simulation: _Simulation) -> None:
    forecasts = forecast_har(simulation.fit, simulation.daily).to_numpy()[:-1]
    defined = ~np.isnan(forecasts)
    realized = simulation.daily["rv"].to_numpy()[1:][defined]
    median_forecast = np.exp(simulation.x @ np.asarray(simulation.fit.beta))

    corrected_ratio = float(np.mean(realized / forecasts[defined]))
    median_ratio = float(np.mean(realized / median_forecast))

    # [0.98, 1.02] and ±0.02: spec test 4's bands; the ratio's MC s.e. is ≈ 0.004.
    assert 0.98 <= corrected_ratio <= 1.02, corrected_ratio
    assert abs(median_ratio - math.exp(SIGMA_EPS**2 / 2.0)) < 0.02, median_ratio


def test_forecast_is_exp_of_the_linear_index_plus_half_s2(
    simulation: _Simulation,
) -> None:
    forecasts = forecast_har(simulation.fit, simulation.daily)
    features = har_features(simulation.daily)
    defined = features["const"].notna().to_numpy()

    expected = np.exp(
        features.to_numpy()[defined] @ np.asarray(simulation.fit.beta)
        + simulation.fit.s2 / 2.0
    )

    # rtol 1e-13: a dot product and a column-by-column sum round differently.
    np.testing.assert_allclose(forecasts.to_numpy()[defined], expected, rtol=1e-13)
    assert forecasts.to_numpy()[~defined].size == 29
    assert np.isnan(forecasts.to_numpy()[~defined]).all()


@pytest.mark.parametrize("origin", [45, 150])
def test_closes_after_day_t_change_no_feature_fit_or_forecast_up_to_t(
    origin: int,
) -> None:
    rng = np.random.default_rng(SEED)
    closes = hourly_closes(220, rng)
    perturbed = closes.copy()
    after = slice(24 * (origin + 1), None)
    perturbed[after] *= np.exp(rng.normal(0.0, 0.05, perturbed[after].size))
    base = daily_realized(perp_frame(closes))
    moved = daily_realized(perp_frame(perturbed))
    cutoff = base.index[origin + 1].date()

    base_fit, moved_fit = fit_har(base, cutoff), fit_har(moved, cutoff)

    upto = slice(None, origin + 1)
    pd.testing.assert_frame_equal(
        har_features(base).iloc[upto], har_features(moved).iloc[upto], check_exact=True
    )
    assert base_fit == moved_fit
    pd.testing.assert_series_equal(
        forecast_har(base_fit, base).iloc[upto],
        forecast_har(moved_fit, moved).iloc[upto],
        check_exact=True,
    )


def test_fit_with_too_few_pairs_raises() -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 34))
    daily = daily_frame(rv, np.sqrt(rv))

    with pytest.raises(ValueError, match="pairs"):
        fit_har(daily, _after_last_day(daily))  # 4 pairs for 4 coefficients


def test_fit_with_a_rank_deficient_design_raises() -> None:
    rv = np.full(80, 1e-4)  # every feature is a constant
    daily = daily_frame(rv, np.sqrt(rv))

    with pytest.raises(ValueError, match="rank"):
        fit_har(daily, _after_last_day(daily))


@pytest.mark.parametrize("windows", [(), (0, 7, 30), (7, 7, 30), (1, -5, 22)])
def test_invalid_windows_raise(windows: tuple[int, ...]) -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 40))

    with pytest.raises(ValueError, match="windows"):
        har_features(daily_frame(rv, np.sqrt(rv)), windows)


@pytest.mark.parametrize("name", ["har_features", "fit_har", "forecast_har"])
def test_public_function_cites_its_prereg_section(name: str) -> None:
    function = getattr(har, name)

    assert callable(function)
    assert function.__doc__ is not None and "§3" in function.__doc__


def test_forecast_rejects_a_fit_whose_coefficients_do_not_match_its_windows() -> None:
    rv = np.exp(np.random.default_rng(SEED).normal(-8.0, 0.5, 40))
    fit = HarFit(beta=(0.1, 0.9), s2=0.25, n_obs=10, windows=(1, 7, 30))

    with pytest.raises(ValueError, match="coefficients"):
        forecast_har(fit, daily_frame(rv, np.sqrt(rv)))


def test_repeated_calls_are_bit_identical(simulation: _Simulation) -> None:
    cutoff = _after_last_day(simulation.daily)

    assert fit_har(simulation.daily, cutoff) == simulation.fit
    pd.testing.assert_series_equal(
        forecast_har(simulation.fit, simulation.daily),
        forecast_har(simulation.fit, simulation.daily),
        check_exact=True,
    )
