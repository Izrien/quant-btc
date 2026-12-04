"""The request contract of ADR-014, on the core and without HTTP.

``src.vol1_core.contract.forecast_both`` refuses a window with a
:class:`ContractError` naming the rule that failed; ``tests/test_api.py``
checks the same rules over HTTP. Windows come from the seeded stdlib generator
the API tests and CI's Docker job use (``tests/api_synthetic.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from src.models.garch_t import GarchTFit, forecast_garch_t
from src.models.har import HarFit, forecast_har
from src.stats.realized import daily_realized
from src.vol1_core.contract import (
    HAR_DAYS,
    MAX_CLOSES,
    MIN_GARCH_CLOSES,
    MIN_HAR_CLOSES,
    ContractError,
    forecast_both,
)
from src.vol1_core.garch import BURN_IN, GarchParams
from src.vol1_core.har import HarParams
from tests.api_synthetic import LAST_DAY, hourly_closes
from tests.vol1_synthetic import (
    HAR_STUDY_BETA,
    SEED,
    STUDY_START,
    perp_frame,
    study_closes,
)

HAR = HarParams(beta=HAR_STUDY_BETA, s2=0.25)
GARCH = GarchParams(omega=3e-5, alpha=0.08, beta=0.88, nu=5.0)

Mutation = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]

RTOL = 1e-12
"""Same operations in the same order as research (tests/test_vol1_core.py)."""


def _arrays(n_days: int, last_day: date = LAST_DAY) -> tuple[np.ndarray, np.ndarray]:
    pairs = hourly_closes(n_days, last_day)
    hours = np.array([t.replace(tzinfo=None) for t, _ in pairs], dtype="datetime64[h]")
    return hours, np.array([c for _, c in pairs], dtype="float64")


def _bar(day: date, hour: int) -> np.datetime64:
    return np.datetime64(f"{day.isoformat()}T{hour:02d}", "h")


def _without(
    hours: np.ndarray, closes: np.ndarray, *drop: np.datetime64
) -> tuple[np.ndarray, np.ndarray]:
    keep = ~np.isin(hours, np.array(drop, dtype="datetime64[h]"))
    return hours[keep], closes[keep]


def _refusal(
    hours: np.ndarray, closes: np.ndarray, earliest: date | None = None
) -> ContractError:
    with pytest.raises(ContractError) as caught:
        forecast_both(HAR, GARCH, hours, closes, earliest_origin=earliest)
    return caught.value


def test_minimum_lengths_follow_from_the_windows() -> None:
    assert (MIN_HAR_CLOSES, MIN_GARCH_CLOSES, MAX_CLOSES) == (721, 2_497, 8_785)


def test_minimal_window_of_2497_closes_is_accepted() -> None:
    hours, closes = _arrays(BURN_IN)

    result = forecast_both(HAR, GARCH, hours, closes)

    assert hours.size == MIN_GARCH_CLOSES
    assert (result.origin, result.garch_run_days) == (LAST_DAY, BURN_IN)
    assert result.log_har_rv > 0.0 and result.garch_1_1_t > 0.0


def test_one_close_short_of_the_garch_minimum_is_refused() -> None:
    hours, closes = _arrays(BURN_IN)

    error = _refusal(hours[1:], closes[1:])  # day t − 103 loses C_{t−104,23}

    assert error.code == "garch_shortfall"
    assert "has 103 days, 1 short" in str(error)


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda h, c: (h[:-1], c[:-1]), "origin_not_bar_23"),
        (lambda h, c: _without(h, c, _bar(LAST_DAY, 12)), "origin_incomplete"),
        (
            lambda h, c: (h, np.concatenate([c[:-25], np.full(25, c[-25])])),
            "origin_rv_zero",
        ),
        (
            lambda h, c: (h[-(MIN_HAR_CLOSES - 1) :], c[-(MIN_HAR_CLOSES - 1) :]),
            "har_shortfall",
        ),
        (
            lambda h, c: _without(h, c, _bar(LAST_DAY - timedelta(days=10), 5)),
            "har_shortfall",
        ),
        (
            lambda h, c: _without(h, c, _bar(LAST_DAY - timedelta(days=50), 5)),
            "garch_shortfall",
        ),
    ],
    ids=[
        "last-close-not-bar-23",
        "origin-day-incomplete",
        "origin-rv-zero",
        "720-closes",
        "gap-inside-the-last-30-days",
        "gap-inside-the-last-104-days",
    ],
)
def test_contract_refuses_a_window_with_the_failed_rule(
    mutate: Mutation, code: str
) -> None:
    hours, closes = mutate(*_arrays(120))

    assert _refusal(hours, closes).code == code


def test_exactly_the_har_minimum_passes_har_and_fails_garch() -> None:
    hours, closes = _arrays(HAR_DAYS)  # 721 closes: days t − 29 … t complete

    error = _refusal(hours, closes)

    assert hours.size == MIN_HAR_CLOSES
    assert error.code == "garch_shortfall"


def test_origin_before_the_as_of_date_is_refused() -> None:
    hours, closes = _arrays(120)

    error = _refusal(hours, closes, earliest=LAST_DAY + timedelta(days=1))

    assert error.code == "origin_before_as_of"


def test_origin_on_the_as_of_date_is_accepted() -> None:
    hours, closes = _arrays(120)

    result = forecast_both(HAR, GARCH, hours, closes, earliest_origin=LAST_DAY)

    assert result.origin == LAST_DAY


def test_shortfall_message_names_the_missing_days() -> None:
    gap_day = LAST_DAY - timedelta(days=50)
    hours, closes = _without(*_arrays(120), _bar(gap_day, 5))

    message = str(_refusal(hours, closes))

    first = (gap_day + timedelta(days=1)).isoformat()
    assert f"starts {first} and has 50 days, 54 short" in message
    assert "2,497 closes" in message


def test_closes_before_the_last_gap_do_not_change_the_forecast() -> None:
    gap_day = LAST_DAY - timedelta(days=200)
    hours, closes = _without(*_arrays(300), _bar(gap_day, 5))
    after = hours >= _bar(gap_day, 23)  # C_{s−1,23}, then the run's own closes

    with_history = forecast_both(HAR, GARCH, hours, closes)
    trimmed = forecast_both(HAR, GARCH, hours[after], closes[after])

    assert with_history == trimmed
    assert with_history.garch_run_days == 200


def test_forecast_both_matches_the_research_forecasts_on_the_study() -> None:
    closes = study_closes(np.random.default_rng(SEED))
    frame = perp_frame(closes, start=STUDY_START)
    daily = daily_realized(frame)
    har_fit = HarFit(beta=HAR.beta, s2=HAR.s2, n_obs=1_000, windows=HAR.windows)
    garch_fit = GarchTFit(
        omega=GARCH.omega,
        alpha=GARCH.alpha,
        beta=GARCH.beta,
        nu=GARCH.nu,
        converged=True,
        n_lik=1_000,
        loglik=0.0,
        status=0,
        message="synthetic",
        start=(GARCH.omega, GARCH.alpha, GARCH.beta, GARCH.nu),
        start_from_arch=False,
        n_starts=49,
        n_starts_ok=49,
        loglik_spread=0.0,
    )
    hours = pd.DatetimeIndex(frame.index).tz_convert(None).to_numpy()

    result = forecast_both(HAR, GARCH, hours.astype("datetime64[h]"), closes)

    assert result.origin == daily.index[-1].date()
    assert result.garch_run_days == len(daily) - 1  # every day but the first
    np.testing.assert_allclose(
        result.log_har_rv, forecast_har(har_fit, daily).iloc[-1], rtol=RTOL
    )
    np.testing.assert_allclose(
        result.garch_1_1_t, forecast_garch_t(garch_fit, daily).iloc[-1], rtol=RTOL
    )
