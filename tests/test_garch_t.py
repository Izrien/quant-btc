"""GARCH(1,1)-t runs, burn-in, filter, QMLE and forecast (PREREG-003 §3 M2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
import pytest
from arch import arch_model
from scipy import stats
from scipy.optimize import OptimizeResult, minimize

from src.models import garch_t
from src.models.garch_t import (
    BURN_IN,
    GarchTFit,
    fit_garch_t,
    forecast_garch_t,
    garch_filter,
    garch_runs,
    garch_t_loglik,
    garch_t_loglik_terms,
)
from src.stats.realized import daily_realized
from tests.vol1_synthetic import (
    PCT,
    SEED,
    daily_frame,
    hourly_closes,
    perp_frame,
    simulate_garch_t,
)

TRUE_PCT = (0.05, 0.08, 0.90, 5.0)
"""(ω, α, β, ν) in arch's pct units, as the estimator test plan states them."""

HARD_PCT = (0.30, 0.08, 0.88, 4.0)
"""BTC-like (ω, α, β, ν) of the stats review's hard case."""

AMENDMENT_GRID = [
    (alpha, persistence, nu)
    for alpha in (0.02, 0.05, 0.10, 0.20)
    for persistence in (0.80, 0.90, 0.95, 0.99)
    for nu in (4.0, 8.0, 20.0)
]
"""PREREG-003 Amendment A1's grid, (α, α + β, ν), written out independently."""


def _after_last_day(daily: pd.DataFrame) -> date:
    last: pd.Timestamp = daily.index[-1]
    return (last + pd.Timedelta(days=1)).date()


def _decimal_frame(
    r_pct: np.ndarray, complete: np.ndarray | None = None
) -> pd.DataFrame:
    r = r_pct / PCT
    return daily_frame(r**2 + 1e-8, r, complete)


def _fixed_fit(alpha: float, beta: float, omega: float = 2e-6) -> GarchTFit:
    return GarchTFit(
        omega=omega,
        alpha=alpha,
        beta=beta,
        nu=5.0,
        converged=True,
        n_lik=1,
        loglik=0.0,
        status=0,
        message="fixed by the test",
        start=(omega, alpha, beta, 5.0),
        start_from_arch=True,
        n_starts=49,
        n_starts_ok=49,
        loglik_spread=0.0,
    )


def _split_by_incomplete(lengths: list[int]) -> np.ndarray:
    """Completeness flags for runs of ``lengths``, one incomplete day between each."""
    flags: list[bool] = []
    for i, n in enumerate(lengths):
        if i:
            flags.append(False)
        flags.extend([True] * n)
    return np.asarray(flags)


@dataclass(frozen=True)
class _Qmle:
    daily: pd.DataFrame
    cutoff: date
    fit: GarchTFit


@pytest.fixture(scope="module")
def qmle() -> _Qmle:
    r_pct = simulate_garch_t(3_000, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct)
    cutoff = _after_last_day(daily)
    return _Qmle(daily=daily, cutoff=cutoff, fit=fit_garch_t(daily, cutoff))


# --- Test 5: filter and likelihood parity with arch ---------------------------


def test_filter_and_likelihood_match_arch_at_fixed_parameters() -> None:
    r = simulate_garch_t(2_000, *TRUE_PCT, np.random.default_rng(SEED))
    fixed = arch_model(
        r, mean="Zero", vol="GARCH", p=1, q=1, dist="StudentsT", rescale=False
    ).fix(list(TRUE_PCT))
    arch_sigma2 = np.asarray(fixed.conditional_volatility) ** 2

    path = garch_filter(r, *TRUE_PCT[:3], sigma2_0=float(arch_sigma2[0]))
    total = float(np.sum(garch_t_loglik_terms(r, path, TRUE_PCT[3])))

    # rtol 1e-12: same recursion; arch reports √σ², which squares back to
    # within an ulp.
    np.testing.assert_allclose(path, arch_sigma2, rtol=1e-12)
    # atol 1e-9: spec test 5's tolerance on a sum of 2,000 terms.
    np.testing.assert_allclose(total, fixed.loglikelihood, rtol=0.0, atol=1e-9)


def test_density_terms_equal_a_scaled_student_t() -> None:
    rng = np.random.default_rng(SEED)
    r, sigma2, nu = rng.normal(0.0, 1.5, 500), rng.gamma(2.0, 1.2, 500), 5.0

    terms = garch_t_loglik_terms(r, sigma2, nu)

    # r = σ z with z a unit-variance t(ν): r ~ t(ν) scaled by √(σ²(ν − 2)/ν).
    reference = stats.t.logpdf(r, nu, scale=np.sqrt(sigma2 * (nu - 2.0) / nu))
    # rtol 1e-12: arch and scipy evaluate the same log density differently.
    np.testing.assert_allclose(terms, reference, rtol=1e-12)


# --- Test 6: the initial value enters with weight exactly βⁿ ------------------


@pytest.mark.parametrize(("alpha", "beta"), [(0.08, 0.90), (0.03, 0.97)])
def test_initial_variance_enters_with_weight_beta_to_the_n(
    alpha: float, beta: float
) -> None:
    r = simulate_garch_t(201, *TRUE_PCT, np.random.default_rng(SEED))
    sigma2_0 = 2.5
    # δ is large so that β²⁰⁰δ stays far above the paths' own rounding error
    # (about eps·σ²/(1 − β)); the identity is linear in δ, so its size is
    # immaterial in exact arithmetic.
    delta = 1e6

    base = garch_filter(r, 0.05, alpha, beta, sigma2_0)
    shifted = garch_filter(r, 0.05, alpha, beta, sigma2_0 + delta)

    np.testing.assert_allclose(
        shifted - base, beta ** np.arange(201) * delta, rtol=1e-10
    )


# --- Test 7: runs and burn-in -------------------------------------------------


def test_one_incomplete_day_splits_the_data_into_two_runs() -> None:
    r_pct = simulate_garch_t(300, *TRUE_PCT, np.random.default_rng(SEED))
    complete = np.ones(300, dtype=bool)
    complete[150] = False
    daily = _decimal_frame(r_pct, complete)

    runs = garch_runs(daily)

    assert [(run.first_day, run.last_day, run.n_days) for run in runs] == [
        (daily.index[0], daily.index[149], 150),
        (daily.index[151], daily.index[299], 149),
    ]


def test_each_run_starts_from_the_mean_square_of_its_own_burn_in() -> None:
    r_pct = simulate_garch_t(300, *TRUE_PCT, np.random.default_rng(SEED))
    complete = np.ones(300, dtype=bool)
    complete[150] = False
    r = _decimal_frame(r_pct, complete)["r"].to_numpy()

    runs = garch_runs(_decimal_frame(r_pct, complete))

    for run, start in zip(runs, (0, 151), strict=True):
        # rtol 1e-15: the same mean of the same B squares.
        np.testing.assert_allclose(
            run.sigma2_0, np.mean(r[start : start + BURN_IN] ** 2), rtol=1e-15
        )


def test_a_run_shorter_than_the_burn_in_has_no_initial_variance() -> None:
    r_pct = simulate_garch_t(200, *TRUE_PCT, np.random.default_rng(SEED))

    runs = garch_runs(_decimal_frame(r_pct, _split_by_incomplete([80, 119])))

    assert np.isnan(runs[0].sigma2_0)
    assert np.isfinite(runs[1].sigma2_0)


def test_no_forecast_targets_a_burn_in_day() -> None:
    lengths = [150, 80, 120]
    complete = _split_by_incomplete(lengths)
    r_pct = simulate_garch_t(complete.size, *TRUE_PCT, np.random.default_rng(SEED))

    forecasts = forecast_garch_t(
        _fixed_fit(0.08, 0.90), _decimal_frame(r_pct, complete)
    )

    defined = forecasts.notna().to_numpy()
    expected = np.zeros(complete.size, dtype=bool)
    expected[BURN_IN - 1 : 150] = True  # origins whose target index is ≥ B
    expected[232 + BURN_IN - 1 :] = True  # third run starts at position 232
    np.testing.assert_array_equal(defined, expected)


def test_likelihood_days_are_those_after_each_burn_in() -> None:
    lengths = [150, BURN_IN, 80, 200]
    complete = _split_by_incomplete(lengths)
    r_pct = simulate_garch_t(complete.size, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct, complete)

    fit = fit_garch_t(daily, _after_last_day(daily))

    assert fit.n_lik == sum(max(n - BURN_IN, 0) for n in lengths) == 142


def test_runs_no_longer_than_the_burn_in_contribute_nothing() -> None:
    lengths = [150, BURN_IN, 80, 200]
    complete = _split_by_incomplete(lengths)
    r_pct = simulate_garch_t(complete.size, *TRUE_PCT, np.random.default_rng(SEED))
    short = np.zeros(complete.size, dtype=bool)
    short[151 : 151 + BURN_IN + 1 + 80] = True  # the runs of 104 and 80 days
    altered = np.where(short, 3.0 * r_pct[::-1], r_pct)
    daily, altered_daily = (
        _decimal_frame(r_pct, complete),
        _decimal_frame(altered, complete),
    )
    cutoff = _after_last_day(daily)
    theta = (2e-6, 0.08, 0.90, 5.0)

    assert garch_t_loglik(daily, cutoff, *theta) == garch_t_loglik(
        altered_daily, cutoff, *theta
    )
    assert fit_garch_t(daily, cutoff) == fit_garch_t(altered_daily, cutoff)


def test_fit_without_likelihood_days_raises() -> None:
    r_pct = simulate_garch_t(BURN_IN, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct)

    with pytest.raises(ValueError, match="likelihood"):
        fit_garch_t(daily, _after_last_day(daily))


def test_fit_uses_only_returns_before_the_cutoff() -> None:
    r_pct = simulate_garch_t(400, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct)
    cutoff = daily.index[300].date()

    fit = fit_garch_t(daily, cutoff)

    assert fit.n_lik == 300 - BURN_IN
    assert fit == fit_garch_t(daily.iloc[:300], cutoff)


# --- Test 8: QMLE recovery ----------------------------------------------------


def test_qmle_recovers_the_simulated_parameters(qmle: _Qmle) -> None:
    fit = qmle.fit

    assert fit.converged, (fit.status, fit.message)
    assert fit.n_lik == 3_000 - BURN_IN
    # 0.03 and [3.5, 6.5]: spec test 8's bands (arch's SE here: α 0.013, β 0.020).
    assert abs(fit.alpha - TRUE_PCT[1]) < 0.03, fit.alpha
    assert abs(fit.beta - TRUE_PCT[2]) < 0.03, fit.beta
    assert 3.5 <= fit.nu <= 6.5, fit.nu


def test_qmle_objective_at_the_estimate_is_no_worse_than_at_the_start(
    qmle: _Qmle,
) -> None:
    fit = qmle.fit

    at_estimate = garch_t_loglik(
        qmle.daily, qmle.cutoff, fit.omega, fit.alpha, fit.beta, fit.nu
    )
    at_start = garch_t_loglik(qmle.daily, qmle.cutoff, *fit.start)

    assert at_estimate >= at_start
    # rtol 1e-12: fit.loglik is this same evaluation.
    np.testing.assert_allclose(fit.loglik, at_estimate, rtol=1e-12)


def test_forecast_is_one_more_filter_step_at_the_estimate(qmle: _Qmle) -> None:
    fit = qmle.fit
    r = qmle.daily["r"].to_numpy()
    (run,) = garch_runs(qmle.daily)

    path = garch_filter(r, fit.omega, fit.alpha, fit.beta, run.sigma2_0)
    forecasts = forecast_garch_t(fit, qmle.daily).to_numpy()

    next_step = fit.omega + fit.alpha * r**2 + fit.beta * path
    # rtol 1e-15: the forecast is this expression, evaluated the same way.
    np.testing.assert_allclose(
        forecasts[BURN_IN - 1 :], next_step[BURN_IN - 1 :], rtol=1e-15
    )
    assert np.isnan(forecasts[: BURN_IN - 1]).all()


# --- Test 9: scaling ----------------------------------------------------------


def test_filter_is_scale_free() -> None:
    r = simulate_garch_t(500, *TRUE_PCT, np.random.default_rng(SEED)) / PCT

    decimal = garch_filter(r, 5e-6, 0.08, 0.90, 2.5e-4)
    pct = garch_filter(PCT * r, 1e4 * 5e-6, 0.08, 0.90, 1e4 * 2.5e-4)

    # rtol 1e-12: ×100 and ×10⁴ are inexact in binary; the recursion
    # contracts the per-step rounding by β.
    np.testing.assert_allclose(pct, 1e4 * decimal, rtol=1e-12)


def test_fit_outputs_are_in_decimal_units(qmle: _Qmle) -> None:
    fit = qmle.fit
    r = qmle.daily["r"].to_numpy()
    forecasts = forecast_garch_t(fit, qmle.daily).to_numpy()

    # A units error is a factor of 10⁴ (or 10⁸); these factor-of-10 bands
    # around the truth only catch that.
    assert 0.5 < np.nanmean(forecasts) / np.mean(r**2) < 2.0
    assert 0.1 < fit.omega * 1e4 / TRUE_PCT[0] < 10.0, fit.omega
    assert 0.1 < fit.start[0] * 1e4 / TRUE_PCT[0] < 10.0, fit.start


# --- Test 10: boundary --------------------------------------------------------


def test_boundary_flag_is_set_within_1e_minus_6_of_unit_persistence() -> None:
    assert _fixed_fit(0.1, 0.9 - 1e-7).boundary
    assert not _fixed_fit(0.09, 0.90).boundary
    # rtol 1e-15: α + β, one rounding.
    np.testing.assert_allclose(_fixed_fit(0.09, 0.90).persistence, 0.99, rtol=1e-15)


def test_filter_of_an_empty_run_is_empty() -> None:
    assert garch_filter(np.empty(0), 0.05, 0.08, 0.90, 2.5).size == 0


def test_filter_rejects_a_two_dimensional_input() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        garch_filter(np.ones((3, 3)), 0.05, 0.08, 0.90, 2.5)


def test_filter_and_forecast_are_finite_at_unit_persistence() -> None:
    r_pct = simulate_garch_t(2_000, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct)

    path = garch_filter(daily["r"].to_numpy(), 2e-6, 0.1, 0.9, 2.5e-4)
    forecasts = forecast_garch_t(_fixed_fit(0.1, 0.9), daily)

    assert np.isfinite(path).all()
    assert np.isfinite(forecasts.dropna()).all()
    assert forecasts.notna().sum() == 2_000 - BURN_IN + 1


# --- Multi-start (PREREG-003 Amendment A1) -------------------------------------


def _raise(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("arch failed")


@dataclass(frozen=True)
class _NonFiniteResult:
    params: pd.Series


@dataclass(frozen=True)
class _NonFiniteModel:
    def fit(self, **kwargs: Any) -> _NonFiniteResult:
        return _NonFiniteResult(params=pd.Series([np.nan] * 4))


@dataclass
class _RecordingArchModel:
    """Calls the real ``arch_model`` and records the returns it was given."""

    inputs: list[np.ndarray] = field(default_factory=list)

    def __call__(self, y: np.ndarray, **kwargs: Any) -> Any:
        self.inputs.append(np.array(y))
        return arch_model(y, **kwargs)


@dataclass
class _RecordingMinimize:
    """Calls the real ``minimize`` and records each start and its options."""

    starts: list[np.ndarray] = field(default_factory=list)
    options: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, fun: Any, x0: np.ndarray, **kwargs: Any) -> OptimizeResult:
        self.starts.append(np.array(x0))
        self.options.append(kwargs["options"])
        return minimize(fun, x0, **kwargs)


@dataclass
class _ScriptedMinimize:
    """Returns every start unchanged, with a scripted objective and success."""

    objectives: list[float]
    successes: list[bool]
    starts: list[np.ndarray] = field(default_factory=list)

    def __call__(self, fun: Any, x0: np.ndarray, **kwargs: Any) -> OptimizeResult:
        i = len(self.starts)
        self.starts.append(np.array(x0))
        return OptimizeResult(
            x=np.array(x0),
            fun=self.objectives[i],
            success=self.successes[i],
            status=0 if self.successes[i] else 9,
            message="scripted",
            nit=0,
        )


def _no_op_minimize(fun: Any, x0: np.ndarray, **kwargs: Any) -> OptimizeResult:
    """An optimiser that never moves: it returns its start as a success."""
    return OptimizeResult(
        x=np.array(x0), fun=fun(x0), success=True, status=0, message="no-op", nit=0
    )


def _start_pct(fit: GarchTFit) -> np.ndarray:
    return np.array([fit.start[0] * 1e4, *fit.start[1:]])


def test_starts_are_arch_then_the_grid_in_lexicographic_order(
    qmle: _Qmle, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = _RecordingMinimize()
    monkeypatch.setattr(garch_t, "minimize", recorder)

    fit_garch_t(qmle.daily, qmle.cutoff)

    r_pct = PCT * qmle.daily["r"].to_numpy()
    v = np.mean(r_pct[BURN_IN:] ** 2)
    arch_fit = arch_model(
        r_pct[BURN_IN:],
        mean="Zero",
        vol="GARCH",
        p=1,
        q=1,
        dist="StudentsT",
        rescale=False,
    ).fit(disp="off", show_warning=False, backcast=np.mean(r_pct[:BURN_IN] ** 2))
    grid = [(v * (1.0 - p), a, p - a, nu) for a, p, nu in AMENDMENT_GRID]
    assert len(recorder.starts) == 49
    # rtol 1e-12: the same arch call, and the same products, on the same data.
    np.testing.assert_allclose(recorder.starts[0], arch_fit.params, rtol=1e-12)
    np.testing.assert_allclose(np.array(recorder.starts[1:]), grid, rtol=1e-12)
    assert all(o == {"ftol": 1e-10, "maxiter": 1000} for o in recorder.options)


@pytest.mark.parametrize(
    "replacement", [_raise, lambda *a, **k: _NonFiniteModel()], ids=["raises", "nan"]
)
def test_an_unusable_arch_fit_leaves_the_48_grid_starts(
    monkeypatch: pytest.MonkeyPatch, replacement: Any
) -> None:
    r_pct = simulate_garch_t(400, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct)
    monkeypatch.setattr(garch_t, "arch_model", replacement)

    fit = fit_garch_t(daily, _after_last_day(daily))

    assert fit.n_starts == 48
    assert fit.converged and not fit.start_from_arch


@pytest.mark.parametrize(
    ("lengths", "chosen"), [([200, 600], 1), ([300, 300], 0)], ids=["longest", "tie"]
)
def test_arch_start_uses_the_longest_run_and_the_earliest_on_ties(
    monkeypatch: pytest.MonkeyPatch, lengths: list[int], chosen: int
) -> None:
    complete = _split_by_incomplete(lengths)
    r_pct = simulate_garch_t(complete.size, *TRUE_PCT, np.random.default_rng(SEED))
    daily = _decimal_frame(r_pct, complete)
    recorder = _RecordingArchModel()
    monkeypatch.setattr(garch_t, "arch_model", recorder)

    fit_garch_t(daily, _after_last_day(daily))

    first = sum(lengths[:chosen]) + chosen  # one incomplete day between runs
    expected = (PCT * daily["r"].to_numpy())[first + BURN_IN : first + lengths[chosen]]
    (received,) = recorder.inputs
    np.testing.assert_array_equal(received, expected)


def test_equal_objectives_select_the_earliest_start(
    qmle: _Qmle, monkeypatch: pytest.MonkeyPatch
) -> None:
    scripted = _ScriptedMinimize(objectives=[1.0] * 49, successes=[True] * 49)
    monkeypatch.setattr(garch_t, "minimize", scripted)

    fit = fit_garch_t(qmle.daily, qmle.cutoff)

    assert fit.start_from_arch and fit.n_starts_ok == 49
    assert fit.loglik_spread == 0.0
    # rtol 1e-14: ω goes through ÷10⁴ and back.
    np.testing.assert_allclose(_start_pct(fit), scripted.starts[0], rtol=1e-14)


def test_the_best_objective_among_successful_starts_is_selected(
    qmle: _Qmle, monkeypatch: pytest.MonkeyPatch
) -> None:
    objectives = [2.0 + 0.01 * i for i in range(49)]
    objectives[5], objectives[7] = 0.5, 1.0  # start 5 is lower but fails
    successes = [i != 5 for i in range(49)]
    scripted = _ScriptedMinimize(objectives=objectives, successes=successes)
    monkeypatch.setattr(garch_t, "minimize", scripted)

    fit = fit_garch_t(qmle.daily, qmle.cutoff)

    assert fit.converged and fit.n_starts_ok == 48 and not fit.start_from_arch
    # rtol 1e-14: ω goes through ÷10⁴ and back.
    np.testing.assert_allclose(_start_pct(fit), scripted.starts[7], rtol=1e-14)
    # rtol 1e-12: n_lik · (worst − best) over the successful starts.
    np.testing.assert_allclose(fit.loglik_spread, fit.n_lik * (2.48 - 1.0), rtol=1e-12)


def test_no_successful_start_is_not_converged(
    qmle: _Qmle, monkeypatch: pytest.MonkeyPatch
) -> None:
    objectives = [2.0 - 0.01 * i for i in range(49)]
    scripted = _ScriptedMinimize(objectives=objectives, successes=[False] * 49)
    monkeypatch.setattr(garch_t, "minimize", scripted)

    fit = fit_garch_t(qmle.daily, qmle.cutoff)

    assert not fit.converged and fit.n_starts_ok == 0
    assert np.isnan(fit.loglik_spread)
    # The best finite attempt is still reported: the last start here.
    np.testing.assert_allclose(_start_pct(fit), scripted.starts[48], rtol=1e-14)


@dataclass(frozen=True)
class _HardCase:
    daily: pd.DataFrame
    cutoff: date
    returns_pct: np.ndarray
    sigma2_0_pct: float
    reference_nll: float


def _mean_nll_pct(
    theta: tuple[float, ...] | np.ndarray, returns_pct: np.ndarray, sigma2_0_pct: float
) -> float:
    """The mean negative log-likelihood of one run, from public functions only."""
    path = garch_filter(returns_pct, theta[0], theta[1], theta[2], sigma2_0_pct)
    terms = garch_t_loglik_terms(returns_pct[BURN_IN:], path[BURN_IN:], theta[3])
    return -float(np.mean(terms))


def _fit_nll(fit: GarchTFit, case: _HardCase) -> float:
    theta = (fit.omega * 1e4, fit.alpha, fit.beta, fit.nu)
    return _mean_nll_pct(theta, case.returns_pct, case.sigma2_0_pct)


@pytest.fixture(scope="module")
def hard_case() -> _HardCase:
    """The stats review's seed where one start from arch's fit ends at α = 0.

    Its draw: 728 days from ``default_rng([SEED, 6, 637])``, first 637 kept
    (n_lik = 533). The reference maximum is the best of 108 starts, denser than
    the module's 49, each run with SLSQP at ftol 1e-12.
    """
    rng = np.random.default_rng([SEED, 6, 637])
    daily = _decimal_frame(simulate_garch_t(637 + 91, *HARD_PCT, rng)[:637])
    returns_pct = PCT * daily["r"].to_numpy()
    sigma2_0 = float(np.mean(returns_pct[:BURN_IN] ** 2))
    v = float(np.mean(returns_pct[BURN_IN:] ** 2))
    bounds = [(1e-8 * v, 10.0 * v), (0.0, 1.0), (0.0, 1.0), (2.05, 500.0)]
    constraints = [{"type": "ineq", "fun": lambda th: 1.0 - th[1] - th[2]}]
    best = min(
        minimize(
            _mean_nll_pct,
            np.array([v * (1.0 - p), a, p - a, nu]),
            args=(returns_pct, sigma2_0),
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 2000},
        ).fun
        for a in (0.0, 0.01, 0.03, 0.07, 0.13, 0.25)
        for p in (0.5, 0.7, 0.85, 0.93, 0.97, 0.995)
        for nu in (3.0, 5.0, 10.0)
    )
    return _HardCase(
        daily=daily,
        cutoff=_after_last_day(daily),
        returns_pct=returns_pct,
        sigma2_0_pct=sigma2_0,
        reference_nll=float(best),
    )


def test_one_start_from_arch_misses_the_hard_case_maximum(
    hard_case: _HardCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(garch_t, "START_GRID", ())

    single = fit_garch_t(hard_case.daily, hard_case.cutoff)

    # The case is hard: arch's start alone ends more than 0.1 log-lik short.
    assert single.n_starts == 1
    assert (_fit_nll(single, hard_case) - hard_case.reference_nll) * single.n_lik > 0.1


def test_multi_start_reaches_the_best_of_a_denser_reference(
    hard_case: _HardCase,
) -> None:
    fit = fit_garch_t(hard_case.daily, hard_case.cutoff)

    # 1e-6·n_lik in log-likelihood, i.e. 1e-6 on the mean (Amendment A1 test a).
    assert fit.converged and fit.n_starts == 49
    assert _fit_nll(fit, hard_case) <= hard_case.reference_nll + 1e-6
    assert fit.loglik_spread > 0.1  # the starts found more than one optimum


def test_a_no_op_optimiser_fails_the_reference_check(
    hard_case: _HardCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(garch_t, "minimize", _no_op_minimize)

    fit = fit_garch_t(hard_case.daily, hard_case.cutoff)

    # Amendment A1 test b: the best start without optimising is not the maximum.
    assert _fit_nll(fit, hard_case) > hard_case.reference_nll + 1e-6


def test_the_old_fallback_start_alone_reaches_the_optimum(
    qmle: _Qmle, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The code review's ftol case: from (0.05·v, 0.05, 0.90, 8), ftol 1e-6 on
    the mean stopped after 6 iterations at ν̂ ≈ 8.0, against ν̂ ≈ 5.91."""
    monkeypatch.setattr(garch_t, "arch_model", _raise)
    monkeypatch.setattr(garch_t, "START_GRID", ((0.05, 0.95, 8.0),))

    fit = fit_garch_t(qmle.daily, qmle.cutoff)

    assert fit.n_starts == 1 and fit.converged
    assert fit.loglik >= qmle.fit.loglik - 1e-6 * fit.n_lik
    # 0.05 ≈ 0.08 SE of ν̂ (arch's SE 0.61); the ftol 1e-6 stop missed by 2.1.
    assert abs(fit.nu - qmle.fit.nu) < 0.05, fit.nu


# --- Test 2: no look-ahead ----------------------------------------------------


def test_filter_value_at_n_uses_only_returns_before_n() -> None:
    rng = np.random.default_rng(SEED)
    r = simulate_garch_t(300, *TRUE_PCT, rng)
    moved = r.copy()
    moved[151:] += rng.normal(0.0, 1.0, 149)

    base = garch_filter(r, *TRUE_PCT[:3], sigma2_0=2.5)
    after = garch_filter(moved, *TRUE_PCT[:3], sigma2_0=2.5)

    np.testing.assert_array_equal(base[:152], after[:152])
    assert not np.array_equal(base[152:], after[152:])


# origin 50 lies inside the first run's burn-in, where σ²₀ moves with the
# perturbation: it pins that no burn-in value is ever returned (both are NaN).
@pytest.mark.parametrize("origin", [50, BURN_IN, 200])
def test_closes_after_day_t_change_no_forecast_up_to_t(origin: int) -> None:
    rng = np.random.default_rng(SEED)
    closes = hourly_closes(260, rng)
    perturbed = closes.copy()
    after = slice(24 * (origin + 1), None)
    perturbed[after] *= np.exp(rng.normal(0.0, 0.05, perturbed[after].size))
    base = daily_realized(perp_frame(closes))
    moved = daily_realized(perp_frame(perturbed))
    fit = _fixed_fit(0.08, 0.90)

    upto = slice(None, origin + 1)
    pd.testing.assert_series_equal(
        forecast_garch_t(fit, base).iloc[upto],
        forecast_garch_t(fit, moved).iloc[upto],
        check_exact=True,
    )


def test_closes_after_day_t_change_no_fit_with_cutoff_t_plus_1() -> None:
    rng = np.random.default_rng(SEED)
    closes = hourly_closes(260, rng)
    perturbed = closes.copy()
    perturbed[24 * 201 :] *= np.exp(rng.normal(0.0, 0.05, perturbed[24 * 201 :].size))
    base = daily_realized(perp_frame(closes))
    moved = daily_realized(perp_frame(perturbed))
    cutoff = base.index[201].date()

    assert fit_garch_t(base, cutoff) == fit_garch_t(moved, cutoff)


# --- Test 15: importable, documented, deterministic ---------------------------


@pytest.mark.parametrize(
    "name",
    [
        "garch_filter",
        "garch_runs",
        "garch_t_loglik_terms",
        "garch_t_loglik",
        "fit_garch_t",
        "forecast_garch_t",
    ],
)
def test_public_function_cites_its_prereg_section(name: str) -> None:
    function = getattr(garch_t, name)

    assert callable(function)
    assert function.__doc__ is not None and "§3" in function.__doc__


def test_repeated_calls_are_bit_identical(qmle: _Qmle) -> None:
    r = qmle.daily["r"].to_numpy()

    assert fit_garch_t(qmle.daily, qmle.cutoff) == qmle.fit
    assert garch_runs(qmle.daily) == garch_runs(qmle.daily)
    np.testing.assert_array_equal(
        garch_filter(r, 2e-6, 0.08, 0.9, 2.5e-4),
        garch_filter(r, 2e-6, 0.08, 0.9, 2.5e-4),
    )
    pd.testing.assert_series_equal(
        forecast_garch_t(qmle.fit, qmle.daily),
        forecast_garch_t(qmle.fit, qmle.daily),
        check_exact=True,
    )
