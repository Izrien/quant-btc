"""QLIKE, Diebold–Mariano with Newey–West, block bootstrap (PREREG-003 §5)."""

from __future__ import annotations

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from statsmodels.stats.sandwich_covariance import cov_hac

from src.stats import forecast_eval
from src.stats.forecast_eval import block_bootstrap_mean, dm_test, qlike
from tests.vol1_synthetic import SEED

SIZE_REPS = 4_000
SIZE_T = 731
SIZE_LAG = 30


def _ar1(n: int, phi: float, rng: np.random.Generator, reps: int = 1) -> np.ndarray:
    """``reps`` stationary Gaussian AR(1) paths of length ``n``, mean 0, rows."""
    shocks = rng.normal(0.0, 1.0, (reps, n))
    paths = np.empty((reps, n))
    paths[:, 0] = shocks[:, 0] / np.sqrt(1.0 - phi**2)
    for t in range(1, n):
        paths[:, t] = phi * paths[:, t - 1] + shocks[:, t]
    return paths


def dm_rejection_rate(phi: float) -> float:
    """Share of 5 % rejections by ``dm_test`` on equal-accuracy AR(1) differentials.

    Size study: 4,000 replications, T = 731, L = 30, seed 20261021. The
    PR reports the rates this returns.
    """
    paths = _ar1(SIZE_T, phi, np.random.default_rng(SEED), reps=SIZE_REPS)
    rejections = sum(dm_test(path, lag=SIZE_LAG).pvalue < 0.05 for path in paths)
    return rejections / SIZE_REPS


# --- Test 11: QLIKE -----------------------------------------------------------


@pytest.mark.parametrize("value", [1e-8, 3.7e-4, 1.0, 250.0])
def test_qlike_is_zero_when_the_forecast_equals_rv(value: float) -> None:
    assert qlike(np.array([value]), np.array([value]))[0] == 0.0


@pytest.mark.parametrize("ratio", [0.2, 0.9, 0.999, 1.001, 1.1, 5.0])
def test_qlike_is_positive_when_the_forecast_differs(ratio: float) -> None:
    rv = np.array([3.7e-4])

    assert qlike(rv, rv * ratio)[0] > 0.0


def test_qlike_equals_its_definition() -> None:
    rng = np.random.default_rng(SEED)
    rv = rng.gamma(2.0, 2e-4, 500)
    h = rng.gamma(2.0, 2e-4, 500)

    expected = rv / h - np.log(rv / h) - 1.0

    # rtol 1e-12: the module evaluates u − log1p(u), u = (RV − h)/h, which is
    # the same function rounded differently. atol 1e-15: near RV = h the
    # direct formula itself loses ~1e-16 to cancellation.
    np.testing.assert_allclose(qlike(rv, h), expected, rtol=1e-12, atol=1e-15)


def test_mean_qlike_is_minimised_at_the_sample_mean() -> None:
    rv = np.random.default_rng(SEED).gamma(2.0, 2e-4, 5_000)
    mean = float(np.mean(rv))

    result = minimize_scalar(
        lambda h: float(np.mean(qlike(rv, np.full(rv.size, h)))),
        bounds=(0.1 * mean, 10.0 * mean),
        method="bounded",
        options={"xatol": 1e-9 * mean},
    )

    # First-order condition −mean(RV)/h² + 1/h = 0 gives h = mean(RV).
    np.testing.assert_allclose(result.x, mean, rtol=1e-6)


@pytest.mark.parametrize("bad", [0.0, -1e-4, np.nan, np.inf])
@pytest.mark.parametrize("position", ["rv", "h"])
def test_qlike_rejects_non_positive_or_non_finite_inputs(
    bad: float, position: str
) -> None:
    good = np.array([1e-4, 2e-4])
    broken = np.array([1e-4, bad])
    rv, h = (broken, good) if position == "rv" else (good, broken)

    with pytest.raises(ValueError, match="positive and finite"):
        qlike(rv, h)


@pytest.mark.parametrize("ratio", [1e-17, 1e-10, 1e10, 1e17])
def test_qlike_is_finite_and_exact_at_extreme_ratios(ratio: float) -> None:
    rv = np.array([3.7e-4])

    loss = qlike(rv * ratio, rv)

    # rtol 1e-12: far from RV = h the direct formula has no cancellation.
    np.testing.assert_allclose(loss, ratio - np.log(ratio) - 1.0, rtol=1e-12)


def test_qlike_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError, match="shape"):
        qlike(np.ones(3), np.ones(4))


# --- Test 12: DM formula ------------------------------------------------------


def test_dm_long_run_variance_matches_statsmodels_cov_hac() -> None:
    d = _ar1(SIZE_T, 0.5, np.random.default_rng(SEED))[0] + 0.05

    result = dm_test(d, lag=30)

    ols = sm.OLS(d, np.ones(d.size)).fit()
    reference = cov_hac(ols, nlags=30, use_correction=False)[0, 0]
    # rtol 1e-12: the same Bartlett sum, accumulated in a different order.
    np.testing.assert_allclose(result.omega / result.T, reference, rtol=1e-12)


def test_dm_statistic_pvalue_and_detection_limit_follow_section_5() -> None:
    d = _ar1(SIZE_T, 0.5, np.random.default_rng(SEED))[0] + 0.05

    result = dm_test(d)

    se = np.sqrt(result.omega / result.T)
    assert result.T == SIZE_T
    # rtol 1e-15: each is one more operation on the same floats.
    np.testing.assert_allclose(result.dbar, np.mean(d), rtol=1e-15)
    np.testing.assert_allclose(result.stat, result.dbar / se, rtol=1e-15)
    np.testing.assert_allclose(result.delta_min, 2.8 * se, rtol=1e-15)
    # rtol 1e-12: sf(x) versus 1 − cdf(x) for a moderate x.
    np.testing.assert_allclose(
        result.pvalue, 2.0 * (1.0 - norm.cdf(abs(result.stat))), rtol=1e-12
    )


def test_dm_default_lag_is_30() -> None:
    d = _ar1(SIZE_T, 0.5, np.random.default_rng(SEED))[0]

    assert dm_test(d) == dm_test(d, lag=30)


@pytest.mark.parametrize(
    ("d", "message"),
    [
        (np.ones(30), "longer than the lag"),
        (np.full(100, 0.25), "constant"),
        (np.full(100, 0.1), "constant"),  # its mean is inexact, Ω̂ ≈ 1e-32
        (np.r_[np.ones(99), np.nan], "finite"),
        (np.ones((10, 10)), "one-dimensional"),
    ],
)
def test_dm_rejects_degenerate_input(d: np.ndarray, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        dm_test(d, lag=30)


# --- Test 13: DM size ---------------------------------------------------------


@pytest.mark.parametrize("phi", [0.0, 0.5])
def test_dm_size_on_equal_accuracy_ar1_differentials(phi: float) -> None:
    rate = dm_rejection_rate(phi)

    # [0.03, 0.09]: spec test 13's band; the MC s.e. at 4,000 reps is ≈ 0.004.
    assert 0.03 <= rate <= 0.09, rate


# --- Test 14: bootstrap -------------------------------------------------------


def test_bootstrap_is_reproducible_from_its_seed() -> None:
    d = _ar1(SIZE_T, 0.5, np.random.default_rng(SEED))[0]

    assert block_bootstrap_mean(d) == block_bootstrap_mean(d)
    assert block_bootstrap_mean(d, seed=1) != block_bootstrap_mean(d)


def test_bootstrap_means_centre_on_the_sample_mean() -> None:
    d = _ar1(SIZE_T, 0.5, np.random.default_rng(SEED))[0] + 0.05

    result = block_bootstrap_mean(d)

    means = np.asarray(result.means)
    mc_se = np.std(means, ddof=1) / np.sqrt(means.size)
    assert means.size == 10_000
    # 3 Monte Carlo SE: spec test 14; circular resampling makes E*[d̄*] = d̄.
    assert abs(np.mean(means) - np.mean(d)) < 3.0 * mc_se
    assert 0.0 < result.pvalue <= 1.0
    # rtol 1e-15: the same np.percentile call on the same values.
    np.testing.assert_allclose(
        (result.lower, result.upper), np.percentile(means, [2.5, 97.5]), rtol=1e-15
    )


def test_bootstrap_pvalue_counts_centred_exceedances() -> None:
    d = _ar1(SIZE_T, 0.5, np.random.default_rng(SEED))[0] + 0.05

    result = block_bootstrap_mean(d, reps=999)

    means = np.asarray(result.means)
    exceed = np.sum(np.abs(means - np.mean(d)) >= abs(np.mean(d)))
    assert result.pvalue == (1 + exceed) / (1 + 999)


@pytest.mark.parametrize(("size", "block"), [(731, 30), (100, 7), (20, 30)])
def test_bootstrap_means_equal_a_literal_circular_block_resample(
    size: int, block: int
) -> None:
    d = np.random.default_rng(SEED).normal(0.0, 1.0, size)
    reps = 50

    result = block_bootstrap_mean(d, block=block, reps=reps, seed=7)

    n_blocks = -(-size // block)
    starts = np.random.default_rng(7).integers(0, size, (reps, n_blocks))
    offsets = np.arange(n_blocks * block)
    index = (np.repeat(starts, block, axis=1) + offsets % block) % size
    literal = d[index[:, :size]].mean(axis=1)
    # rtol 1e-12, atol 1e-15: prefix-sum differences versus a direct mean.
    np.testing.assert_allclose(result.means, literal, rtol=1e-12, atol=1e-15)


def test_dm_rejects_a_negative_lag() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        dm_test(np.arange(50.0), lag=-1)


@pytest.mark.parametrize(
    ("d", "kwargs", "message"),
    [
        (np.ones(50), {"block": 0}, "block"),
        (np.ones(50), {"reps": 0}, "reps"),
        (np.empty(0), {}, "empty"),
    ],
)
def test_bootstrap_rejects_invalid_input(
    d: np.ndarray, kwargs: dict[str, int], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        block_bootstrap_mean(d, **kwargs)


def test_bootstrap_repr_leaves_out_the_replicated_means() -> None:
    result = block_bootstrap_mean(np.arange(40.0), block=5, reps=200)

    assert "means" not in repr(result)


# --- Test 15: importable, documented, deterministic ---------------------------


@pytest.mark.parametrize("name", ["qlike", "dm_test", "block_bootstrap_mean"])
def test_public_function_cites_its_prereg_section(name: str) -> None:
    function = getattr(forecast_eval, name)

    assert callable(function)
    assert function.__doc__ is not None and "§5" in function.__doc__


def test_repeated_calls_are_bit_identical() -> None:
    rng = np.random.default_rng(SEED)
    rv, h = rng.gamma(2.0, 2e-4, 100), rng.gamma(2.0, 2e-4, 100)
    d = _ar1(SIZE_T, 0.5, rng)[0]

    np.testing.assert_array_equal(qlike(rv, h), qlike(rv, h))
    assert dm_test(d) == dm_test(d)
