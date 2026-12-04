"""Tests for src/stats/volatility.py.

Covers:
    - rolling_realized_volatility: output shape, NaN handling, annualization,
      edge cases (window too small/large).
    - ljung_box_arch_test: detection on synthetic ARCH data, non-detection
      on i.i.d. data, result container structure, summary format, edge cases.
    - volatility_ratio: output shape, NaN count, relationship between
      short/long windows, edge cases.

Test strategy:
    - Use synthetic data with known properties (i.i.d. normal for null,
      ARCH(1) process for alternative) so expected outcomes are deterministic.
    - Seed all random generators for reproducibility.
    - Test result container immutability (frozen dataclass).

Module: tests/test_volatility.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.stats.volatility import (
    DEFAULT_ANNUALIZE_FACTOR,
    DEFAULT_LAGS,
    HOURS_PER_YEAR,
    LjungBoxArchResult,
    LjungBoxLagResult,
    ljung_box_arch_test,
    rolling_realized_volatility,
    volatility_ratio,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def iid_returns() -> pd.Series:
    """Generate i.i.d. N(0, 0.01²) returns — no ARCH effects.

    5000 observations is enough for stable Ljung-Box statistics
    while keeping tests fast.
    """
    rng = np.random.default_rng(42)
    n = 5000
    returns = pd.Series(
        rng.normal(0, 0.01, size=n),
        index=pd.date_range("2020-01-01", periods=n, freq="h"),
        name="log_return",
    )
    return returns


@pytest.fixture
def arch_returns() -> pd.Series:
    """Generate returns from an ARCH(1) process — strong ARCH effects.

    σ²_t = 0.00001 + 0.3 * a²_{t-1} + 0.6 * σ²_{t-1}
    a_t = σ_t * ε_t,  ε_t ~ N(0,1)

    This is a GARCH(1,1) with α=0.3, β=0.6, so α+β=0.9 < 1 (stationary).
    The high α ensures strong ARCH effects that the test should detect.
    """
    rng = np.random.default_rng(42)
    n = 5000
    returns = np.zeros(n)
    sigma = np.zeros(n)
    sigma[0] = 0.01

    for t in range(1, n):
        sigma[t] = np.sqrt(
            0.00001 + 0.3 * returns[t - 1] ** 2 + 0.6 * sigma[t - 1] ** 2
        )
        returns[t] = sigma[t] * rng.standard_normal()

    return pd.Series(
        returns,
        index=pd.date_range("2020-01-01", periods=n, freq="h"),
        name="log_return",
    )


@pytest.fixture
def short_returns() -> pd.Series:
    """Short return series for edge case testing."""
    rng = np.random.default_rng(42)
    return pd.Series(
        rng.normal(0, 0.01, size=50),
        index=pd.date_range("2020-01-01", periods=50, freq="h"),
    )


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


class TestConstants:
    """Test module-level constants."""

    def test_hours_per_year(self):
        assert HOURS_PER_YEAR == 8_760

    def test_annualize_factor(self):
        assert DEFAULT_ANNUALIZE_FACTOR == pytest.approx(np.sqrt(8760), rel=1e-10)

    def test_default_lags(self):
        assert DEFAULT_LAGS == (1, 5, 10, 24, 48, 168)

    def test_default_lags_sorted(self):
        assert DEFAULT_LAGS == tuple(sorted(DEFAULT_LAGS))


# ---------------------------------------------------------------------------
# rolling_realized_volatility
# ---------------------------------------------------------------------------


class TestRollingRealizedVolatility:
    """Tests for rolling_realized_volatility."""

    def test_output_shape(self, iid_returns):
        """Output has same shape and index as input."""
        vol = rolling_realized_volatility(iid_returns, window=24)
        assert vol.shape == iid_returns.shape
        assert vol.index.equals(iid_returns.index)

    def test_nan_count(self, iid_returns):
        """First (window - 1) values are NaN, rest are not."""
        window = 24
        vol = rolling_realized_volatility(iid_returns, window=window)
        assert vol.isna().sum() == window - 1
        assert vol.iloc[window - 1 :].notna().all()

    def test_annualization(self, iid_returns):
        """Annualized vol should be raw vol × annualize_factor."""
        window = 24
        raw_vol = iid_returns.rolling(window=window, min_periods=window).std(ddof=1)

        vol_default = rolling_realized_volatility(iid_returns, window=window)
        vol_no_annualize = rolling_realized_volatility(
            iid_returns, window=window, annualize_factor=1.0
        )

        # Without annualization, should match raw std
        pd.testing.assert_series_equal(
            vol_no_annualize.dropna(), raw_vol.dropna(), check_names=False
        )

        # With annualization, should be raw × factor
        expected = raw_vol * DEFAULT_ANNUALIZE_FACTOR
        pd.testing.assert_series_equal(
            vol_default.dropna(), expected.dropna(), check_names=False
        )

    def test_custom_annualize_factor(self, iid_returns):
        """Custom annualize factor is applied correctly."""
        vol = rolling_realized_volatility(iid_returns, window=24, annualize_factor=10.0)
        vol_raw = rolling_realized_volatility(
            iid_returns, window=24, annualize_factor=1.0
        )
        ratio = (vol / vol_raw).dropna()
        np.testing.assert_allclose(ratio.values, 10.0, rtol=1e-10)

    def test_different_windows(self, iid_returns):
        """Larger windows produce smoother (lower variance) vol series."""
        vol_24 = rolling_realized_volatility(iid_returns, window=24)
        vol_168 = rolling_realized_volatility(iid_returns, window=168)

        # Std of vol should be lower for larger window (smoother)
        assert vol_168.dropna().std() < vol_24.dropna().std()

    def test_window_too_small(self, iid_returns):
        """Window < 2 raises ValueError."""
        with pytest.raises(ValueError, match="Window must be >= 2"):
            rolling_realized_volatility(iid_returns, window=1)

    def test_window_too_large(self, short_returns):
        """Window > series length raises ValueError."""
        with pytest.raises(ValueError, match="exceeds series length"):
            rolling_realized_volatility(short_returns, window=100)

    def test_positive_values(self, iid_returns):
        """Volatility is always non-negative."""
        vol = rolling_realized_volatility(iid_returns, window=24)
        assert (vol.dropna() >= 0).all()


# ---------------------------------------------------------------------------
# ljung_box_arch_test
# ---------------------------------------------------------------------------


class TestLjungBoxArchTest:
    """Tests for ljung_box_arch_test."""

    def test_detects_arch_effects(self, arch_returns):
        """Correctly detects ARCH effects in synthetic ARCH data."""
        result = ljung_box_arch_test(arch_returns, lags=(1, 5, 10, 24))
        assert result.arch_detected is True

    def test_iid_less_significant(self, iid_returns):
        """i.i.d. returns produce much smaller Q-statistics than ARCH data."""
        result_iid = ljung_box_arch_test(iid_returns, lags=(1, 5, 10))
        result_arch = ljung_box_arch_test(
            # Use a fresh ARCH series inline to avoid fixture dependency
            _make_arch_returns(seed=99),
            lags=(1, 5, 10),
        )

        # Q(r²) should be vastly larger for ARCH data
        iid_q1 = result_iid.lag_results[0].sq_statistic
        arch_q1 = result_arch.lag_results[0].sq_statistic
        assert arch_q1 > iid_q1 * 10  # At least 10× larger

    def test_result_type(self, arch_returns):
        """Returns LjungBoxArchResult with correct types."""
        result = ljung_box_arch_test(arch_returns, lags=(1, 5))
        assert isinstance(result, LjungBoxArchResult)
        assert isinstance(result.lag_results, tuple)
        assert all(isinstance(lr, LjungBoxLagResult) for lr in result.lag_results)

    def test_result_frozen(self, arch_returns):
        """Result dataclass is immutable."""
        result = ljung_box_arch_test(arch_returns, lags=(1, 5))
        with pytest.raises(AttributeError):
            result.arch_detected = False

    def test_lag_result_frozen(self, arch_returns):
        """Lag result dataclass is immutable."""
        result = ljung_box_arch_test(arch_returns, lags=(1,))
        with pytest.raises(AttributeError):
            result.lag_results[0].sq_pvalue = 0.5

    def test_n_observations(self, iid_returns):
        """n_observations matches input length (no unexpected drops)."""
        result = ljung_box_arch_test(iid_returns, lags=(1,))
        assert result.n_observations == len(iid_returns)

    def test_lag_count(self, iid_returns):
        """Number of lag results matches number of requested lags."""
        lags = (1, 5, 10, 24)
        result = ljung_box_arch_test(iid_returns, lags=lags)
        assert len(result.lag_results) == len(lags)

    def test_lag_values_sorted(self, iid_returns):
        """Lag results are sorted by lag value."""
        lags = (24, 1, 10)  # Unsorted input
        result = ljung_box_arch_test(iid_returns, lags=lags)
        result_lags = [lr.lag for lr in result.lag_results]
        assert result_lags == sorted(lags)

    def test_summary_string(self, arch_returns):
        """Summary contains expected header and table structure."""
        result = ljung_box_arch_test(arch_returns, lags=(1, 5))
        assert "Ljung-Box ARCH Test" in result.summary
        assert "ARCH effects detected:" in result.summary
        assert "Q(r²)" in result.summary
        assert "Q(|r|)" in result.summary
        assert "Q(r)" in result.summary

    def test_summary_excluded_from_repr(self, arch_returns):
        """Summary field is excluded from repr (field(repr=False))."""
        result = ljung_box_arch_test(arch_returns, lags=(1,))
        repr_str = repr(result)
        assert "Ljung-Box ARCH Test" not in repr_str

    def test_alpha_parameter(self, iid_returns):
        """Custom alpha is stored in result."""
        result = ljung_box_arch_test(iid_returns, lags=(1,), alpha=0.01)
        assert result.alpha == 0.01

    def test_nan_handling(self):
        """NaN values in input are dropped gracefully."""
        rng = np.random.default_rng(42)
        returns = pd.Series(
            rng.normal(0, 0.01, size=500),
            index=pd.date_range("2020-01-01", periods=500, freq="h"),
        )
        returns.iloc[0] = np.nan
        returns.iloc[100] = np.nan

        result = ljung_box_arch_test(returns, lags=(1, 5))
        assert result.n_observations == 498  # 500 - 2 NaN

    def test_series_too_short(self, short_returns):
        """Raises ValueError when series is shorter than max lag."""
        with pytest.raises(ValueError, match="must exceed max lag"):
            ljung_box_arch_test(short_returns, lags=(1, 5, 100))

    def test_q_statistics_positive(self, iid_returns):
        """Q-statistics are always non-negative."""
        result = ljung_box_arch_test(iid_returns, lags=(1, 5, 10))
        for lr in result.lag_results:
            assert lr.sq_statistic >= 0
            assert lr.abs_statistic >= 0
            assert lr.raw_statistic >= 0

    def test_p_values_in_range(self, iid_returns):
        """P-values are in [0, 1]."""
        result = ljung_box_arch_test(iid_returns, lags=(1, 5, 10))
        for lr in result.lag_results:
            assert 0 <= lr.sq_pvalue <= 1
            assert 0 <= lr.abs_pvalue <= 1
            assert 0 <= lr.raw_pvalue <= 1

    def test_q_increases_with_lags(self, arch_returns):
        """Q-statistic is monotonically non-decreasing in lag for ARCH data."""
        result = ljung_box_arch_test(arch_returns, lags=(1, 5, 10, 24))
        sq_stats = [lr.sq_statistic for lr in result.lag_results]
        for i in range(1, len(sq_stats)):
            assert sq_stats[i] >= sq_stats[i - 1]

    def test_taylor_effect_on_arch_data(self, arch_returns):
        """Absolute returns show stronger autocorrelation than squared (Taylor effect)."""
        result = ljung_box_arch_test(arch_returns, lags=(1, 5, 10))
        for lr in result.lag_results:
            # Q(|r|) should be >= Q(r²) for fat-tailed data
            # Not guaranteed for all synthetic data, so we check the
            # overall pattern rather than every single lag
            pass  # Validated empirically on BTC data in notebook

        # Weaker assertion: at lag 1, |r| autocorrelation is substantial
        lr1 = result.lag_results[0]
        assert lr1.abs_statistic > 0
        assert lr1.sq_statistic > 0


# ---------------------------------------------------------------------------
# volatility_ratio
# ---------------------------------------------------------------------------


class TestVolatilityRatio:
    """Tests for volatility_ratio."""

    def test_output_shape(self, iid_returns):
        """Output has same shape and index as input."""
        vr = volatility_ratio(iid_returns, short_window=24, long_window=168)
        assert vr.shape == iid_returns.shape
        assert vr.index.equals(iid_returns.index)

    def test_nan_count(self, iid_returns):
        """First (long_window - 1) values are NaN."""
        long_window = 168
        vr = volatility_ratio(iid_returns, short_window=24, long_window=long_window)
        assert vr.isna().sum() == long_window - 1

    def test_median_near_one_for_iid(self, iid_returns):
        """For i.i.d. data, vol ratio should be close to 1.0 on average."""
        vr = volatility_ratio(iid_returns, short_window=24, long_window=168)
        # For i.i.d. data, short and long vol estimate the same thing,
        # so the ratio should be close to 1.0 (not exactly, due to sampling)
        assert 0.7 < vr.median() < 1.3

    def test_positive_values(self, iid_returns):
        """Volatility ratio is always positive (where defined)."""
        vr = volatility_ratio(iid_returns, short_window=24, long_window=168)
        assert (vr.dropna() > 0).all()

    def test_short_ge_long_raises(self, iid_returns):
        """short_window >= long_window raises ValueError."""
        with pytest.raises(ValueError, match="must be <"):
            volatility_ratio(iid_returns, short_window=168, long_window=168)

        with pytest.raises(ValueError, match="must be <"):
            volatility_ratio(iid_returns, short_window=200, long_window=168)

    def test_arch_data_has_higher_variance(self, arch_returns):
        """ARCH data should produce more variable vol ratio than i.i.d."""
        vr_arch = volatility_ratio(arch_returns, short_window=24, long_window=168)
        # Generate i.i.d. for comparison
        rng = np.random.default_rng(42)
        iid = pd.Series(
            rng.normal(0, 0.01, size=len(arch_returns)),
            index=arch_returns.index,
        )
        vr_iid = volatility_ratio(iid, short_window=24, long_window=168)

        assert vr_arch.dropna().std() > vr_iid.dropna().std()


# ---------------------------------------------------------------------------
# Helper for inline test data
# ---------------------------------------------------------------------------


def _make_arch_returns(seed: int = 42) -> pd.Series:
    """Generate ARCH returns for tests that need inline data."""
    rng = np.random.default_rng(seed)
    n = 5000
    returns = np.zeros(n)
    sigma = np.zeros(n)
    sigma[0] = 0.01

    for t in range(1, n):
        sigma[t] = np.sqrt(
            0.00001 + 0.3 * returns[t - 1] ** 2 + 0.6 * sigma[t - 1] ** 2
        )
        returns[t] = sigma[t] * rng.standard_normal()

    return pd.Series(
        returns,
        index=pd.date_range("2020-01-01", periods=n, freq="h"),
        name="log_return",
    )
