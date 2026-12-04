"""Volatility analysis and ARCH effect testing for financial time series.

This module provides tools for measuring and testing volatility properties
in financial return series. The central insight motivating these functions:
returns may be unpredictable (mean indistinguishable from zero),
but the *magnitude* of returns — volatility — exhibits strong serial
dependence (volatility Cramér's V = 0.193, 2.6× directional).

That serial dependence is what makes volatility forecastable, which is
the foundation for GARCH modeling and volatility forecasting.

Key design decisions:
    - Frozen dataclasses for all results: immutable, type-safe, IDE-friendly.
    - Two ARCH test variants (squared + absolute returns) because BTC's
      extreme kurtosis (excess kurtosis ≈ 30) makes squared
      returns sensitive to outliers. If both show ARCH effects, the
      finding is robust.
    - Raw returns tested as control: if raw returns show no autocorrelation
      but squared/absolute do, the signal is purely in the volatility
      process — the defining ARCH pattern.

References:
    Tsay, R. (2010). Analysis of Financial Time Series, Ch 3 §3.1–3.2.
    Engle, R. (1982). Autoregressive Conditional Heteroscedasticity.

Module: src/stats/volatility.py
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Crypto trades 24/7/365 → 8760 hours per year.
# For volatility: annualize_factor = sqrt(8760) ≈ 93.6.
# This differs from equity (sqrt(252 * 6.5) for hourly, sqrt(252) for daily)
# because crypto has no market close.
HOURS_PER_YEAR: int = 8_760
DEFAULT_ANNUALIZE_FACTOR: float = np.sqrt(HOURS_PER_YEAR)

# Hourly-oriented lags: 1h, 5h, 10h, 1 day, 2 days, 1 week.
# Chosen to map to interpretable time horizons for hourly crypto data.
# Lag 24 captures the daily cycle; lag 168 tests whether volatility
# memory persists for a full week (implications for GARCH β persistence).
DEFAULT_LAGS: tuple[int, ...] = (1, 5, 10, 24, 48, 168)

# Significance level for ARCH detection.
DEFAULT_ALPHA: float = 0.05


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LjungBoxLagResult:
    """Ljung-Box test result for a single lag value.

    Attributes:
        lag: Number of lags tested.
        sq_statistic: Q-statistic for squared returns.
        sq_pvalue: P-value for squared returns.
        abs_statistic: Q-statistic for absolute returns.
        abs_pvalue: P-value for absolute returns.
        raw_statistic: Q-statistic for raw returns (control).
        raw_pvalue: P-value for raw returns (control).
    """

    lag: int
    sq_statistic: float
    sq_pvalue: float
    abs_statistic: float
    abs_pvalue: float
    raw_statistic: float
    raw_pvalue: float


@dataclass(frozen=True)
class LjungBoxArchResult:
    """Complete Ljung-Box ARCH test result across multiple lags.

    The test runs on three transformations of the return series:
    - Squared returns (r²): Standard ARCH test. Sensitive to extreme
      outliers because squaring amplifies fat tails.
    - Absolute returns (|r|): Robust ARCH test. More resistant to the
      extreme kurtosis (kurtosis ≈ 30, df ≈ 1.94).
    - Raw returns (r): Control. If raw returns show no autocorrelation
      but squared/absolute returns do, the signal is purely in the
      volatility process — exactly the ARCH pattern.

    Attributes:
        lag_results: Per-lag test results.
        n_observations: Number of observations in the return series.
        arch_detected: True if squared returns show significant
            autocorrelation at ANY tested lag (conservative: if even
            one lag is significant, ARCH effects are present).
        alpha: Significance level used for detection.
        summary: Human-readable summary string.
    """

    lag_results: tuple[LjungBoxLagResult, ...]
    n_observations: int
    arch_detected: bool
    alpha: float
    summary: str = field(repr=False)


# ---------------------------------------------------------------------------
# Core functions
# ---------------------------------------------------------------------------


def rolling_realized_volatility(
    returns: pd.Series,
    window: int = 24,
    annualize_factor: float = DEFAULT_ANNUALIZE_FACTOR,
) -> pd.Series:
    """Compute rolling realized volatility (annualized).

    Realized volatility is the standard deviation of returns over a
    rolling window, scaled by an annualization factor. For hourly crypto
    data, the default factor is sqrt(8760) since markets trade 24/7/365.

    The first (window - 1) values will be NaN. The time index is
    preserved so the result aligns with the input series.

    Args:
        returns: Return series (callers pass SIMPLE
            pct_change returns; the math here
            is agnostic, but the docstring previously claimed log returns) with a DatetimeIndex.
        window: Rolling window size in observations. Default 24
            (one day of hourly data).
        annualize_factor: Multiply raw std by this to annualize.
            Default sqrt(8760) for hourly crypto data.
            Use sqrt(8760) for hourly, sqrt(365) for daily crypto,
            sqrt(252) for daily equity.

    Returns:
        Annualized rolling volatility series with same index as input.

    Raises:
        ValueError: If window < 2 or window > len(returns).

    Example:
        >>> vol_24h = rolling_realized_volatility(btc_returns, window=24)
        >>> vol_7d = rolling_realized_volatility(btc_returns, window=168)
    """
    if window < 2:
        raise ValueError(f"Window must be >= 2, got {window}")
    if window > len(returns):
        raise ValueError(f"Window ({window}) exceeds series length ({len(returns)})")

    raw_vol = returns.rolling(window=window, min_periods=window).std(ddof=1)
    annualized_vol = raw_vol * annualize_factor

    logger.debug(
        "Rolling vol (window=%d): median=%.4f, mean=%.4f, max=%.4f (annualized)",
        window,
        annualized_vol.median(),
        annualized_vol.mean(),
        annualized_vol.max(),
    )

    return annualized_vol


def ljung_box_arch_test(
    returns: pd.Series,
    lags: Sequence[int] = DEFAULT_LAGS,
    alpha: float = DEFAULT_ALPHA,
) -> LjungBoxArchResult:
    """Test for ARCH effects using Ljung-Box on squared and absolute returns.

    The ARCH test checks whether the volatility process has memory.
    If squared returns r² are autocorrelated, past shocks predict
    future variance — the defining property of ARCH/GARCH processes.

    Formally, under H₀ (no ARCH effects):
        Corr(r²_t, r²_{t-k}) = 0  for all k > 0

    The Ljung-Box Q-statistic tests whether the first k autocorrelations
    are jointly zero: Q = n(n+2) Σ_{j=1}^{k} ρ²_j / (n-j) ~ χ²(k).

    This function runs the test on three series:
    - r² (squared returns): Standard ARCH test.
    - |r| (absolute returns): Robust alternative — less sensitive to
      the extreme kurtosis of BTC returns (excess kurtosis ≈ 30).
    - r (raw returns): Control to confirm that the autocorrelation is
      in volatility, not in the level of returns.

    Args:
        returns: Return series (callers pass SIMPLE
            pct_change returns; the math here
            is agnostic, but the docstring previously claimed log returns). NaN values are dropped with a warning.
        lags: Lag values to test. Default (1, 5, 10, 24, 48, 168) maps
            to 1h, 5h, 10h, 1 day, 2 days, 1 week for hourly data.
        alpha: Significance level for ARCH detection. Default 0.05.

    Returns:
        LjungBoxArchResult with per-lag statistics and overall detection.

    Raises:
        ValueError: If returns has fewer observations than the max lag.

    Example:
        >>> result = ljung_box_arch_test(btc_returns)
        >>> print(result.arch_detected)
        True
        >>> for lr in result.lag_results:
        ...     print(f"Lag {lr.lag:3d}: sq p={lr.sq_pvalue:.2e}, "
        ...           f"abs p={lr.abs_pvalue:.2e}, raw p={lr.raw_pvalue:.2e}")
    """
    # Clean NaNs
    clean = returns.dropna()
    n_dropped = len(returns) - len(clean)
    if n_dropped > 0:
        logger.debug(
            "Dropped %d NaN values from return series (%d → %d)",
            n_dropped,
            len(returns),
            len(clean),
        )

    max_lag = max(lags)
    if len(clean) <= max_lag:
        raise ValueError(
            f"Series length ({len(clean)}) must exceed max lag ({max_lag})"
        )

    # Compute transformations.
    # Demean before squaring: Tsay Ch 3 defines the ARCH test on the
    # residuals a_t = r_t - μ. Since our mean ≈ 0 (p = 0.20),
    # this has minimal impact, but it's the correct procedure.
    demeaned = clean - clean.mean()
    sq_returns = demeaned**2
    abs_returns = demeaned.abs()

    # Run Ljung-Box for each transformation at all specified lags.
    # statsmodels acorr_ljungbox returns a DataFrame with columns
    # ['lb_stat', 'lb_pvalue'] indexed by lag number.
    sorted_lags = sorted(lags)
    sq_lb = acorr_ljungbox(sq_returns, lags=sorted_lags, return_df=True)
    abs_lb = acorr_ljungbox(abs_returns, lags=sorted_lags, return_df=True)
    raw_lb = acorr_ljungbox(clean, lags=sorted_lags, return_df=True)

    # Build per-lag results
    lag_results = []
    for lag in sorted_lags:
        lag_results.append(
            LjungBoxLagResult(
                lag=lag,
                sq_statistic=float(sq_lb.loc[lag, "lb_stat"]),
                sq_pvalue=float(sq_lb.loc[lag, "lb_pvalue"]),
                abs_statistic=float(abs_lb.loc[lag, "lb_stat"]),
                abs_pvalue=float(abs_lb.loc[lag, "lb_pvalue"]),
                raw_statistic=float(raw_lb.loc[lag, "lb_stat"]),
                raw_pvalue=float(raw_lb.loc[lag, "lb_pvalue"]),
            )
        )

    # ARCH detected if ANY lag shows significant autocorrelation
    # in squared returns. This is conservative — even one significant
    # lag means the variance process has memory.
    arch_detected = any(lr.sq_pvalue < alpha for lr in lag_results)

    # Build summary
    summary_lines = [
        f"Ljung-Box ARCH Test (n={len(clean):,}, α={alpha})",
        f"{'Lag':>5} | {'Q(r²)':>12} {'p(r²)':>12} | "
        f"{'Q(|r|)':>12} {'p(|r|)':>12} | "
        f"{'Q(r)':>12} {'p(r)':>12}",
        "-" * 88,
    ]
    for lr in lag_results:
        sq_flag = " ***" if lr.sq_pvalue < alpha else ""
        summary_lines.append(
            f"{lr.lag:>5} | {lr.sq_statistic:>12.1f} {lr.sq_pvalue:>12.2e} | "
            f"{lr.abs_statistic:>12.1f} {lr.abs_pvalue:>12.2e} | "
            f"{lr.raw_statistic:>12.1f} {lr.raw_pvalue:>12.2e}{sq_flag}"
        )
    summary_lines.append("-" * 88)
    summary_lines.append(
        f"ARCH effects detected: {arch_detected} "
        f"(significant autocorrelation in r² at α={alpha})"
    )
    summary = "\n".join(summary_lines)

    logger.debug("ARCH test complete: arch_detected=%s", arch_detected)

    return LjungBoxArchResult(
        lag_results=tuple(lag_results),
        n_observations=len(clean),
        arch_detected=arch_detected,
        alpha=alpha,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def volatility_ratio(
    returns: pd.Series,
    short_window: int = 24,
    long_window: int = 168,
    annualize_factor: float = DEFAULT_ANNUALIZE_FACTOR,
) -> pd.Series:
    """Compute the ratio of short-term to long-term realized volatility.

    When this ratio spikes above 1, short-term volatility exceeds the
    longer-term baseline — a signature of regime transition. When it
    falls below 1, the market is calmer than its recent average.

    This is a simple but effective regime indicator. It captures the intuition
    that sudden volatility expansions signal a state change in the
    market's dynamics.

    Args:
        returns: Return series (callers pass SIMPLE
            pct_change returns; the math here
            is agnostic, but the docstring previously claimed log returns) with a DatetimeIndex.
        short_window: Short-term rolling window. Default 24 (1 day).
        long_window: Long-term rolling window. Default 168 (1 week).
        annualize_factor: Annualization factor. Cancels in the ratio,
            but used internally for consistency with
            rolling_realized_volatility.

    Returns:
        Series of vol_short / vol_long with same index as input.
        First (long_window - 1) values will be NaN.

    Raises:
        ValueError: If short_window >= long_window.

    Example:
        >>> vr = volatility_ratio(btc_returns, short_window=24, long_window=168)
        >>> vr[vr > 2.0]  # Periods where short vol is 2× long vol
    """
    if short_window >= long_window:
        raise ValueError(
            f"short_window ({short_window}) must be < long_window ({long_window})"
        )

    vol_short = rolling_realized_volatility(
        returns, window=short_window, annualize_factor=annualize_factor
    )
    vol_long = rolling_realized_volatility(
        returns, window=long_window, annualize_factor=annualize_factor
    )

    # Avoid division by zero — if long vol is zero, the ratio is undefined.
    # In practice this shouldn't happen with real data, but guard anyway.
    ratio = vol_short / vol_long.replace(0.0, np.nan)

    logger.debug(
        "Volatility ratio (%d/%d): median=%.3f, mean=%.3f, "
        "pct_above_1.5=%.1f%%, pct_above_2.0=%.1f%%",
        short_window,
        long_window,
        ratio.median(),
        ratio.mean(),
        (ratio > 1.5).mean() * 100,
        (ratio > 2.0).mean() * 100,
    )

    return ratio
