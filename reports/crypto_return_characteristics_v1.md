# Statistical Characterization of Crypto Returns

**Phase:** 1A — Probability Rebuilt for Finance  
**Author:** Izrien  
**Date:** 2026-03-04  
**Assets:** BTC/USDT, ETH/USDT (hourly)  
**Period:** 2017-08-17 to 2026-03-04 (~74,800 observations per asset)

---

## Summary

Five weeks of statistical analysis reveal a consistent picture: crypto returns are far from normal, directionally unpredictable at the hourly level, but exhibit strong and persistent volatility clustering. Cross-asset dependence is high but regime-dependent, with correlation intensifying during extreme market conditions. These properties constrain the strategy space — directional forecasting is economically infeasible at hourly frequency, but volatility dynamics and cross-asset spread behavior offer exploitable structure.

---

## 1. Distribution Properties

BTC hourly log returns are severely non-normal. A Student's t distribution with approximately 1.94 degrees of freedom fits the empirical tails far better than a Gaussian, as confirmed by Q-Q plots and Jarque-Bera rejection (p ≈ 0). The excess kurtosis is approximately 30, meaning the tails are extraordinarily heavy: 6-sigma events occur roughly 1.4 million times more frequently than a normal distribution would predict.

The practical consequence is direct. Any model, risk metric, or threshold that assumes normality — including naive Value-at-Risk, standard Sharpe ratio confidence intervals, and most textbook position-sizing formulas — will dramatically underestimate tail risk. The t-distribution fit with df ≈ 2 implies the theoretical variance is barely finite; higher moments do not exist. This is not a minor statistical nuance. It is a structural property that invalidates an entire class of models.

---

## 2. Serial Dependence: Direction vs. Magnitude

The conditional probability analysis and chi-square independence tests reveal a sharp asymmetry. Directional dependence is negligible: P(down | previous down) differs from P(down) by a statistically detectable but economically trivial amount (Cramér's V ≈ 0.007 for direction, compared to V ≈ 0.193 for volatility regime transitions — a 28× difference in effect size). Hourly returns are, for practical purposes, directionally unpredictable.

Volatility dependence dominates. The Ljung-Box test on squared returns produces Q-statistics exceeding 2,400 at 168 lags (p ≈ 0), while raw returns show no comparable autocorrelation. The probability of a large move following a large move is nearly 3× the baseline rate. Absolute returns show even stronger autocorrelation than squared returns — the Taylor effect — because squaring amplifies the influence of extreme outliers in a distribution with kurtosis ≈ 30.

This is the defining ARCH pattern: the level of returns is noise, but the variance of returns has memory. Volatility clustering is not a subtle statistical artifact; it is the dominant predictable feature in the data.

---

## 3. The Multiple Comparisons Barrier

BTC's hourly mean return is statistically indistinguishable from zero (t-test p ≈ 0.20) and 109 times smaller in magnitude than typical exchange trading fees (0.1% taker fee). This means that any directional signal must overcome a cost barrier that dwarfs the unconditional drift.

More critically, the multiple comparisons problem produces false discoveries at exactly the expected rate. Testing 20 non-overlapping windows for a significant mean return yields approximately 1 rejection at α = 0.05 — exactly what chance predicts. Bonferroni correction eliminates all such rejections. This directly previews the backtesting challenge: without correction, testing many strategy variants on the same data will produce apparently significant results that are pure noise.

Power analysis quantifies the data requirements: confirming even a modest annualized Sharpe ratio of 0.5 at 80% power requires approximately 217,000 hourly observations — roughly 25 years of continuous data. This means that with realistic track records of 1–3 years, distinguishing a genuine Sharpe of 0.5 from zero is statistically impossible at hourly frequency.

---

## 4. Cross-Asset Dependence

BTC-ETH correlation is strong (Pearson 0.80, Spearman 0.79) and exhibits minimal full-sample Pearson-Spearman divergence (+0.011), meaning fat tails do not substantially distort the aggregate linear estimate. However, the correlation is not constant. Rolling 168-hour Pearson correlation ranges from −0.31 to 0.98 with a standard deviation of 0.13.

The core finding is regime-dependent. Splitting by BTC volatility quintiles, Pearson correlation increases monotonically from 0.76 (lowest volatility quintile) to 0.82 (highest), a difference of +0.064 confirmed by the Fisher z-test (Z = −14.85, p = 7.3 × 10⁻⁵⁰). Average-volatility quintiles confirm the pattern as a robustness check (Z = −11.87, p = 1.7 × 10⁻³²).

The mechanism is tail dependence, not a broad correlation shift. Within quintiles, Pearson shows a monotonic +0.064 increase while Spearman shows only +0.019 (non-monotonic). The divergence between these two measures within high-volatility regimes indicates that the correlation increase is driven by extreme co-movements — joint tail events — rather than a uniform tightening of the rank-order relationship.

---

## 5. Implications for Trading Strategy Design

These five properties jointly constrain the viable strategy space:

**Directional trading at hourly frequency is not viable.** The mean return is too small relative to transaction costs, directional autocorrelation is negligible, and confirming edge requires unrealistic data histories. Any strategy that relies on predicting the sign of the next return at hourly resolution faces an unfavorable cost-to-signal ratio.

**Volatility is the exploitable feature.** GARCH-family models (Week 10) and HMM regime detection (Week 27) have a strong empirical foundation: volatility clustering is persistent, statistically overwhelming, and robust to different test specifications. Strategies that trade the volatility process — position sizing by regime, volatility timing, or selling volatility during calm periods — operate in the domain where the data shows genuine predictability.

**Cross-asset strategies require dynamic adjustment.** A static BTC-ETH hedge ratio will underperform because correlation is regime-dependent. The +0.064 Pearson shift across volatility quintiles means that hedging ratios calibrated in low-volatility environments will be wrong during the high-volatility periods where hedging matters most. The Kalman filter (Week 13) and OU process (Week 12) address this directly.

**Fat tails demand robust methods throughout.** The df ≈ 2 Student's t fit means that any procedure sensitive to outliers — including Pearson correlation, OLS regression, and variance-based risk metrics — must be used with awareness of its fragility. Rank-based alternatives (Spearman) and robust estimators should accompany every parametric result as diagnostic checks.

---

## Module Architecture

All reusable functions are in `src/stats/`:

| Module | Purpose | Key Functions |
|--------|---------|---------------|
| `conditional.py` | Conditional probability, chi-square independence, transition matrices | `compute_conditional_probability`, `chi_square_independence_test`, `compute_transition_matrix` |
| `hypothesis.py` | t-tests, multiple comparison corrections, power analysis | `ttest_zero_mean`, `multiple_test_correction`, `compute_statistical_power`, `sharpe_ratio_required_n` |
| `volatility.py` | Rolling volatility, ARCH testing, volatility ratio | `rolling_realized_volatility`, `ljung_box_arch_test`, `volatility_ratio` |
| `correlation.py` | Pearson/Spearman, rolling correlation, Fisher z-test, regime analysis | `compute_correlation`, `rolling_correlation`, `fisher_z_test`, `regime_correlation` |

Data sourced via `src/data/binance_client.py` with automatic parquet caching. All notebooks reproduce from a clean kernel restart.
