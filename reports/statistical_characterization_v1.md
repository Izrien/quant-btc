# Statistical Characterization of Crypto Assets: BTC, ETH, and BNB
**Version:** 1.0
**Date:** 2026-03-13
**Phase:** 1D — Consolidation and Reporting
**Author:** Izrien (quant-btc project)
**Notebooks:** 01–16 (Phase 1A, 1B, 1C)
**Dataset:** BTC/USDT, ETH/USDT, BNB/USDT hourly data — August 2017 to March 2026
**Observations:** ~74,980 hourly bars per asset

---

## Purpose

This document synthesizes every empirical finding from Phase 1 into a single
portfolio-quality reference. Every claim is anchored to a specific number. Every number
has a stated trading implication. This report is the primary input to Phase 2 strategy
design: no strategy parameter, threshold, or model assumption should be set without
first consulting the relevant section here.

---

## 1. Return Distributions

### Findings

BTC hourly log-returns over the full 2017–2026 sample (~74,980 observations) exhibit
severe departures from normality across every diagnostic applied.

**Summary statistics (BTC hourly log-returns):**
- Mean: 0.000037 (indistinguishable from zero at hourly frequency)
- Hourly standard deviation: ~0.0078
- Excess kurtosis: ~11 (vs. 0 for a Gaussian)
- Degrees of freedom from Student-t MLE fit: df ≈ 1.94

The Jarque-Bera test rejects normality at p < 0.001 for all three assets. Q-Q plots
confirm that tail probabilities are approximately 12× higher than a Gaussian with the
same variance — extreme hourly moves (beyond 4σ or 5σ) occur routinely rather than
once per century as Gaussian models imply.

Fitting a Student-t distribution provides a materially better fit than a Gaussian,
capturing the leptokurtic shape. The estimated df ≈ 1.94 for BTC is particularly
significant: at df < 2, the theoretical fourth moment (kurtosis) does not exist, which
means the sample kurtosis is unstable and will vary across windows without converging.
This directly explains the Taylor effect observed in Phase 1B: |returns| autocorrelation
is 3–7× stronger than squared-returns autocorrelation, because squaring an already
heavy-tailed series amplifies instability.

**Trading implication:** Any model that assumes Gaussian returns — including standard
Kelly criterion sizing, Gaussian VaR, and z-score thresholds calibrated on empirical
standard deviations — will systematically underestimate tail risk for BTC. Fractional
Kelly (half or quarter) is the minimum adjustment required. All VaR calculations must
use Student-t or empirical quantiles, not Gaussian quantiles.

---

## 2. Stationarity

### Findings

Both ADF (null: unit root present) and KPSS (null: series is stationary) tests were
applied to log-prices and log-returns for BTC, ETH, and BNB. Results are consistent
across all three assets.

**Log-prices:** ADF fails to reject the unit root null (p > 0.1 for all assets);
KPSS rejects the stationarity null (p < 0.01 for all assets). Both tests confirm
log-prices are I(1) — non-stationary random walks.

**Log-returns:** ADF strongly rejects the unit root null (p < 0.001 for all assets);
KPSS fails to reject the stationarity null. Both tests confirm log-returns are I(0) —
approximately stationary.

**Log-price vs. price transformation:** The log transformation matters. Raw prices
show stronger drift and heteroskedasticity that can produce spurious ADF rejection in
some windows. Log-prices produce more reliable test statistics and are the correct input
for all subsequent modeling.

**ADF power caveat:** Standard ADF implicitly assumes finite variance. With df ≈ 1.94
for BTC, the fourth moment does not exist and the second moment is highly unstable
across windows. ADF retains asymptotic validity under heteroskedasticity, but its power
can degrade and confidence intervals on the test statistic widen materially when the
underlying distribution has this degree of tail heaviness.

**Trading implication:** Returns are the correct modeling domain for all mean-equation
models (ARMA). Prices are the correct domain for cointegration analysis (pairs trading
requires I(1) series). The stationarity boundary is not a technicality — using prices
where returns are required, or vice versa, invalidates any hypothesis test built on top.

---

## 3. Autocorrelation Structure

### Findings

ACF and PACF were computed for BTC log-returns and BTC squared log-returns at lags
1–50. The contrast between these two series is the single most important diagnostic in
Phase 1B.

**Returns ACF:** Near-zero autocorrelation at all lags. A slight negative AR(1)
coefficient is present, consistent with bid-ask bounce (microstructure noise) rather
than genuine mean reversion. This effect vanishes completely after applying transaction
costs.

**Squared returns ACF:** Large, persistent autocorrelation at all lags 1–50, with
ACF(1) ≈ 0.183 and slow decay. The Ljung-Box Q-statistic on squared residuals after
ARMA fitting is 31,983 — overwhelming evidence of ARCH effects.

**ARMA model selection:** BIC-optimal model for BTC returns selects AR(1) or
ARMA(0,0), confirming that the mean equation carries near-zero predictable signal.
Residual diagnostics show whitened linear structure (Ljung-Box p > 0.05 on raw
residuals) but massive remaining structure in squared residuals.

**Best linear predictor performance:** The forecast improvement over a zero-mean
model is approximately 0.115 basis points per hour — compared to transaction costs of
approximately 10 basis points per round-trip. The economic significance gap is ~87×.

**Trading implication:** BTC returns are linearly unpredictable in the mean at hourly
frequency. This is a finding, not a failure — it confirms market efficiency for
directional prediction. The alpha opportunity lies entirely in the second moment:
volatility is highly predictable (see Section 4), and that predictability is the
correct source of edge. Any strategy built on directional ARMA signals will generate
negative expected value after friction.

---

## 4. Volatility

### Findings

**GARCH(1,1) parameters estimated on BTC hourly log-returns (×100 scaling internally):**
- α (innovation coefficient): ~0.08
- β (persistence coefficient): ~0.90
- ω (baseline variance): small positive constant
- Persistence: α + β = 0.98
- Distribution of innovations: Student-t required (Normal distribution rejected by
  Delta BIC comparison)

**Persistence and shock half-life:** With α + β = 0.98, the half-life of a variance
shock is:

  t₁/₂ = ln(0.5) / ln(0.98) ≈ 34.3 hours ≈ 1.4 days

A large volatility event (liquidation cascade, macro shock) takes approximately 34 hours
to decay to half its initial impact. Volatility regimes are therefore "sticky" at the
hourly frequency — a spike detected at time t will still be elevated at t+24h with
high probability.

**Conditional volatility predictive power:** GARCH conditional volatility carries
2.19× more mutual information (MI) about future |returns| than simple lagged |returns|.
This is the quantitative confirmation that the model is extracting genuine signal, not
just fitting noise.

**EGARCH comparison:** The asymmetric EGARCH model detects a leverage-effect gamma
coefficient near zero or slightly positive for BTC, in contrast to the strongly negative
gamma seen in equities. This implies that BTC volatility reacts nearly symmetrically to
positive and negative shocks — upward liquidation events (FOMO, short squeezes) generate
as much volatility as downward crashes.

**Volatility of volatility:** The distribution of realized rolling volatility itself
has skewness ≈ 3.27 and kurtosis ≈ 20.63. Volatility does not just cluster — it
occasionally explodes in fat-tailed spikes that standard GARCH(1,1) with Normal
innovations materially underestimates.

**Trading implication:** Position sizing must be dynamically conditioned on σ_t from
the GARCH model, not on a static historical volatility estimate. The 34-hour shock
half-life means that defensive sizing must remain in place for approximately 2–3 days
following an extreme event. With α+β approaching 1 (IGARCH boundary), the risk of
infinite unconditional variance must be monitored — if persistence reaches 1.0, the
standard GARCH framework breaks down and requires regime-switching extensions.

---

## 5. Cointegration and Spread Analysis

### Findings

Engle-Granger two-step cointegration tests were applied to all BTC, ETH, and BNB
log-price pairs over the full sample. The prerequisite — all series being I(1) — was
confirmed in Section 2.

**Full-sample Engle-Granger results:**

| Pair      | ADF p-value | Verdict              |
|-----------|-------------|----------------------|
| BTC/ETH   | 0.5387      | Not cointegrated     |
| BTC/BNB   | ~0.052      | Borderline (fails Bonferroni) |
| ETH/BNB   | ~0.056      | Borderline (fails Bonferroni) |

**BTC/ETH full-sample interpretation:** An ADF p-value of 0.5387 on the OLS residuals
provides no evidence of cointegration. The implied half-life from the AR(1) coefficient
on the spread is approximately 7,872 hours (~328 days). A spread with a 328-day half-life
covers only 1.4 half-lives in a 1-year analysis window — the strategy would hold
positions for weeks before any mean reversion, accumulating funding costs and drawdown
throughout.

**Static OLS hedge ratio:** β = 0.8134, estimated over the full sample. This is a
look-ahead-biased quantity — it uses data from the entire 2017–2026 period to set a
ratio that would have been applied at earlier dates. The rolling range of β is
[-0.70, +1.98], a swing of 2.68 units over the sample period. The static OLS beta is
therefore not representative of any particular sub-period regime and should not be used
operationally.

**BNB pairs:** Both BNB pairs produce p-values near 0.05, but applying the Bonferroni
correction for three simultaneous tests raises the required threshold to 0.05/3 ≈ 0.017.
Neither BNB pair clears this threshold. The evidence is suggestive but not statistically
conclusive at the full-sample level.

**Rolling cointegration analysis (90-day windows):** Despite full-sample rejection,
rolling analysis reveals substantial intermittent mean reversion: **69.5% of 90-day
windows show half-life under 30 days** for BTC/ETH. This transforms the conclusion from
"no pairs trading opportunity" to "regime-dependent opportunity requiring active
detection."

**Trading implication:** A passive, always-on statistical arbitrage strategy on BTC/ETH
is not viable — full-sample non-cointegration is the correct finding and must not be
glossed over. However, 69.5% of rolling 90-day windows exhibiting half-lives under 30
days indicates that intermittent mean reversion is the norm, not the exception, within
sub-periods. Phase 2 strategy design must focus on regime detection (HMM on rolling ADF
statistics) to enter only during confirmed mean-reversion windows, rather than holding
the spread statically.

---

## 6. Ornstein-Uhlenbeck Process Parameters

### Findings

OU parameters were estimated via MLE on the BTC/ETH spread from Week 12, then
validated using the Euler-Maruyama simulation framework from Week 16.

**BTC/ETH spread OU parameters (full sample):**
- κ (mean-reversion speed): 0.000111 hr⁻¹
- Half-life: ln(2)/κ ≈ 6,244 hours ≈ 260 days
- σ (diffusion coefficient): 0.0027
- μ (long-run mean): estimated from OLS intercept
- Stationary std (long-run): σ/√(2κ) = 0.1829

**The 67× amplification factor — the most important calibration number in Phase 1:**

The stationary standard deviation of the OU process (σ/√(2κ) = 0.1829) is **67 times
larger** than the diffusion coefficient σ = 0.0027. This distinction is not a
mathematical curiosity — it is the most common calibration error in pairs trading
implementation.

The diffusion coefficient σ describes the noise of a *single hourly step*. The
stationary standard deviation σ/√(2κ) describes the equilibrium distribution of the
*entire spread process* once it has fully converged. Entry thresholds for pairs trading
must be set as multiples of σ/√(2κ), not multiples of σ. Setting thresholds at ±2σ
(the per-step diffusion) instead of ±2·σ/√(2κ) (the stationary distribution) produces
thresholds 67× too tight — the strategy fires on every hourly noise fluctuation rather
than on genuine extreme deviations.

**The 38% transient-regime gap:**

The 8,760-hour (1-year) analysis window covers only 8,760 / 6,244 ≈ **1.4 half-lives**.
Because the spread has not had sufficient time to converge to its stationary distribution,
the empirical spread std measured over any 1-year window (0.1134) systematically
**underestimates** the true long-run std (0.1829) by 38%.

Consequence: entry thresholds calibrated on a 1-year rolling empirical std will be
biased too tight. The strategy will trigger on deviations that appear extreme relative
to the short-window distribution but are unremarkable relative to the true stationary
distribution. This produces premature entries followed by continued spread divergence.

**BNB pairs comparison:**
- κ ≈ 0.000222 hr⁻¹ (~2× faster mean reversion than BTC/ETH)
- Half-life: ~130 days
- Amplification factor σ/√(2κ)/σ ≈ 47×

BNB pairs offer materially more favorable OU parameters for Phase 2: faster mean
reversion reduces holding period and funding cost exposure, and 2× higher κ means a
1-year window covers approximately 2.8 half-lives — substantially closer to stationarity.

**Trading implication:** All Phase 2 entry and exit thresholds must be expressed as
multiples of σ/√(2κ), not σ. A ±2σ/√(2κ) entry threshold corresponds to ±0.366 spread
units for BTC/ETH. The open question for Phase 2 design is whether to use the
theoretical σ/√(2κ), the rolling empirical std, or a GARCH-conditional std — the 38%
gap between them represents a material design risk that must be resolved before
Week 31.

---

## 7. Kalman Filter — Dynamic Hedge Ratio

### Findings

A state-space Kalman filter was implemented to estimate the BTC/ETH hedge ratio
β_t dynamically at each hourly timestep, replacing the static OLS estimate β = 0.8134
from Section 5.

**Static vs. dynamic spread comparison:**

| Metric                  | Static OLS Spread | Kalman Filtered Spread |
|-------------------------|-------------------|------------------------|
| Spread std              | 0.1134            | ~0.0013 (84× reduction)|
| ADF statistic           | -1.985            | -34.691                |
| ADF p-value             | >0.05             | <0.001                 |
| Implied half-life       | ~260 days         | ~0.3 hours             |

The 84× compression in spread standard deviation and the ADF improvement from -1.985
to -34.691 are dramatic. However, these numbers require careful interpretation.

**The Kalman Innovation Trap — the central finding of Week 13:**

The near-zero half-life (0.3 hours) and extreme ADF statistic on the Kalman output do
not measure tradeable mean reversion. They measure **filter correctness**: the filter is
updating the hedge ratio β_t rapidly in response to new price data, which causes the
innovation (the one-step prediction error) to be nearly white noise by construction.
A filter that perfectly tracks the data produces near-zero residuals by design — this
is evidence of a well-calibrated filter, not evidence of a mean-reverting market.

The rigorously tradeable quantity is the filtered residual:

  e_t = y_t − β_t · x_t − α_t

computed using the *current* state estimate (before the next update), not the
innovation. The filtered residual preserves the economic spread while removing the
look-ahead contamination from the update step. Constructing the correct filtered residual
and re-running ADF on it is an open Phase 2 implementation item.

**β_t time-variation:** The rolling hedge ratio β_t oscillates substantially over the
sample, with full-sample range [-0.70, +1.98]. The static OLS value of 0.8134 is the
sample mean of this time-varying series — a reasonable average but a poor real-time
estimator in any given regime.

**Trading implication:** The Kalman filter is the correct tool for dynamic hedge ratio
estimation. Its output is *not* directly tradeable as a spread signal without first
constructing the filtered residual correctly. The sensitivity parameter δ (process noise
covariance) must be calibrated out-of-sample using a Sharpe-based objective function
with realistic transaction costs, not MSE minimization — MSE minimization maximizes
tracking speed, which collapses spread amplitude below the friction threshold.

---

## 8. Information-Theoretic Dependence

### Findings

Mutual information (MI) was estimated using the K-Nearest Neighbors (KNN) method
(Kraskov-Stogbauer-Grassberger estimator) for BTC returns and squared returns at lag 1,
with permutation tests to establish statistical significance.

**BTC log-returns:**
- MI(r_t, r_{t-1}): 0.0436 nats, permutation test p ≈ 0 (statistically significant)
- Pearson autocorrelation r(1): ~0.00 (not significant)

The divergence between MI > 0 and Pearson ≈ 0 proves that BTC returns contain
**nonlinear dependence** that is completely invisible to linear correlation. The market
is not independent at lag 1 — it is *linearly* unpredictable. These are different
statements.

**BTC squared log-returns (volatility proxy):**
- MI(r_t², r_{t-1}²): substantially higher than MI on raw returns
- GARCH conditional volatility carries **2.19× more MI** about future |returns| than
  simple lagged |returns|

This 2.19× ratio is the quantitative justification for GARCH over simple rolling
volatility: the model extracts signal that raw squared returns leave on the table.

**BTC-ETH lead-lag:**
- MI between BTC returns and ETH returns at lag 1: 0.0387 nats, p ≈ 0
- Linear r² ≈ 0 for the same relationship

There is a statistically significant nonlinear predictability channel from BTC to ETH
(and vice versa) that Pearson correlation cannot detect. This is a Phase 2 candidate
signal.

**Normalized MI limitation:** The normalized MI metric returns 0.0 for all BTC series
due to a module edge case (negative differential entropy triggers a guard clause). The
raw MI values are correct; the normalization is unreliable for this data and should not
be used for cross-asset comparisons.

**Trading implication:** MI is the feature selection and validation engine for Phase 2
— not a direct trading signal (it lacks directionality/sign). Any candidate feature
that fails a KNN-MI permutation test against forward returns should be discarded before
it enters the model. The BTC→ETH MI channel (0.0387 nats with r² ≈ 0) is a concrete
candidate for a lead-lag signal that would be completely missed by Pearson-based
selection.

---

## 9. Continuous-Time Foundations

### Findings

**Geometric Brownian Motion — four dimensions of failure for BTC:**

GBM (dS = μS dt + σS dW) was simulated and compared to actual BTC price paths. The
model fails on all four empirically testable dimensions:

1. **Kurtosis gap:** GBM produces log-normal returns with kurtosis ≈ 3. BTC excess
   kurtosis ≈ 11. GBM underestimates tail probabilities by approximately 12×.
2. **ACF(r²) = 0 by construction:** GBM has independent increments, producing zero
   autocorrelation in squared returns. BTC ACF(1) on squared returns ≈ 0.183.
3. **Mutual information:** GBM increments are independent, producing MI ≈ 0. BTC
   MI(r_t, r_{t-1}) = 0.0436 nats.
4. **Tail multiplier:** Empirical tail probabilities at 4σ are ~12× the GBM prediction.

GBM is not a modeling choice for BTC — it is a baseline to be definitively rejected.
Its primary value is as the foundation for understanding why more complex models
(OU, GARCH-diffusion, jump-diffusion) are necessary.

**Itô's formula — identifying the correct and incorrect terms in the OU solution:**

The exact OU solution, derived via the Itô-Doeblin formula, is:

  X(t) = μ + (X(0) − μ)e^{−κt} + σ∫₀ᵗ e^{−κ(t−s)} dW(s)

Itô's formula allows precise identification of which term fails for real spread data:

- **Term 2 (deterministic decay): correctly specified.** The real spread ACF follows
  the theoretical e^{−κh} decay reasonably well, confirming the drift structure is sound.
- **Term 3 (stochastic integral): misspecified.** Constant σ produces Gaussian
  increments with zero ACF(Δspread²). The real spread shows excess kurtosis and positive
  ACF in squared changes — direct evidence of volatility clustering. The OU-GARCH hybrid
  targets exactly this term by replacing constant σ with the time-varying GARCH σ_t.

**Euler-Maruyama discretization bias:**

The bias sweep over 20 dt values from 1h to 250h confirms:
- At dt = 1 hour, κ·dt = 0.000111, long-run variance error = **0.59%**
- At dt = 250 hours, error remains below 1.6%

The 0.59% bias at hourly frequency is negligible. This validates the E-M scheme as the
correct discretization for the Phase 2 OU-GARCH hybrid: the approximation error is small
enough that replacing constant σ with per-step GARCH σ_t will not compound a
pre-existing numerical problem.

**OU simulation validation:**
- Max mean relative error across all timesteps: 0.081% (drift correctly implemented)
- Terminal std error: 0.81% (empirical 0.1814 vs analytical 0.1829)
- Max std relative error reported: 84.55% — this is a denominator artifact (analytical
  std ≈ 0 at t ≈ 0), not a simulation failure. The meaningful quantity is the terminal
  error of 0.81%.

**Trading implication:** The OU-GARCH hybrid is the correct Phase 2 model for the
BTC/ETH spread. The drift term (mean reversion) is correctly specified and requires no
modification. The noise term must be upgraded from constant σ to GARCH-conditional σ_t.
The E-M loop in `simulate_ou()` accommodates this with a single interface change
(scalar σ → per-step array). The Milstein scheme should be evaluated once σ_t becomes
state-dependent to assess whether the second-order correction materially improves
accuracy at hourly frequency.

---

## 10. Phase 2 Candidates — Summary and Recommendation

### Pair Rankings

| Pair    | Full-Sample ADF p | Half-Life (days) | κ (hr⁻¹)  | Rolling Coint. (90d, HL<30d) | Amplification Factor |
|---------|-------------------|------------------|-----------|------------------------------|----------------------|
| BTC/ETH | 0.5387            | ~260             | 0.000111  | 69.5% of windows             | 67×                  |
| BTC/BNB | ~0.052            | ~130             | ~0.000222 | TBD (Phase 2)                | ~47×                 |
| ETH/BNB | ~0.056            | ~130             | ~0.000222 | TBD (Phase 2)                | ~47×                 |

### Recommendation

**Primary Phase 2 targets: BNB pairs (BTC/BNB and ETH/BNB)**

Rationale:
- 2× faster mean-reversion speed (κ ≈ 0.000222 vs 0.000111 hr⁻¹) reduces holding
  period and funding cost exposure by approximately half
- ~130-day half-life means a 1-year window covers ~2.8 half-lives — the spread is
  substantially closer to stationarity, making rolling empirical std a more reliable
  threshold estimator
- Lower amplification factor (~47× vs 67×) means the gap between per-step σ and
  stationary std is smaller, reducing threshold calibration risk
- Borderline full-sample cointegration (p ≈ 0.05) is consistent with the rolling
  regime picture and warrants further investigation with rolling windows in Phase 2

**Secondary target: BTC/ETH lead-lag nonlinear channel**

The MI = 0.0387 nats with r² ≈ 0 between BTC and ETH at lag 1 identifies a nonlinear
predictability channel invisible to linear analysis. This is a distinct signal from the
cointegration spread — it requires a directional model (transfer entropy or MI-based
feature) rather than a mean-reversion model.

**BTC/ETH spread: viable only with regime detection**

Full-sample non-cointegration stands. The 69.5% rolling cointegration rate transforms
this from a rejected strategy to a conditionally viable one, requiring HMM-based regime
classification to activate entry only during confirmed mean-reversion windows. This is
the Strategy 2 framework from the roadmap (Weeks 31–34).

---

## Quantitative Summary

| Finding                                      | Value              | Source     |
|----------------------------------------------|--------------------|------------|
| BTC excess kurtosis                          | ~11                | Week 1     |
| Student-t degrees of freedom (BTC)           | df ≈ 1.94          | Week 1     |
| Tail probability ratio vs. Gaussian          | ~12×               | Week 15    |
| Jarque-Bera normality rejection (all assets) | p < 0.001          | Week 1     |
| BTC AR(1) coefficient on returns             | slightly negative  | Week 8/9   |
| Squared returns ACF(1)                       | ~0.183             | Week 8     |
| Best linear forecast improvement             | ~0.115 bps/hr      | Week 9     |
| Transaction cost per round trip              | ~10 bps            | Week 3     |
| GARCH α                                      | ~0.08              | Week 10    |
| GARCH β                                      | ~0.90              | Week 10    |
| GARCH persistence α+β                        | 0.98               | Week 10    |
| Volatility shock half-life                   | 34.3 hrs (~1.4 d)  | Week 10    |
| GARCH MI advantage over lagged |r|          | 2.19×              | Week 14    |
| BTC/ETH Engle-Granger p-value                | 0.5387             | Week 11    |
| BTC/ETH static OLS hedge ratio β             | 0.8134             | Week 11    |
| Rolling β range                              | [−0.70, +1.98]     | Week 13    |
| BTC/ETH full-sample half-life                | ~260 days          | Week 12    |
| BTC/ETH OU κ                                 | 0.000111 hr⁻¹      | Week 12    |
| BTC/ETH OU σ (diffusion)                     | 0.0027             | Week 12    |
| BTC/ETH stationary std σ/√(2κ)              | 0.1829             | Week 16    |
| Amplification factor σ/√(2κ) / σ (BTC/ETH) | 67×                | Week 16    |
| Empirical spread std (1-year window)         | 0.1134             | Week 16    |
| Transient-regime gap                         | 38%                | Week 16    |
| Analysis window in half-lives                | 1.4                | Week 16    |
| Rolling coint. rate (90d, HL<30d, BTC/ETH)  | 69.5%              | Week 12    |
| BNB pairs OU κ                               | ~0.000222 hr⁻¹     | Week 12    |
| BNB pairs half-life                          | ~130 days          | Week 12    |
| BNB amplification factor                     | ~47×               | Week 16    |
| Kalman spread std reduction                  | 84×                | Week 13    |
| Kalman ADF statistic (innovation)            | −34.691            | Week 13    |
| Static OLS spread ADF statistic              | −1.985             | Week 13    |
| BTC MI(r_t, r_{t-1})                         | 0.0436 nats        | Week 14    |
| BTC-ETH MI at lag 1                          | 0.0387 nats        | Week 14    |
| E-M bias at dt=1hr                           | 0.59%              | Week 16    |
| OU simulation terminal std error             | 0.81%              | Week 16    |
| OU mean relative error (max, all timesteps)  | 0.081%             | Week 16    |

---

## Open Questions for Phase 2

1. **Threshold calibration:** Should Phase 2 entry thresholds use rolling empirical std
   (0.1134), theoretical stationary std (0.1829), or GARCH-conditional std? The 38% gap
   makes this a material design decision. Must be resolved before Week 31.

2. **Filtered residual construction:** The Kalman filtered residual
   e_t = y_t − β_t·x_t − α_t (using current state, before update) has not been
   formally computed and tested. This is required before the Kalman hedge ratio can be
   used operationally. Open implementation item for Phase 2 Week 31 kickoff.

3. **BNB rolling cointegration:** The 69.5% figure applies to BTC/ETH. BNB pairs have
   not yet been subjected to rolling window analysis. Given their faster κ, the rolling
   cointegration rate is expected to be higher, but this must be confirmed empirically.

4. **OU-GARCH interface design:** The E-M loop uses a scalar σ_sqrt_dt. For the hybrid,
   this becomes a per-step array garch_sigma[t] * sqrt(dt). The one-line structural
   change is straightforward; the clean interface for passing the GARCH conditional
   variance series requires design work.

---

*Report generated from Phase 1 notebooks 01–16. All numbers reproducible by running
the corresponding notebook from a clean kernel. Pipeline verified clean March 2026.*
