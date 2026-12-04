# PREREG-003b — Volatility forecasting across the perpetuals panel (DEFERRED)

> **Status 2026-10-21: deferred, not binding.** v1.0 commits the narrower PREREG-003
> (`docs/prereg/003_vol1_volatility.md`): BTCUSDT only, HAR-RV vs GARCH(1,1)-t. This text
> is kept as written in its 2026-10-10 draft so the panel study can be revived later. Reviving it
> is a new dated commit, and every model it adds enters `N_VOL`. Its review findings
> (walk-forward geometry, GARCH segment initialisation, missing-data rules) must be resolved
> before it can bind.

**ID:** PREREG-003 · **Phase:** VOL-1 (showcase finish, phase 2) · **Status:** final text proposed 2026-10-10; binding from the commit that
merges it into `develop` (week 2), before any model is fitted. Moved from
`docs/specs/prereg_003_volatility_chapter_DRAFT.md` (PR #69).
**Base:** `develop @ 5d888a3` · **Depends on:** PREREG-000 (data layer, merged), PREREG-001 §0
(the 601-symbol backfill)
**Registry impact:** `N_SA` unchanged at 1. Opens a separate counter `N_VOL = 5` at commit.
See §9.

> This document is committed before any model is fitted and before any loss is computed. Every
> threshold, every model, every feature, every hyperparameter and every inference procedure
> below is fixed at commit. Section order is deliberate: for each hypothesis, **what the
> estimator returns under no effect is derived first, and the estimator is specified second.**
> That ordering is the direct lesson of PREREG-001 Amendment A2 — the bridge artefact was a
> two-line consequence of the estimator's construction and would have been found in an
> afternoon if the null had been derived as part of specifying it.

---

## 0. What this is, and what it is not

It is a pre-registered out-of-sample comparison of daily variance forecasts on 586 Binance
USDⓈ-M perpetuals, using realised variance built from the 1h backfill, plus two descriptive
cross-sectional characterisations (GJR asymmetry, variance persistence).

It is **not** a trading configuration. It emits no position, no threshold, no sizing rule and
no signal. It passes no economic gate. Nothing in it can be selected on for deployment, which
is why it does not increment `N_SA` (§9).

There is **no PROCEED/KILL gate**, because there is nothing to proceed to. The decision rule
(§8) is a *reporting* rule, fixed before data, that specifies what is written down under each
outcome. A reader should be able to check that the sentence written after the data was
committed to before it.

### 0.1 Curriculum weeks this builds on

| Week | Content | Module in repo |
|---|---|---|
| W4 | Volatility clustering, ARCH effects, Ljung–Box on squared returns | `src/stats/volatility.py` |
| W8 | Returns vs squared-returns ACF contrast — why GARCH exists | `src/stats/diagnostics.py`, `src/stats/acf_pacf.py` |
| W10 | GARCH(1,1): α shock-sensitivity, β persistence, α+β<1; conditional vs realised vol; EGARCH. Milestone: production-grade tool | `src/models/garch.py` |
| W21–24 | Costs, purged/embargoed CV, deflated Sharpe, CSCV (de Prado Ch 5, 7, 8) | `src/backtest/metrics.py` |
| W25–26 | Purged CV framework + methodology consolidation | `src/backtest/purged_cv.py` |
| W27–30 | Markov-switching on conditional vol (S1) | `src/models/hmm_regime.py` |

This chapter is the first work in the project to use the RV machinery the curriculum built at
W4/W8/W10 against the perp panel the stat-arb workstream produced. It repeats none of it: W10
fit GARCH to one BTC series; this fits a registered model set to 586 series under purged CV
with a pre-committed loss.

### 0.2 Two prior results that constrain this design, declared up front

**(a) The W65a GARCH leakage.** `docs/curriculum_roadmap_v6_consolidated.md` W65a records that
the Option B assessment used a full-sample GARCH fit inside a walk-forward evaluation and that
the resulting verdict was disclosed as an upper bound. That is the exact failure mode this
study is most exposed to. It is why **per-fold refitting with no cross-fold parameter carryover
is pre-committed** (§6.3) and why the purge derivation (§6.2) starts from the recursive models'
initialisation rather than from a round number.

**(b) BTCUSDT's asymmetry has already been looked at.** `reports/q05_garch_family_decision_memo.md`
records EGARCH winning the W10 BIC comparison by ΔBIC +4,939 on BTCUSDT, and Engle–Ng sign-bias
tests on the production series giving a negative size bias `t = −6.805` (p = 1.0e-11) with joint
Wald p = 4.0e-12. `T-08` (EGARCH) is registered in `reports/trial_registry.md` since 2026-08-23.
Therefore **H4 (GJR asymmetry) is not a blind test on BTCUSDT.** Pre-committed handling:
BTCUSDT is excluded from the H4 cross-sectional summary statistics and reported separately, by
name, as a symbol whose asymmetry was examined before this pre-registration existed. The other
585 symbols are blind.

---

## 1. Data, universe, and the two prerequisite facts

### 1.1 Source

`data/perp/um/<SYMBOL>/{1h.parquet, funding.parquet, premium_1h.parquet}` — 586 symbols with
data, range `[2023-09-12 00:00, 2026-09-12 00:00)` UTC, 8,827,827 1h bars, 8,713,376
premium-index bars, 1,811,950 funding rows, 0 symbols with unexplained missing bars
(`reports/sa1_backfill_2026-09-12.md` §Run 3). One file per symbol per series, no date
partitioning, pandera-validated on write.

### 1.2 §0 prerequisite gate — two data facts, established before the model set runs

Both were flagged as unestablished in the 092126 gather. Neither is a modelling choice; each is
a fact about the store that the GARCH-X regressor depends on. This is a gate in the PREREG-001
§0 sense: it must pass before §7 executes, and it is not part of any hypothesis.

- **D1 — funding stamps lie on the 1h grid.** PREREG-000 A3 specifies snapping raw stamps to
  the nearest 1h boundary with a 60 s jitter tolerance, but no committed artefact states that
  the result holds across the backfill. Check: for every included symbol, every funding stamp
  is an exact hour boundary. Report the count of exceptions per symbol. **Gate: zero
  exceptions.** Any exception is a loader finding, reported, and the symbol is excluded from H3
  only.
- **D2 — per-symbol funding interval in force by date.** Only the free-text `Funding segments`
  column exists. Derive, from the stored `interval_hours`, a per-symbol (date → interval)
  table, and from it a per-symbol-day count of expected settlements. **Gate:** for every
  included symbol-day used in H3, the day's funding is computable from stamps whose
  `interval_hours` are all known and whose count matches the interval in force. Symbol-days
  failing this are excluded from H3 and counted in the report. No 8h assumption anywhere.
- **D3 — exclusions from H3 only, named before data.** The five OI-07 symbols with a funding
  hole (AIAUSDT, CVXUSDT, ESPORTSUSDT, PUMPUSDT, SLPUSDT) and the 30 symbols with no
  premium-index series (25 BUSD contracts, BTSUSDT, COCOSUSDT, HNTUSDT, SRMUSDT, BTCSTUSDT —
  OI-10) are excluded from H3/M4 by name. They remain in H1, H2, H4, H5, which use klines only.
  The remaining OI-08 ambiguity (single-difference funding segments, 394 of 586 symbols) is
  handled by D2's per-day settlement-count check rather than by a rule about segments.

D1–D3 turn four open items that were parked as "recorded, not worked" into load-bearing
prerequisites of a study that does need them. That is the correct disposition: they were
blocking SA-2's cost model, and SA-2 is closed, but the same facts bind any use of funding as
data.

### 1.3 Universe rule (VOL-PRE-02), pre-committed, reported not chosen

A symbol is included if, over the backfill range:

1. it has at least **750 complete daily RV observations** (see §2.1 for "complete"), and
2. it was listed for at least 180 days before its first included day.

Delisted symbols are included while listed. Survivorship is not introduced here; the panel is
as-of. `n_included` is reported, never capped. If `n_included < 100` the study reports that and
proceeds — a smaller panel widens the confidence intervals, it does not change the design.

### 1.4 Pilot subset (VOL-PRE-14), sealed

Thirty symbols are reserved as a **power pilot**: every 20th symbol of the included universe
after sorting ascending by symbol name, taking the first 30. Deterministic, computable before
any fit, no discretion.

The pilot exists for one purpose: to estimate the loss-differential dispersion `σ_d` and
`SE(δ̂)` needed for the detection limits in §5, **before** the main run. Pre-committed and
binding:

- The pilot's QLIKE differentials, model rankings and δ̂ values are **never reported as
  results** and **never used to choose, alter, drop or add a model**.
- The pilot symbols are permanently excluded from every reported quantity in §7 and §8.
- The pilot runs after this document is committed and before the main run. Its only output is
  `reports/vol1_power_<date>.md`, containing the detection limits and nothing else.

This mirrors PREREG-002's null-before-data ordering: the quantity that determines what counts
as detectable is computed on data that never enters the result.

---

## 2. The realised-variance target, and its measurement error

### 2.1 Estimator (VOL-PRE-01)

For symbol *i* and UTC day *t*, from the 1h close-to-close log returns `r_{i,t,j}`,
*j* = 1…24:

```
RV_{i,t} = Σ_{j=1}^{24} r_{i,t,j}²
```

A day is **complete** iff all 24 bars are present. Incomplete days are dropped, not
interpolated; their count is reported per symbol. No microstructure-noise correction, no
subsampling, no realised-kernel: at 1h sampling on these instruments the noise-to-signal ratio
is small relative to the M = 24 discretisation error derived below, and adding a noise
correction would be an unregistered estimator choice. This is a pre-commitment, not a claim
that noise is zero.

The 24/7 market is the substantive advantage of this dataset: there is no overnight return, so
`RV` is a clean estimate of the whole day's integrated variance. In equity work the overnight
gap is either dropped (biasing `RV` down) or added as one squared return (adding a
low-frequency term with different properties). Neither compromise is needed here, and the
comparison in H1 is therefore cleaner than its equity analogues.

### 2.2 Measurement error, derived before anything is fitted

`RV` is a proxy, not the target. Under a continuous semimartingale with no jumps, as the
intraday sampling frequency M → ∞,

```
RV_t →p  IV_t = ∫_{t-1}^{t} σ²(u) du
√M (RV_t − IV_t) / √(2 IQ_t)  →d  N(0, 1),     IQ_t = ∫ σ⁴(u) du
```

At M = 24 with locally constant volatility, `IQ ≈ IV²`, so the relative standard error of `RV`
as an estimator of `IV` is

```
sd(RV_t) / IV_t  ≈  √(2/M)  =  √(2/24)  ≈  0.289
```

**Roughly 29% relative noise per symbol-day, before data.** Three consequences, all
pre-committed as interpretation rather than discovered afterwards:

1. There is an **errors-in-variables ceiling** on forecast accuracy. Even a forecast equal to
   `IV_t` exactly cannot achieve zero loss against `RV_t`. Reported `R²` on log-RV is therefore
   bounded above by roughly `Var(log IV)/(Var(log IV) + Var(log RV − log IV))`, and the
   comparison in H1 is a *relative* comparison, never an absolute accuracy claim. No absolute
   `R²` is reported as a quality statement.
2. The loss function must be **robust to proxy noise** in Patton's (2011) sense — this is the
   derivation in §3, and it is the reason the loss is not a free choice.
3. Noise is common to all models compared, so it inflates both losses and *reduces the power*
   of the comparison. The detection limit in §5 must be computed with the proxy noise in it,
   which the pilot does automatically because it works on the same proxy.

### 2.3 Target and horizon (VOL-PRE-03)

Primary target: `log RV_{i,t+1}`, horizon **h = 1 day**. Horizons h = 5 and h = 22 (cumulative
variance over the window, scaled) are **reported and never selected**; using either to decide
anything enters `N_VOL`.

### 2.4 Log specification and the Jensen correction (VOL-PRE-04)

All models forecast in logs and are converted to variance for scoring:

```
σ̂²_{i,t+1} = exp( μ̂_{i,t+1} + s²_i / 2 )
```

where `μ̂` is the log-RV forecast and `s²_i` is the in-fold residual variance of the log-RV
regression for that symbol and fold. The log specification is pre-committed for two reasons,
both of which must survive being wrong: variance positivity is automatic, and log-RV is
empirically close to Gaussian (Andersen–Bollerslev–Diebold–Labys), so OLS standard errors on
the HAR regression are well behaved. The `exp(s²/2)` term is the Jensen correction: without it
`exp(μ̂)` estimates the conditional *median* of `RV`, not the mean, and QLIKE — which is
minimised at the conditional mean — would penalise every log-based model systematically
relative to GARCH, which forecasts variance directly. **Omitting this correction would have
produced a spurious GARCH win.** It is stated here so that the reader can see it was not
discovered after an unfavourable result.

---

## 3. The loss function, derived — why QLIKE is primary (VOL-PRE-05)

The loss is not a taste. Given a noisy proxy, only a restricted class of losses ranks forecasts
correctly.

**Requirement.** Let `h` be a variance forecast and `RV` a proxy with
`E[RV_t | F_{t-1}] = IV_t`. A loss `L(RV, h)` is *robust* if

```
argmin_h  E[ L(RV_t, h) | F_{t-1} ]  =  IV_t
```

i.e. the expected loss is minimised at the true conditional variance despite the proxy's noise.
Patton (2011) characterises this class: it is the Bregman divergences generated by convex
functions of the variance. Two canonical members:

```
MSE:    L_M(RV, h) = (RV − h)²                        (generator: h²)
QLIKE:  L_Q(RV, h) = RV/h − log(RV/h) − 1             (generator: −log h)
```

Both are robust. Losses outside the class — mean absolute error on variance, MSE on log
variance, MSE on standard deviation, `R²` from a Mincer–Zarnowitz regression — are **not**
robust: their minimisers are displaced by the proxy noise, and a ranking produced with them can
reverse the true ranking. None of them is used to decide anything here.

**Why QLIKE rather than MSE as primary.** Three reasons, in order of weight.

1. **Scale invariance across the cross-section.** `L_Q` depends on `RV/h` only, so it is
   invariant to rescaling variance. `L_M` is in units of variance², so a pooled MSE over 586
   symbols spanning BTC to the ±2%-capped meme tier is dominated by the few highest-variance
   symbols, and a pooled MSE over time is dominated by the few highest-variance days. A pooled
   MSE comparison is, in effect, a test about the tail of the panel. QLIKE weights every
   symbol-day by its proportional error, which is the question actually being asked.
2. **It is the Gaussian quasi-likelihood.** Up to a constant, `L_Q` is `−2×` the Gaussian
   log-likelihood of a zero-mean observation with variance `h` evaluated at `RV`. So the QLIKE
   ranking is the likelihood ranking under the working model, which is the natural criterion
   for models estimated by QMLE (M2–M4 are).
3. **Finite-sample power.** `L_M`'s loss differential inherits the fourth moment of returns;
   with the excess kurtosis this panel carries (BTC alone: excess kurtosis ≈ 30,
   `reports/statistical_characterization_v1.md`), the MSE differential is extremely heavy-tailed
   and its HAC standard error converges slowly. QLIKE's differential is far better behaved.
   Given the detection limit in §5 is tight, this matters.

**MSE is computed and reported at every comparison**, as the registered secondary. It is never
used to decide. If QLIKE and MSE disagree in sign, that disagreement is itself a reported
finding with the scale-concentration explanation above, and the QLIKE verdict stands — because
it was pre-committed as primary, not because it came out better.

---

## 4. Hypotheses — null derived first, estimator second

### 4.1 H1 (primary) — HAR-RV vs GARCH(1,1)

**What the test statistic returns under no difference.** Let
`d_{i,t} = L_Q(RV_{i,t}, σ̂²_{M1}) − L_Q(RV_{i,t}, σ̂²_{M2})`. Under H0 the two models have
equal expected QLIKE, `E[d] = 0`. The naive pooled statistic is
`t = mean(d) / (sd(d)/√(n_sym · n_day))`. **This statistic is not asymptotically N(0,1) here,
and its null is badly mis-centred in dispersion, for a reason established in this repo:** the
liquid perp universe is a one-factor market at daily resolution — the Marchenko–Pastur
threshold selected `K_t = 1` on 573 of 596 dates (`reports/sa1_factor_ou_2026-09-13.md` §4,
III.3 of the strategy review). Volatility shares that common factor even more strongly than
returns do. Loss differentials are therefore heavily cross-sectionally correlated, and the
effective number of independent observations is close to the number of **dates**, not
symbol-days. A pooled standard error over 586 × 750 ≈ 440,000 observations understates the true
one by a factor of order √586 ≈ 24.

This is the same class of error as PREREG-002's original null, which drew block-shift offsets
shorter than the signal window and produced a 1st percentile of −9.2. The resampling unit must
respect the dependence structure, and it must clear every feature lookback.

**Estimator, specified after the null (VOL-PRE-13).** Diebold–Mariano on the date-aggregated
differential, with a **circular moving-block bootstrap over dates**:

- Aggregate first: `d̄_t = mean_i d_{i,t}` over included symbols on date *t*, preserving the
  cross-section inside each date rather than resampling across it.
- Block length **L_b = 22 days**, equal to the longest HAR lookback, so a resampled block cannot
  straddle the feature window that produced its own observations.
- **B = 10,000** bootstrap replications, seed root `20260921`.
- Report `mean(d̄)`, the bootstrap 2.5th/97.5th percentiles, and the implied two-sided p-value.
  Also report the Newey–West HAC standard error on `d̄_t` with lag `⌈1.5 · L_b⌉ = 33` as a
  registered cross-check; if bootstrap and HAC disagree materially that is reported, and the
  bootstrap is primary.
- Expected effective sample size, stated before data: with ~750 dates and L_b = 22,
  `n_eff ≈ 34 blocks`. **Thirty-four is the real sample size of this comparison.** It is written
  here so that no one later mistakes 440,000 symbol-days for information.

M1 and M2 are **non-nested**, so DM is valid under the null.

### 4.2 H2 — gradient-boosted RV model vs HAR-RV

Same null derivation, same estimator, same block bootstrap, on
`d_{i,t} = L_Q(·, σ̂²_{M5}) − L_Q(·, σ̂²_{M1})`. M5 and M1 are non-nested. Pre-committed
question: does a flexible learner on registered RV features beat the linear HAR on 24/7 crypto
RV? Both outcomes are findings (§8).

### 4.3 H3 — funding as a GARCH-X regressor: δ = 0

**What the test statistic returns under no effect.** M4 nests M2 (δ = 0 recovers it). Two
distinct problems follow, and both must be handled before the estimator is written down.

1. **The forecast comparison is nested, so DM is invalid.** Under H0 the two models' forecasts
   coincide asymptotically, the loss differential degenerates to zero, and the DM statistic
   does not have a normal limit (Clark–West; Giacomini–White). Pre-committed handling: for the
   nested pair, the forecast comparison uses **Giacomini–White conditional predictive ability**
   with a fixed rolling estimation window — which is valid for nested models precisely because
   the estimation window does not grow — and reports the Clark–West adjusted statistic as the
   registered cross-check. The unadjusted DM is not reported for this pair at all.
2. **The QMLE t-statistic on δ̂ is not N(0,1) in finite samples with a persistent regressor.**
   Daily cumulative funding is highly persistent. Under H0 (δ = 0 and the regressor irrelevant),
   the finite-sample distribution of `t_δ̂` is over-dispersed, and using ±1.96 would over-reject.
   **The null is therefore calibrated by simulation, before the data statistic is computed**,
   in two independent ways:
   - **(a) Parametric null.** For each included symbol, fit M2, then simulate 1,000 GARCH(1,1)-t
     paths at the fitted `(ω̂, α̂, β̂, ν̂)`, attach the symbol's *actual* funding series
     unchanged (persistent, and irrelevant by construction), refit M4, and take the empirical
     distribution of `t_δ̂`. Threshold `t*_δ` = the more extreme in magnitude of ±2.576 (a
     pre-committed two-sided 1% floor) and the simulated 0.5th/99.5th percentiles.
   - **(b) Circular block shift of the regressor.** Shift the funding series against the return
     series by an offset drawn uniformly from `[L_max + 1, T − (L_max + 1)]`, where `L_max` is
     the longest lookback of any feature or burn-in in the study (§6.2), so the shifted
     regressor cannot overlap the window that produced the variance path in either direction.
     1,000 replications. This is PREREG-002 Amendment A1's correction applied in advance rather
     than after the fact.
   - The two calibrations must agree to within a pre-committed tolerance of 0.25 on the
     threshold; disagreement beyond that is reported as a finding and the **more conservative**
     threshold binds.

**Compute budget (VOL-PRE-17), pre-committed.** The §1.4 power pilot also
times one replication of each calibration (a) and (b) per pilot symbol and
extrapolates the CPU-hours needed for the full included universe. If that
estimate exceeds 24 CPU-hours, both calibrations are run on a sealed random
subset of 100 included non-pilot symbols, drawn with seed 20260921 before any
H3 statistic is computed, and the resulting `t*_δ` applies to every symbol.
The estimate, and whether the fallback fired, are written into
`reports/vol1_power_<date>.md`. The fallback changes compute, not the test:
the null distribution is estimated from fewer symbols, which widens its
sampling error, and that is reported.

**Regressor, specified after the null (VOL-PRE-11).** Exactly one, primary:

```
x_{i,t} = | ΣF_{i,t} | / sd_22( ΣF_{i,·} )          entering as  σ²_{i,t} = ω + α ε²_{i,t-1} + β σ²_{i,t-1} + δ x_{i,t-1}
```

where `ΣF_{i,t}` is the sum of funding rates over the settlement stamps falling in UTC day *t*,
computed from the stored per-row `interval_hours` under D2 with no 8h assumption, and `sd_22` is
the trailing 22-day standard deviation. The **absolute value** is pre-committed: the hypothesis
is that the *magnitude* of funding pressure carries variance information, a large negative
funding being as much a stress signal as a large positive one. It also keeps `x ≥ 0`, so
variance positivity holds for any `δ ≥ 0` and requires only an explicit per-observation check
for `δ < 0`. If positivity is violated on more than 1% of a symbol's observations, that
symbol's M4 fit is **reported as failed, not floored**, and counted.

Registered robustness rows, before data, decided by nothing: the **signed** standardized daily
funding (a different hypothesis — does the direction of carry predict variance), and the
**daily mean premium index** in place of funding. Both reported; neither used to decide.

### 4.4 H4 (descriptive, no test) — the sign of GJR γ across the cross-section

GJR-GARCH(1,1,1):

```
σ²_t = ω + ( α + γ · 1{ε_{t-1} < 0} ) ε²_{t-1} + β σ²_t-1
```

In equities the leverage effect gives `γ > 0`: negative returns raise variance. The crypto folk
claim is the reverse — rallies raise variance — which in this parametrisation is `γ < 0`.

**Stationarity constraint, derived.** With innovations symmetric about zero,
`E[1{ε<0}] = 1/2`, so the variance process is covariance-stationary iff

```
α + γ/2 + β < 1,     ω > 0,  α ≥ 0,  β ≥ 0,  α + γ ≥ 0
```

The `γ/2` is the probability weight, not a convention; the `α + γ ≥ 0` is required so the
news-impact curve is non-negative on the negative side. These are imposed in estimation and
reported as binding or not, per symbol.

**Pre-committed decision rule.** The leverage effect is declared **inverted in this universe**
iff both: (i) the cross-sectional median `γ̂ < 0`, and (ii) the number of symbols with `γ̂`
significantly negative at the simulation-calibrated threshold exceeds the number significantly
positive by at least 2:1. Otherwise it is declared **not inverted**, or **not resolved** if (i)
and (ii) disagree. All three outcomes are reported with the same prominence. BTCUSDT is excluded
from (i) and (ii) and reported separately per §0.2(b). Reported regardless: the full
cross-sectional distribution of `γ̂`, its dispersion, and the fraction of symbols where the
stationarity constraint binds.

### 4.5 H5 (descriptive, no test) — near-integration and what a vol target means

Reported: the cross-sectional distribution of `α̂ + β̂` from M2; the fraction with
`α̂ + β̂ ≥ 0.99`; the implied variance half-life `ln(0.5)/ln(α̂+β̂)` per symbol.

Accompanied by a derivation, written before the numbers, of what vol targeting means as
`α + β → 1`. The unconditional variance `ω/(1 − α − β)` diverges, so the quantity a vol target
is nominally a fraction *of* ceases to exist. In the IGARCH limit the conditional variance is a
martingale, `E[σ²_{t+k} | F_t] = σ²_t + k ω`, so a target `λ_t = σ_target / σ̂_{t}` is tracking a
process with no mean to revert to: the leverage ratio itself inherits the random walk, and its
long-run distribution is degenerate. The practical consequence — and the reason this connects
to the `σ_eq`-for-sizing failure at PREREG-001 F6d — is that a vol-targeted position size under
near-integrated variance has unbounded variation over long horizons unless it is capped, and
the cap, not the target, is doing the risk control. That statement is committed here before the
`α̂ + β̂` distribution is seen.

---

## 5. Detection limits, computed before data (from the pilot)

Two limits, both from `reports/vol1_power_<date>.md`, produced on the §1.4 pilot before the main
run.

**5.1 Model comparison.** With the block bootstrap at `n_eff ≈ 34` blocks, a two-sided 5% test
detects a mean loss differential of

```
| E[d̄] |  ≥  t*_{0.975} · σ_{d̄,block} / √n_eff  ≈  2.04 · σ_{d̄,block} / 5.83
```

so roughly `0.35 · σ_{d̄,block}`. The pilot supplies `σ_{d̄,block}`; the product is the
**minimum detectable QLIKE differential**, `Δ_min`, and it is written into the power report
before the main run. If `Δ_min` exceeds the differential that would be economically or
scientifically interesting — for orientation, QLIKE differentials between competently specified
variance models are typically O(0.01–0.05) — then we know **before data** that the comparison
can only detect a large difference, and the honest deliverable is a bounded null: "HAR-RV and
GARCH(1,1) differ by less than `Δ_min` in expected QLIKE on this panel at h = 1." That is a
result, it is checkable, and §8 commits to reporting it in those words.

**5.2 GARCH-X δ.** The pilot supplies the median `SE(δ̂)` across pilot symbols and the
simulation-calibrated `t*_δ`. The **minimum detectable δ** is `δ_min = t*_δ · SE(δ̂)`, in units
of variance per standardized unit of |funding|. It is then converted, before data, into the
interpretable quantity: the fraction of median unconditional variance that a one-standard-
deviation funding move would have to explain in order to be detectable,
`δ_min / (ω̂/(1 − α̂ − β̂))`. If that fraction is large — if only implausible effects are
detectable — the study says so before running, and the finding becomes an upper bound on how
much funding can be contributing rather than a claim that it contributes nothing.

Neither limit is allowed to change anything. They are computed so the negative is interpretable,
which is principle 3 of the strategy review's Part V.1 and the reason the SA-1b null was
decisive rather than merely null.

---

## 6. Validation design

### 6.1 Scheme (VOL-PRE-09)

Purged K-fold cross-validation over **dates**, `K = 6` contiguous folds, using
`src/backtest/purged_cv.py`. Folds are date blocks, and a fold contains all symbols on its
dates — never a subset of symbols, because splitting the cross-section would break the
dependence structure the inference in §4.1 depends on. Scoring pools symbol-days within a fold
and then aggregates by date, as §4.1 specifies.

### 6.2 The purge, derived from the feature lookbacks — not asserted

Research rule 4 (`docs/research_rules.md`) sets a standing minimum of 60 days purge either side plus a 5-day embargo.
That is a floor, not a derivation. The derivation:

**Which direction leaks, and why.** Every feature here is strictly trailing, so information
flows forward only. Two distinct leakage channels, with different lengths:

- *Training after the test fold.* A training observation at time `u > fold_end` has features
  built from a window reaching back `L` days. If `u − L < fold_end`, its features contain test-
  fold data. Required purge **after** the fold: `L_max`.
- *Training before the test fold.* A training observation at `u < fold_start` has a target at
  `u + h`. If `u + h ≥ fold_start`, its target contains test-fold returns. Required purge
  **before** the fold: `h = 1` day.

So the strictly necessary purge is asymmetric — `L_max` after, `h` before. The repo already has
this question open: branch `fix/audit-r3-backtest-units-causality` is titled "two-sided CPCV
purge (advisory)".

**What sets `L_max`.** Three candidates:

| Source | Lookback | Note |
|---|---|---|
| HAR monthly term | 22 days | The longest linear feature |
| GBM feature set | ≤ 22 days by construction (VOL-PRE-08) | Capped so it cannot exceed HAR's |
| Recursive models (M2–M4) initialisation | **100 days** | Derived below |

The GARCH conditional variance has geometrically decaying but infinite memory: the weight on a
squared return `k` days back is `α(α+β)^{k-1}`. Rather than treat that as an infinite lookback —
which would make purged CV impossible at 750 observations — the recursion is **re-initialised
inside each training fold** at the fold's unconditional variance, with a burn-in of `B` days
discarded from both estimation and scoring. `B` is then the real lookback, and it is chosen so
the initialisation's residual influence is negligible:

```
(α+β)^B ≤ τ,      τ = 0.005 pre-committed,   α+β capped at 0.95
⇒  B ≥ ln(0.005)/ln(0.95) ≈ 103  →  B = 100 days (VOL-PRE-10)
```

**Pre-committed purge: 100 days either side of every test fold, plus a 5-day embargo either
side.** The symmetric 100 is the conservative choice — the strictly necessary figure is 100
after and 1 before — and it satisfies the standing ≥60 rule with margin. The asymmetric
variant is a registered robustness row (§7.3), reported, deciding nothing.

**The assumption that could fail, and its pre-committed handling.** `B = 100` rests on
`α + β ≤ 0.95` (VOL-PRE-16), and H5 exists precisely to measure whether that holds. If the
cross-sectional 95th percentile of `α̂ + β̂` implies a burn-in longer than 100 days, that is a
**reported finding, not a reason to shorten the purge and not a reason to lengthen it after the
fact**. The pre-committed response: report the fraction of symbols violating the cap, and report
the primary comparison a second time on the compliant subset as a registered robustness row.
Both were registered before data, so neither is a selection.

Note what this design does: the purge's own assumption is one of the study's registered
findings. That is the shape the bridge artefact taught — derive what your construction assumes,
and measure it.

**Budget check, before data.** With ~750 dates, `K = 6` folds of ~125 dates each, and 105 days
purged plus embargoed on each side, each training set loses ~210 days to the purge. Remaining
training data per fold ≈ 750 − 125 − 210 ≈ 415 days. That is thin for GARCH QMLE (which wants
500+) and is stated here as a known limitation rather than discovered as an instability. If a
symbol's training fold has fewer than 300 usable days after purge and burn-in, that
symbol-fold is dropped and counted; if more than 20% of symbol-folds are dropped, the study
reports `K = 6` as infeasible on this range and re-reports at `K = 4`, which is registered here
as the single pre-committed fallback.

### 6.3 Refitting (VOL-PRE-10)

Every model is **refitted from scratch inside every training fold.** No parameter, no scaler,
no residual variance and no recursion state crosses a fold boundary. This is the direct
correction of the W65a GARCH leakage (§0.2a), and it is asserted by a test:
`test_no_cross_fold_parameter_carryover`, which perturbs a test fold's data and asserts every
fitted parameter vector is bit-identical.

---

## 7. The model set — fixed, exactly five (VOL-PRE-06)

No model may be added, removed or substituted after commit. Adding one enters `N_VOL`.

**M1 — HAR-RV** (Corsi 2009), the primary challenger:
`log RV_{t+1} = β₀ + β_d log RV_t^{(1)} + β_w log RV_t^{(5)} + β_m log RV_t^{(22)} + ε`,
OLS per symbol per fold, where `RV^{(k)}` is the k-day mean of RV. Jensen correction per §2.4.

**M2 — GARCH(1,1)-t**, the benchmark: QMLE on daily log returns, Student-t innovations, `arch`
library, constraints `ω > 0, α ≥ 0, β ≥ 0, α + β < 1` per the model contract (`docs/research_rules.md` rule 6).

**M3 — GJR-GARCH(1,1,1)-t**: §4.4, with the `α + γ/2 + β < 1` constraint imposed.

**M4 — GARCH-X**: M2 plus `δ x_{t-1}`, the single regressor of §4.3.

**M5 — Gradient-boosted RV model**: `HistGradientBoostingRegressor`, squared error on
`log RV_{t+1}`, Jensen correction per §2.4. **Hyperparameters fixed by pre-registration, not
tuned** (VOL-PRE-07): `max_iter=300, learning_rate=0.05, max_depth=3, min_samples_leaf=200,
l2_regularization=1.0, random_state=20260921`, early stopping **off**. There is no hyperparameter
search. If one is ever run, each configuration is a trial and enters `N_VOL` — which is the whole
reason the values are frozen here.

**M5 feature list, registered exactly (VOL-PRE-08)** — twelve features, all trailing, all with
lookback ≤ 22 days:

1. `log RV^{(1)}` 2. `log RV^{(5)}` 3. `log RV^{(22)}`
4. `log RQ^{(1)}` — realised quarticity, `(M/3)Σ r⁴`, a jump/noise proxy
5. `RS⁻^{(1)}` and 6. `RS⁺^{(1)}` — realised semivariances from negative and positive intraday
   returns; this is how the H4 asymmetry question enters the learner
7. `r_t` (daily return) 8. `|r_t|`
9. Parkinson range estimator from the day's 1h highs and lows
10. `x_t` — the standardized |daily funding| of §4.3
11. `mean_22(x)`
12. **Universe median `log RV^{(1)}`** across included symbols at *t* — the common volatility
    factor, motivated by the established one-factor structure (III.3). Trailing, no lookahead;
    its cross-sectional dependence is exactly what the date-block bootstrap handles.

### 7.1 Tests required (`tests/test_vol1_*.py`)

| Test | Criterion |
|---|---|
| `test_rv_recovers_known_iv` | On simulated intraday paths with known constant σ², median RV within 2% of truth and the relative sd within 10% of `√(2/24)` |
| `test_no_lookahead_features` | Shifting all data after *t* changes the target and leaves every feature at *t* bit-identical, for every *t* |
| `test_purge_zero_overlap` | No training index's feature window or target window intersects any test fold, at the registered purge and embargo |
| `test_no_cross_fold_parameter_carryover` | §6.3 |
| `test_qlike_minimised_at_truth` | On a synthetic proxy with `E[RV\|F] = IV`, empirical QLIKE over a grid of `h` is minimised at `h = IV` within grid resolution; the same test on MAE-on-variance **fails**, demonstrating non-robustness |
| `test_jensen_correction_applied` | A log-normal forecast with known `s²` scores strictly better with the correction than without |
| `test_gjr_stationarity_enforced` | Fits violating `α + γ/2 + β < 1` are rejected, not silently returned |
| `test_block_bootstrap_size` | On i.i.d. null differentials with a planted cross-sectional factor, the bootstrap's rejection rate at nominal 5% is within [0.03, 0.08]; the naive pooled t-test on the same data over-rejects, demonstrating why §4.1 is specified as it is |
| `test_delta_null_calibration_offsets` | Every block-shift offset clears `L_max` in both directions |
| `test_funding_daily_aggregation_no_8h_assumption` | On a synthetic symbol with a 4h→8h→1h interval migration, the daily funding sum matches a hand-computed value |

### 7.2 Deliverables

`src/stats/realized.py` (RV, RQ, semivariance, Parkinson), `src/models/har.py`,
`src/models/garch.py` extensions for GJR and the X regressor, `src/research/vol1_pipeline.py`,
`src/research/vol1_inference.py` (block bootstrap, DM, GW, CW, simulation nulls),
`scripts/vol1_power.py` (pilot, run first), `scripts/vol1_main.py`,
`reports/vol1_power_<date>.md`, `reports/vol1_volatility_chapter_<date>.md`,
`reports/fig_vol1_*.png`, per-symbol parameter and loss CSVs. README results-table rows on the
H1/H2/H3 verdicts and the H4/H5 characterisations.

### 7.3 Registered robustness rows — reported, deciding nothing

Asymmetric purge (100 after / 1 before); the `α+β ≤ 0.95` compliant subset; signed funding in
place of |funding|; premium index in place of funding; `K = 4` if §6.2's feasibility check
fires; h = 5 and h = 22. Each is registered here, before data. None may be used to select a
model or to alter a verdict. Any of them used to decide enters `N_VOL`.

---

## 8. Decision rule — what gets written down, under each outcome

Fixed before data. The sentence skeletons are committed so a reader can verify the conclusion
was not authored after the numbers.

**H1, if the bootstrap CI on the QLIKE differential excludes zero:**
> On 586 Binance USDⓈ-M perpetuals over [range], with realised variance from 24 hourly returns
> per day and no overnight gap, [winner] forecasts next-day variance with lower expected QLIKE
> than [loser] by Δ = [value], bootstrap 95% CI [lo, hi] over [n_eff] date blocks, purged CV
> with a 100-day purge derived from the recursive models' burn-in. MSE agrees / disagrees as
> follows.

**H1, if it includes zero:**
> The minimum detectable QLIKE differential for this design, computed before data on a sealed
> 30-symbol pilot, was Δ_min = [value]. The observed differential was [value], inside that
> limit. HAR-RV and GARCH(1,1) are not distinguishable at h = 1 on this panel at the
> economically relevant scale; the comparison bounds their difference at Δ_min, which is a
> narrower statement than the equity literature's ranking and is checkable from committed data.

**H2:** the same two skeletons, substituting M5 and M1. A GBM that does not beat HAR on
registered features with frozen hyperparameters is a finding about how much structure daily RV
has, not a failure of the study.

**H3, if `|t_δ̂| > t*_δ` under both calibrations and GW agrees:**
> The magnitude of daily funding carries variance information beyond the GARCH(1,1) recursion:
> δ̂ = [value], t = [value] against a simulation-calibrated threshold of [value], equivalent to
> [pct]% of median unconditional variance per standard deviation of |funding|.

**H3, otherwise:**
> Funding magnitude carries no variance information beyond the GARCH recursion larger than
> δ_min = [value], the detection limit computed before data, equivalent to [pct]% of median
> unconditional variance. This is an upper bound on funding's contribution, not a demonstration
> of zero.

**H4 and H5** report their distributions and the pre-committed verdict of §4.4, with BTCUSDT
separated, under all three possible outcomes.

**Reporting schedule (VOL-PRE-18), pre-committed.** H1, H2, H4 and H5 are
reported in the v1.0 release. H3 is reported in v1.0 if its calibration and
fit are complete by the release freeze (2026-12-19); otherwise it is reported
in a v1.0.x release using the same sentence skeletons. When a result is
reported changes no threshold, statistic or decision rule, and H3 is reported
under every outcome.

**Committed in advance:** no verdict is softened, no limitation is moved off the front of the
report, and no reported-only variant is promoted to a result because it looked stronger. The
`s^raw` episode is the precedent — it beat the primary signal at every horizon in SA-1b and was
reported as a variant and not selected.

---

## 9. Registry and multiplicity — what enters `N`, and what does not

**`N_SA` stays 1.** PREREG-003 is not a trading configuration. It produces no position, no
threshold, no sizing rule, and passes no economic gate; there is no configuration in it that
could have been selected on for deployment, which is de Prado's criterion as
`reports/trial_registry.md` states it. Writing this study's models into `N_SA` would misstate
the stat-arb deflation count; the one evaluated stat-arb configuration remains the
Avellaneda–Lee s-score under SA-PRE-08, verdict KILL.

**A separate counter, `N_VOL`, opens at 5** — the five registered models of §7, fixed at commit
before any result exists.

**Enters `N_VOL`:** any model added to or substituted into the set; any GBM hyperparameter
varied; any feature added to or removed from the twelve; any alternative RV estimator; any
alternative purge, fold count, embargo or block length used to decide; any secondary horizon
used to decide; MSE used to decide in place of QLIKE; any robustness row of §7.3 used to select
or to alter a verdict.

**Does not enter `N_VOL`:** MSE reported alongside QLIKE; the H4/H5 descriptive distributions,
which select nothing; the §7.3 robustness rows as reported; the pilot, which is excluded from
every reported quantity; the D1–D3 prerequisite checks; figures and documentation.

**The two counters never sum.** `N_SA` deflates Sharpe ratios of trading configurations;
`N_VOL` counts the model-selection freedom of a forecasting study with no Sharpe. A future
strategy that sizes on a PREREG-003 variance forecast inherits the `N_VOL` rows for the forecast
it chose — at their registration date, never retroactively removed, the same rule that governs
T-08 — **plus** its own `N_SA` rows. That inheritance is the reason this section is written
before the study runs rather than after a strategy wants to use its output.

**Registry rows to append before results (VOL-PRE-01 … 18):**

| Row | Degree of freedom | Pre-committed value | Enters `N_VOL` if |
|---|---|---|---|
| VOL-PRE-01 | RV estimator | Σ of 24 squared 1h log returns, complete days only, no noise correction | any alternative estimator is used to decide |
| VOL-PRE-02 | Universe rule | ≥ 750 complete daily RV obs, ≥ 180 days listed, delisted included as-of | any threshold varied |
| VOL-PRE-03 | Horizon | h = 1 primary; 5, 22 reported never selected | a secondary horizon decides anything |
| VOL-PRE-04 | Log spec + Jensen correction | `exp(μ̂ + s²/2)`, in-fold `s²` | the correction is dropped or altered |
| VOL-PRE-05 | Loss | QLIKE primary, MSE reported | MSE decides |
| VOL-PRE-06 | Model set | exactly M1–M5 | any addition or substitution |
| VOL-PRE-07 | GBM hyperparameters | the exact values in §7 | any value varied |
| VOL-PRE-08 | GBM feature set | the exact twelve in §7 | any feature added or removed |
| VOL-PRE-09 | CV scheme | purged K-fold over dates, K = 6, purge 100 d, embargo 5 d, both sides; K = 4 the single registered fallback | any other geometry decides |
| VOL-PRE-10 | Burn-in and refit policy | B = 100 d from `(0.95)^B ≤ 0.005`; per-fold refit, no carryover | B varied, or state carried across folds |
| VOL-PRE-11 | GARCH-X regressor | standardized \|daily cumulative funding\|; signed funding and premium index as robustness | a robustness regressor decides |
| VOL-PRE-12 | Innovation distribution | Student-t for M2–M4 | Normal or skew-t used to decide |
| VOL-PRE-13 | Inference | date-block circular bootstrap, L_b = 22, B = 10,000, seed 20260921; NW lag 33 cross-check; GW + CW for the nested pair | any alternative decides |
| VOL-PRE-14 | Pilot subset | every 20th included symbol by name, first 30; sealed, excluded from all results | a pilot number is reported as a result |
| VOL-PRE-15 | H4 inversion rule | median γ̂ < 0 **and** significant-negative : significant-positive ≥ 2:1; BTCUSDT separated | the rule is restated after seeing γ̂ |
| VOL-PRE-16 | α+β cap for the burn-in derivation | 0.95, with the violating fraction reported and a compliant-subset robustness row | the cap is changed after seeing α̂+β̂ |
| VOL-PRE-17 | H3 null-calibration compute budget | 24 CPU-hour trigger; sealed 100-symbol non-pilot subset, seed 20260921, if triggered | the trigger, subset size or seed is changed after the pilot |
| VOL-PRE-18 | Reporting schedule | H1, H2, H4, H5 at v1.0; H3 at v1.0 or v1.0.x, always reported | H3 is withheld, delayed or reworded because of its result |

---

## 10. What this study cannot establish

It cannot establish that funding carries no variance information — only that none larger than
`δ_min` is detectable on this panel at h = 1 with this regressor. It cannot establish an
absolute forecast-accuracy level, because `RV` at M = 24 carries ~29% relative measurement error
and the errors-in-variables ceiling binds. It says nothing about intraday variance dynamics,
about jumps (no jump-robust estimator is registered), about the variance of the *residual*
returns the stat-arb workstream used, or about whether any of these forecasts would improve a
strategy — no strategy exists, and sizing on a variance forecast is a separate pre-registration
with its own `N`. It cannot establish that the GJR sign generalises beyond Binance USDⓈ-M
perpetuals over this three-year range, which spans one broad regime.

The `α+β ≤ 0.95` assumption underlying the purge is measured by H5 rather than assumed away,
and the honest statement of its failure mode is in §6.2.
