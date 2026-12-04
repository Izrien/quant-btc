# PREREG-003 — HAR-RV vs GARCH(1,1)-t on BTCUSDT: pre-registration

**ID:** PREREG-003 · **Phase:** VOL-1 (v1.0) · **Status:** committed before any model in this
document is fitted and before any loss is computed on its data; binding from the commit that
merges it into `develop`. After that, any change is a dated amendment, and an amendment that
could change the decision enters `N_VOL`.
**Depends on:** PREREG-000 (data layer). **Narrowed from:** the 2026-10-10 panel draft, kept
as PREREG-003b (`docs/prereg/003b_vol_panel_deferred.md`, deferred).
**Registry:** `N_SA` unchanged at 1. Opens `N_VOL = 2` (§8).

One series, two models, one test. Every choice that could move the result is fixed below.

## 1. Data

- **Series:** Binance USDⓈ-M perpetual BTCUSDT, 1-hour klines, from the PREREG-000 store
  `data/perp/um/BTCUSDT/1h.parquet` (`scripts/backfill_sa1.py`;
  `reports/sa1_backfill_2026-09-12.md`), range `[2023-09-12 00:00, 2026-09-12 00:00)` UTC.
  No other data enters.
- **Returns.** `C_{t,j}` is the close of hourly bar *j* = 0…23 of UTC day *t*, and
  `r_{t,j} = ln(C_{t,j} / C_{t,j−1})` with `C_{t,−1} = C_{t−1,23}`.
- **Complete day.** Day *t* is complete iff all 25 closes `C_{t−1,23}, C_{t,0}, …, C_{t,23}`
  exist. Incomplete days are never interpolated; their count is reported.

## 2. Target and daily return

- **Realized variance (VOL-PRE-02):** `RV_t = Σ_{j=0}^{23} r_{t,j}²` on complete days. No noise
  correction and no subsampling. A complete day with `RV_t = 0` counts as incomplete, because
  `ln RV` and QLIKE are undefined there.
- **Horizon (VOL-PRE-03):** one day. At origin *t* (end of day *t*) each model forecasts
  `RV_{t+1}`.
- **Daily return for GARCH:** `r_t = Σ_j r_{t,j} = ln(C_{t,23} / C_{t−1,23})`. A 24/7 market has
  no overnight gap, so `r_t` and `RV_t` cover the same 24 hours.
- **Proxy noise.** At 24 intraday returns, `sd(RV_t) / IV_t ≈ √(2/24) ≈ 0.29`. The comparison
  is therefore relative; no absolute accuracy claim is made.

## 3. Models (exactly two; VOL-PRE-12)

**M1 — log-HAR-RV (VOL-PRE-04).**

```
ln RV_{t+1} = β₀ + β_d ln RV_t + β_w ln RV_t^{(7)} + β_m ln RV_t^{(30)} + ε_{t+1},
RV_t^{(k)} = (1/k) Σ_{i=0}^{k−1} RV_{t−i}
```

- The 7- and 30-day windows are calendar weeks and months, because the market trades every
  day; the equity-style 5/22 version is a robustness row (§7).
- Fitted by ordinary least squares through `lstsq`, on every training pair whose 30 feature
  days and target day are complete.
- Forecast: `ĥ¹_{t+1} = exp(μ̂_{t+1} + s²/2)`, with `s² = SSR / (n − 4)` from the same fit.
  QLIKE is minimised in expectation at the conditional mean (§5), and under log-normal errors
  that mean is `exp(μ + σ²/2)`. Without the correction, `exp(μ̂)` forecasts the median and
  would bias the test against HAR.

**M2 — GARCH(1,1) with Student-t innovations (VOL-PRE-05).**

```
r_t = σ_t z_t,   z_t ~ standardized t(ν),   σ²_t = ω + α r²_{t−1} + β σ²_{t−1}
```

- Zero mean. Estimated by QMLE with `arch`, using the conventions of `src/models/garch.py`.
- Constraints as `arch` imposes them: ω > 0, α ≥ 0, β ≥ 0, α + β ≤ 1, ν ∈ [2.05, 500].
- **Boundary fits** (α̂ + β̂ ≥ 1 − 10⁻⁶) are kept and counted. The one-step recursion is
  defined at α + β = 1, and dropping them would remove exactly the cases where GARCH is
  likely worst. This document is the exception that `docs/research_rules.md` rule 6 allows.
- **Initial variance (VOL-PRE-06).** At the start of every contiguous run of daily returns,
  `σ²₀` is the mean of `r²` over its first B = 104 days, and those days are excluded from the
  likelihood and from scoring.
  - The initial value enters `σ²_n` with weight exactly `βⁿ`; B = 104 satisfies
    `0.95^B ≤ 0.005`.
  - The rule is defined for every θ, including α + β = 1, and uses only days before the first
    forecast it affects.
  - An incomplete day ends a run; the recursion restarts with its own burn-in.
- **Forecast:** `ĥ²_{t+1} = σ²_{t+1|t}`. It comes from the recursion run with the block's
  frozen θ̂ from the start of the run through day *t*, so the state carries forward and the
  parameters do not change inside a test block.

> *Amended 2026-10-21:* how this likelihood is maximised is fixed by
> [Amendment A1](#amendment-a1--m2s-likelihood-is-maximised-from-49-pre-registered-starts-2026-10-21).

## 4. Validation: expanding walk-forward (VOL-PRE-07)

- **Test period and blocks.**
  - The first scored target day is 2024-09-11, which is 365 days after the data start.
  - Test blocks are 91 days long; the eighth and last runs to 2026-09-11.
  - Expected scored days: T ≈ 731, before incomplete days are removed.
- **Refit per block.** At each block start `s_k`, both models are refit on all complete data
  before `s_k` and then frozen for the block. For M1 that means pairs whose target day is
  before `s_k`; for M2, daily returns before `s_k`.
- **Paired sample (VOL-PRE-10).** A day is scored only if both forecasts exist and `RV_{t+1}`
  is complete. A failed fit (no convergence, or non-finite parameters) drops its whole block
  for both models, and the count is reported.
- **No purge or embargo.** With a one-day horizon, every training target precedes the first
  test target, and features at origin *t* use data up to *t* only. The 60-day purge in
  research rule 4 belongs to two-sided purged CV, which this design does not use.

## 5. Loss and test: H1 (VOL-PRE-08, VOL-PRE-09)

**QLIKE.** `L(RV, h) = RV/h − ln(RV/h) − 1 ≥ 0`, with equality iff h = RV.
- `∂E[L | F_t]/∂h = −E[RV | F_t]/h² + 1/h = 0` gives `h* = E[RV | F_t]`, so the loss rewards
  the conditional mean.
- It stays consistent for ranking forecasts when RV is a noisy but unbiased proxy (Patton,
  2011).
- It depends on RV and h only through RV/h, so crisis days do not dominate the differential.

**H1.**
- `d_t = L(RV_t, ĥ¹_t) − L(RV_t, ĥ²_t)` over the T scored days; d̄ < 0 favours HAR.
- H0: `E[d_t] = 0`, tested two-sided at α = 0.05.
- Statistic: `DM = d̄ / √(Ω̂/T)`, compared with N(0, 1). `Ω̂` is the Newey–West (Bartlett)
  long-run variance with lag L = 30, the longest feature lookback: QLIKE differentials inherit
  volatility clustering, and a short lag would understate Ω and over-reject.
- M1 and M2 are not nested, so DM applies under H0.
- The implementation passes a size test on simulated equal-accuracy differentials with AR(1)
  dependence before it touches these data.

**Cross-check, which decides nothing:** a circular moving-block bootstrap of `d_t`, block
length 30, 10,000 replications, seed 20261021.

**Detection limit:** `Δ_min = 2.8 · √(Ω̂/T)` (80 % power at 5 %, two-sided: 1.96 + 0.84),
reported with the result under every outcome.

## 6. Decision wording (fixed now)

- **Rejects, d̄ < 0:** "On the BTCUSDT perpetual from [first] to [last] scored day, HAR-RV
  forecasts next-day realized variance with lower QLIKE loss than GARCH(1,1)-t: mean
  differential [d̄], DM = [x], p = [p], T = [n] days."
- **Rejects, d̄ > 0:** the same sentence, with the models swapped.
- **Does not reject:** "HAR-RV and GARCH(1,1)-t are not distinguishable by QLIKE at the 5 %
  level on the BTCUSDT perpetual over [period] (mean differential [d̄], DM = [x], p = [p]).
  The design could detect a mean differential of [Δ_min] with 80 % power."
- **Under every outcome:** v1.0's `/forecast` serves both models side by side, unranked. One
  series supports no claim about other assets or periods.

## 7. Reported alongside (decides nothing)

- mean QLIKE and MSE for each model;
- DM per test block;
- `VR = mean(RV) / mean(r²)` over the test period, because GARCH forecasts `E[r²]` and is scored
  against RV;
- α̂ + β̂ and ν̂ per block;
- counts of incomplete days, boundary fits and failed fits;
- log-HAR with 1/5/22-day windows, scored the same way (robustness row).

Using any of these to decide anything enters `N_VOL`.

## 8. Registry and multiplicity

- **`N_SA` stays 1.** Nothing here is a trading configuration.
- **`N_VOL` opens at 2**, for the two models fixed above. Each of the following enters
  `N_VOL`:
  - a model added or substituted;
  - any change to the RV definition, the HAR windows, B or the `σ²₀` rule;
  - any change to the walk-forward geometry, the loss, the test, the lag or α;
  - a robustness row used to decide.
- **PREREG-003b,** if ever revived, adds its models to the same counter.
- **Rows VOL-PRE-01 … 12** are appended to `reports/trial_registry.md` in the same commit as
  this document.

## 9. What this study cannot establish

- **No generalisation:** one asset over one two-year test period says nothing about other
  assets or regimes.
- **A noisy target:** hourly-sampled RV carries about 29 % relative noise.
- **No equivalence claim:** a non-rejection bounds the difference at `Δ_min`; it does not
  show the two models are equal.

## Amendment A1 — M2's likelihood is maximised from 49 pre-registered starts (2026-10-21)

**Status.** Committed before any model in this document is fitted and before any loss is
computed on its data. It replaces the 2026-10-21 clarification under §3 M2, which said the
likelihood was maximised from `arch`'s own fit alone. The estimator, the QMLE of §3 M2, is
unchanged; this fixes how its maximiser is computed. `N_VOL` stays 2.

**Why.** `arch` runs the variance recursion only over the sample it fits, so it cannot run the
recursion through the burn-in while excluding those days from the likelihood (§3, VOL-PRE-06);
the likelihood is therefore maximised with scipy SLSQP. Reviews of the estimator PR (#94), on
synthetic data only, found that a single SLSQP run does not reliably reach the maximum:

- on the mean negative log-likelihood, SLSQP's default `ftol = 1e-6` stopped early from a poor
  start (ν̂ = 8.0 against 5.9, about 3.4 SE) while reporting success;
- at block sizes the likelihood has several local maxima, and the start decides which one is
  found. In a BTC-like simulation with n_lik = 533, the start from `arch`'s fit ended at the
  corner α = 0, β = 1, 0.88 log-likelihood units below an interior maximum. In the
  statistical review's 30 simulated walk-forwards shaped like §4, the 5 % DM decision
  flipped in 2.

**Ruling (owner, verbatim).**

> To maximize M2, the optimizer runs from 49 pre-registered starting points to find the highest peak. The rules that generate these starting points are fixed completely in advance, which prevents any selective manipulation. It is worth noting that the actual starting values do interact with the data—for instance, ω is set using the variance of the training window, and one of the starts is based on the arch library's own fit to that window. However, because the rule itself is locked in before any model fitting takes place, the generation process cannot be tuned to the result.
>
> We keep N_VOL fixed at 2 to reflect the two models fixed in this pre-registration (HAR and GARCH). This protects against selection bias and multiple-testing bias, giving readers a clear picture of the risk that a "winning" configuration might just be a stroke of luck from trying too many combinations. This specific amendment doesn't increase N_VOL because it was established before any models were fitted or any real-data losses were computed. It doesn't add any new models; it simply ensures the computed value actually achieves the maximizer we defined back in §3. Future amendments that could change the decision made after the data has been touched, however, would alter the decision-making process and require N_VOL to go up.

**Procedure** (`src/models/garch_t.py`, `fit_garch_t`).

- **Objective (unchanged).** `Σ_runs Σ_{n≥B} ℓ_n(θ)`, with the recursion run through each
  burn-in (§3, VOL-PRE-06), on returns ×100, minimised as the mean negative log-likelihood
  over the likelihood days. `ℓ_n` is `arch`'s standardized Student-t log density. The bounds
  and the constraint are `arch`'s for GARCH(1,1)-t: ω ∈ [10⁻⁸ v, 10 v], α, β ∈ [0, 1],
  α + β ≤ 1, ν ∈ [2.05, 500], where `v` is the mean `r²` over the likelihood days.
- **Starts, in this order (49):**
  1. `arch`'s own fit of the longest run's post-burn-in returns, with `backcast = σ²₀` of that
     run (the earliest run among equally long ones). It is skipped if `arch` raises or
     returns non-finite parameters, leaving 48 starts.
  2. The grid α ∈ {0.02, 0.05, 0.10, 0.20} × α + β ∈ {0.80, 0.90, 0.95, 0.99} ×
     ν ∈ {4, 8, 20}, in lexicographic order (α slowest, ν fastest), with
     β = (α + β) − α and ω = v·(1 − α − β).

  Each start is clipped to the bounds, as SLSQP itself does. There is no separate fallback
  start; the grid covers it.
- **Optimiser.** From every start, `scipy.optimize.minimize(method="SLSQP")` with
  `ftol = 1e-10` and `maxiter = 1000`.
- **Selection.** The estimate is the highest log-likelihood among the starts that succeed:
  scipy reports success, and the parameters and the objective are finite. A tie goes to the
  earlier start.
- **Convergence.** `converged` means at least one start succeeded. A fit with no successful
  start is a failed fit under §4 and drops its block for both models. Its reported parameters
  are those of the best finite attempt.
- **Reported with every fit.** `n_starts` (49, or 48 without `arch`'s start), `n_starts_ok`
  (starts that succeeded), and `loglik_spread` (best minus worst log-likelihood over the
  starts that succeeded).
- **Tests** (`tests/test_garch_t.py`):
  - on the review's hard case, the fit reaches the best log-likelihood of a denser
    108-start reference within 10⁻⁶·n_lik, while `arch`'s start alone falls short;
  - an optimiser that never moves fails that check;
  - from the old fallback start (0.05·v, 0.05, 0.90, 8) alone, the fit reaches ν̂ within 0.05
    of the 49-start optimum;
  - the starts, their order and the SLSQP options are pinned, as is the selection rule
    (ties, failed starts, no success).

**Registry.** VOL-PRE-05 names this procedure. No row is added, and `N_VOL` stays 2.
