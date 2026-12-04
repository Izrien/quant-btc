# Research rules

These rules govern every piece of code in this repo that generates a signal,
estimates a model or evaluates a result. They were written before the results
they protect, and they are not relaxed after a result comes in.

## Non-negotiable rules

1. **Never bypass the trial registry.** Every configuration evaluated
   (threshold set, window length, universe variant, factor count) is appended
   to `reports/trial_registry.md` before results are reported. A loop over
   parameter values is one trial per iteration, and every one is logged. The
   deflated Sharpe ratio needs an auditable trial
   count N; a result without a registry entry is contamination, not a result.
   DSR ≤ 0 means no standalone statistical credibility, and the report says so.
2. **Never alter a kill gate.** A kill gate's failure criteria are written before any
   results exist (for example, kill if PBO > 0.5). A failed gate is reported
   as a failure. It is not relaxed, not called too strict, and not softened with
   a qualifier.
3. **Costs are structural, not post-hoc.** The cost model
   (flat, linear and square-root impact) is part of the
   backtest engine, not a subtraction applied to its output. Costs live in
   return space (x bps = x·1e-4). A signal at bar close t is applied to the
   close[t] → close[t+1] return (`shift(1)`; crypto trades 24/7, so
   close[t] = open[t+1]). Latency and slippage are an explicit cost term,
   reported separately from fees and funding. Funding accrues at the real 8 h
   boundaries (00:00, 08:00, 16:00 UTC). Zero-cost and full-cost results are
   always reported side by side, with the break-even cost in bps. The 10 bps
   budget applies to a 2-fill directional round trip; a market-neutral round
   trip is 4 fills, with its own derived budget.
4. **No look-ahead, anywhere.** No value at time t may use data after t.
   Features and fits use trailing windows only. Validation is walk-forward plus
   de Prado's purged cross-validation, with a
   purge of at least 60 days on each side of every test fold and a 5-day
   embargo. Time series are never shuffled. Universe filters are evaluated as
   of each date and include delisted symbols, because survivorship bias is
   silent and fatal.
5. **Negative results ship.** A null result, correctly obtained, is a
   deliverable. It goes into the README results table. A branch is never
   dropped quietly because its numbers were poor.
6. **Model contract.** Models expose uniform `fit` / `predict` / `params`.
   GARCH carries ω, α, β > 0 and α + β < 1 (covariance stationarity), unless a
   committed pre-registration states otherwise.

## Before writing code

- A committed document under `docs/prereg/` must exist for the hypothesis being
  implemented. If it does not, stop. Implementing before pre-registering is how
  an acceptance criterion drifts toward whatever the code produces.
- Cite the relevant pre-registration or roadmap section in the module
  docstring.
- A decision the committed spec does not cover is stopped and raised, not
  defaulted. A default chosen silently is an unlogged researcher degree of
  freedom.

## Researcher degrees of freedom

Each of these is logged in `reports/trial_registry.md` as a distinct trial:

- entry and exit threshold values;
- estimation window lengths (factor, OU and volatility windows);
- the factor count, when it overrides the Marchenko–Pastur rule;
- half-life admissibility bounds;
- universe membership rules;
- the shrinkage target;
- rebalance frequency.

A sweep over 20 values is 20 trials, not one.

## Forbidden patterns

```python
# FORBIDDEN: a full-sample statistic leaks into a per-row feature
df["z"] = (df["x"] - df["x"].mean()) / df["x"].std()

# CORRECT: trailing window only
roll = df["x"].rolling(window, min_periods=window)
df["z"] = (df["x"] - roll.mean()) / roll.std()
```

```python
# FORBIDDEN: fill at the bar whose close generated the signal
ret = signal * df["close"].pct_change()

# CORRECT: signal at close, fill at the next open
ret = signal.shift(1) * (df["open"].shift(-1) / df["open"] - 1)
```

```python
# FORBIDDEN: explicit inverse, ill-conditioned
w = w_raw - B @ np.linalg.inv(B.T @ B) @ B.T @ w_raw

# CORRECT: least squares
coef, *_ = scipy.linalg.lstsq(B, w_raw)
w = w_raw - B @ coef
```

Also forbidden:

- sorting or ranking across the full sample before a walk-forward split;
- `fillna(method="bfill")` on any price or return series;
- reusing a test fold after seeing its result;
- reporting a Sharpe ratio without its DSR and trial count.

## Reporting

A performance figure is never reported without, in the same output:

- the trial count N from the registry;
- the deflated Sharpe ratio and its p-value;
- zero-cost and full-cost results;
- the out-of-sample window dates.

Every reported number comes from a committed, seeded script. New strategy
configurations are pre-registered (config committed) before any backtest runs.

## Numerical practice

- Never invert a matrix explicitly; use `scipy.linalg.lstsq`, `solve` or QR.
- Covariance estimation uses Ledoit–Wolf shrinkage; the sample covariance is
  ill-conditioned at the N/T ratios used here.
- Seed every stochastic process; simulation tests must be reproducible.
- Prefer `float64` and never downcast silently.

## Tests

- Statistical code that only passes on real data is untested. Every estimator
  gets a seeded synthetic-data test in which the true parameter is known, for
  example: simulate an OU process with known (θ, μ, σ) and assert recovery
  within its confidence interval; white noise gives no factor above λ₊; a
  round trip computed by hand.
- A bug fix is test-first: the failing test is committed before the fix, and
  the red run fails for the defect's reason.
- Test objects are real dataclasses, never attribute-permissive mocks.
- No network in unit tests: fixtures live under `tests/fixtures/`, and real
  API or archive calls are marked `network` and deselected by default.

## Engineering

- CI gates stay blocking: no `continue-on-error`, no blanket ignores, no
  deleted lint rules. A per-line ignore carries a comment naming its reason.
- Feature branches off `develop`, conventional commits, merges through pull
  requests, no history rewrites on shared branches.
- Docs tell the truth: no comment or docstring claims behaviour the code does
  not have. When code and docs disagree, check which is right before editing
  either.
- Credential values never appear in a commit, a diff, a log or any output;
  only variable names do.
