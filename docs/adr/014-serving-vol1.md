# ADR 014: Serve both PREREG-003 models from `/forecast`

**Status:** Accepted (2026-10-22)
**Date:** 2026-10-23
**Deciders:** Izrien (project lead)
**Supersedes:** -
**Superseded by:** -

## Context

PREREG-003 §6 fixes what v1.0 serves under every outcome: both models, side by
side, unranked. The service skeleton's `/forecast` answered 501, and the one
pre-registered run is on record (`N_VOL = 2`). Four
constraints shape the serving design:

- The image must not hold the research stack. pandas, scipy, arch and
  statsmodels are large, and the image would then be able to fit, which a
  forecasting service has no reason to do.
- The research functions produced the recorded result at a reviewed commit, so
  they are not edited to suit serving.
- MLflow is the project's tracking and registry tool (v1.0 scope). The owner has
  no local Docker, so it cannot depend on a server.
- A served forecast must be point-in-time correct (research rule 4).

## Decision

### 1. The served fits

- **One fit of each model** at cutoff 2026-09-12, with all study data and the
  merged estimators: `fit_har(daily, date(2026, 9, 12))` and
  `fit_garch_t(daily, date(2026, 9, 12))` (Amendment A1). The as-of date is
  2026-09-11, the last day the fits use. `scripts/vol1_serving_fit.py` runs the
  fits once, with the PREREG-003 run's refusals.
- **No trial-registry row, and `N_VOL` stays 2.** No loss is computed on the
  served fit, or in the check that reproduces the recorded block-8 forecasts.
  Nothing is evaluated, so research rule 1 does not apply.
- **A fit that §4 drops is not served.** This is `fit_block`'s rule: a
  `ValueError` or `LinAlgError`, a HAR fit with non-finite parameters, or a
  GARCH fit with `converged = False`. A boundary fit (α̂ + β̂ ≥ 1 − 10⁻⁶) is
  served and flagged, because §3 keeps such fits.
- **No retraining in v1.0.** The served parameters stay at as-of 2026-09-11. A
  refit is a new issue and a new registry version.

### 2. The registry and the artifact

- **Local MLflow store.** A SQLite store (`<store-root>/mlflow.db`) with
  artifacts in `<store-root>/mlartifacts/`, used through an explicit
  `MlflowClient`; no server.
  - The store root is a directory outside every checkout.
    A store inside a worktree would go when the worktree goes. A store in the
    main checkout would make `develop`'s tree unclean until `.gitignore` gains
    its entries, which this PR adds.
  - `--store-root` is required and has no default, so the only copy of the
    registry cannot land in a checkout by omission.
- **What the run records.** One run logs:
  - the configuration as params (cutoff, as-of, windows, `B`);
  - the estimates as metrics (HAR β, s², `n_obs`; GARCH ω, α, β, ν,
    persistence, `boundary`, `n_lik`, `n_starts_ok`, `loglik_spread`);
  - the provenance as tags (git SHA, the parquet's file and content hashes,
    package versions);
  - each model's parameters as a `params.json` artifact.

  `vol1-log-har-rv` and `vol1-garch-1-1-t` are registered from that run as
  version 1.
- **No pyfunc flavour and no pickle.** The image never loads an MLflow model.
  A pickled model would tie the artifact to the environment that trained it,
  pandas and arch included.
- **The export.** The script rebuilds the artifact from what the registry
  holds: versions, `params.json` and run tags. That must equal what it
  validated before logging. It then writes `src/api/artifacts/vol1_models.json`
  with exclusive create, and that file is committed.
  - Both the writer and the service validate through one schema,
    `src.api.artifact.ServedModels`. The script validates **before any MLflow
    write**, so a fit the service would refuse never reaches the registry.
- **The image never calls MLflow.** It reads the committed JSON at start-up and
  refuses to start if the file is missing or invalid. `QUANT_BTC_VOL1_MODELS`
  overrides the path, which CI uses for a synthetic artifact until gate 2.
- **Dependency cost.** The `mlflow` extra pins `mlflow==3.16.1` (3.18.0 since
  2026-12-04, moved for its known advisories; `docs/dependency_lock.md`). Against
  `requirements.lock` it resolves with no version moves and 41 new packages
  (SQLAlchemy and Alembic for the store; the rest serve MLflow's UI and remote
  backends). They reach the lock and CI's quality job, never the image. MLflow's
  telemetry is off wherever it runs (`MLFLOW_DISABLE_TELEMETRY`, `DO_NOT_TRACK`).
- **Durability.** The store outside the checkout is the only copy of the
  registry. It is local and not backed up. The durable record of what is served
  is the committed `vol1_models.json` and the committed attempt record
  `reports/vol1_serving_fit_<date>.attempt.json`. The JSON holds the
  registered names and versions, the run ID, the git SHA, the data hashes and
  every parameter. Losing the store loses the MLflow UI view, not the record.
- **Reruns.** A tagged rerun (`--tag rerun-<n> --reason …`) cannot pass
  "output exists" while `vol1_models.json` is committed. It first removes the
  file in a reviewed commit. The registry then holds the next version of each
  name, usually 2, and the new JSON records which.
- **Partial failure.** A failure after the first MLflow write leaves the run,
  and any version it created, in the store without an artifact. The script
  logs what the store holds and re-raises, and the next run needs `--tag` and
  `--reason`. A version created that way is never served: what is served is
  the committed JSON.
- **Versions are never deleted from the store.** MLflow numbers a new version
  after every version ever created, deleted ones included. Its search hides
  deleted versions, so after a deletion the script would predict the wrong
  version and fail after writing.
- **Compose.** The skeleton's MLflow server leaves `compose.yaml`. It ran a separate,
  empty store that nothing here uses.

### 3. The request contract

The client sends hourly closes (§1). The core applies these rules in order, and
the first that fails answers 422 with
`{"detail": [{"loc": ["body", "closes"], "msg": …, "type": "contract.<rule>"}]}`:

1. `origin_not_bar_23`: the last close is bar 23 (23:00 UTC) of its UTC day,
   and that day is the origin t. `target_out_of_range`: day t + 1 must be a
   representable date (t is not 9999-12-31).
2. `origin_incomplete` / `origin_rv_zero`: day t has all 25 closes and
   RV_t > 0 (§1–2).
3. `origin_before_as_of`: t ≥ 2026-09-11.
   - The HAR fit trains on pairs (x_τ, ln RV_{τ+1}) with τ ≤ 2026-09-10.
     GARCH's likelihood holds every r_τ through 2026-09-11.
   - A forecast at an earlier origin would therefore use a fit that saw its
     own target, against research rule 4.
   - At t = 2026-09-11 the fit uses data up to the end of day t only.
4. `har_shortfall`: days t − 29 … t are complete, which needs at least 721
   closes.
5. `garch_shortfall`: the run of complete days ending at t holds L ≥ B = 104
   days, which needs at least 2,497 closes. GARCH runs on that run alone, from
   its own σ²₀ (VOL-PRE-06).
6. `forecast_undefined`: RV and r are finite on the days the forecasts use,
   and both forecasts are positive and finite. Closes whose ratios overflow
   float64 (for example 1e-200 next to 1e200) break this.
   - PREREG-003 bounds neither open times nor prices, and none is imposed
     here. Such a request gets 422 instead of a 500.
   - The owner's ruling on bounding open times or prices (2026-10-24),
     verbatim:

     > Beyond requiring every close to be positive and finite, the service refuses no range of closes. Both models exclusively process log ratios ln(C_{t,j}/C_{t,j−1}). Multiplying every close by any constant leaves both forecasts mathematically identical, because ln(cC_j / cC_{j−1}) = ln(C_j / C_{j−1}). Numerically they agree up to rounding; a review on synthetic data checked factors of 10⁻¹⁰⁰, 10⁻³, 7, and 10¹⁰⁰, and the forecasts shifted by a relative difference below 10⁻¹⁴. The only way a price breaks the calculation is a float64 overflow from absurd ratios, which is already caught and returns a 422. Introducing an arbitrary price bound is a constraint that neither PREREG-003 nor the data justifies.
     >
     > No limit is added on open times, and the existing as-of rule stays: an origin before 2026-09-11 returns a 422. This constraint prevents the service from forecasting a target that the fits were trained on. Adding a ceiling (such as "no origin after today") provides zero computational protection and introduces an unnecessary dependency on the service clock. Clients can see the parameters' age because every response carries each model's as_of date (2026-09-11), and ADR-014 has already established that v1.0 will not undergo retraining.

Rule 5 implies rule 4, so a forecast needs at least 2,497 closes. The service
answers both forecasts or neither.

The **maximum** is a span of 366 days: the first and last open times may be at
most 8,784 hours apart, which also caps a request at 8,785 closes. The schema
answers 422 above it.
- The span, not the count, bounds the memory of a request: the core builds one
  grid cell per hour between the first and the last close, so two closes years
  apart would otherwise allocate gigabytes.
- The GARCH window error decays as β̂^L (below), and at L = 366 it is
  negligible for any β̂ ≤ 0.97.

The **body cap** is 1 MiB, with a 413 above it, counted as bytes arrive
whether or not a length is declared. The longest valid request is 1,010,324
bytes even with `indent=4`, `+00:00` offsets and 17-digit closes.

### 4. One forecast path, and its parity with research

- **The numpy core.** `src/vol1_core/` holds the transform from closes to
  daily RV, r and completeness, the HAR forecast, the GARCH filter and
  one-step forecast, and the contract. It imports numpy and the standard
  library only. The API imports nothing else from `src` and no fitting
  library; `tests/test_api.py` checks both statically and in a fresh
  interpreter.
- **Two implementations.** This departs from the rule of one shared transform
  for training and serving: the research path stays as reviewed, and the core
  re-implements the same equations in the same order of operations. The
  mitigations:
  - tests compare the core with the research functions at rtol 1e-12 on a
    synthetic study with gaps; the two agreed to the bit when written;
  - gate 2 reproduces the recorded block-8 forecasts and the daily series on
    the real data at the same tolerance.

  Making research call the core would edit reviewed code; it is a possible
  follow-up after v1.0.
- **HAR is exact.** Its features use RV_{t−29} … RV_t only.
- **GARCH: the parity identity.**
  - Let the request's run start at day s and end at t, so L = t − s + 1.
    Research's recursion holds σ²_research,s at day s. The request starts its
    own recursion there, at σ²₀′, the mean r² over its run's first B days.
  - Both recursions see the same r, so Δ_n = σ²′_{s+n} − σ²_{s+n} satisfies
    Δ_n = β Δ_{n−1}. Hence Δ_n = βⁿ Δ_0, and the one-step forecasts differ by
    β·Δ_{L−1}:

    ```
    ĥ′ − ĥ = β̂^L · (σ²₀′ − σ²_research,s)
    ```

  - This is an identity, not just a bound, and it is zero when s is research's
    own run start.
  - The response reports L as `garch_run_days`, the only property of the
    request besides the origin that moves the GARCH number.
  - Values of β̂^L:

    | β̂ | L = 104 | L = 366 |
    |---|---|---|
    | 0.90 | 1.7e-5 | 1.8e-17 |
    | 0.95 | 4.8e-3 | 7.0e-9 |
    | 0.97 | 4.2e-2 | 1.4e-5 |
    | 0.99 | 0.35 | 2.5e-2 |
    | served β̂ = 0.9073 (gate 2) | 4.1e-5 | 3.5e-16 |

    The served β̂ is `models.garch_1_1_t.beta` = 0.9073403383365255 in
    `src/api/artifacts/vol1_models.json`, where β̂^104 = 4.056e-5 and
    β̂^366 = 3.499e-16.

### 5. What the artifact loader admits

The loader refuses every fit research would drop, and admits every fit research
keeps:

- **The box.** scipy 1.17's SLSQP returns its estimate unclipped, "1 or 2
  ULP" outside its box bounds (`scipy/optimize/_slsqp_py.py`), and
  `fit_garch_t` keeps it. α, β ∈ [0, 1] and ν ∈ [2.05, 500] therefore each get
  4 ulp of slack at the box's scale, `np.spacing(max(|lo|, |hi|))`.
- **Persistence.** SLSQP reports success only when the total constraint
  violation is below `ftol = 1e-10`, so α̂ + β̂ ≤ 1 + 10⁻⁹ is admitted.

### 6. The response

The response holds both forecasts in decimal² of the daily log return, and
each model's registered name, version and as-of date. `models` is keyed like
`forecasts`, as an object rather than a list, so no order is implied. It also
carries `prereg: "PREREG-003"` and `garch_run_days`. `/health` is unchanged.

## Consequences

- The image holds `src/api/` and `src/vol1_core/` and adds one package,
  numpy. It cannot fit, and it cannot reach MLflow.
- **What is served is a committed file.** A review sees every served parameter
  in the diff, and the registry is the tracking view of that file, not the
  only record of it.
- **Two implementations of the same math.** The parity tests must stay in CI
  for as long as both exist.
- **A request carries at least 104 days.** Clients send history rather than
  the service reading the PREREG-000 store, which keeps the service stateless
  and keeps the data out of the image.
- **No refit, no monitoring, no authentication and no cloud deployment in
  v1.0** (out of scope).

## Alternatives considered

- **Load an MLflow pyfunc in the image.** Rejected: it brings MLflow and the
  training environment into the image, and pickles into the artifact.
- **Keep an MLflow server in compose.** Rejected: nothing served needs it, the
  owner runs no local Docker, and a public reader would see a server that the
  record does not use.
- **Serve HAR alone when GARCH lacks history.** Rejected: §6 serves both,
  side by side.
- **A strict α + β ≤ 1 in the loader.** Rejected: it can refuse a fit SLSQP
  converged on and research kept.
- **Read the data store in the service.** Rejected: it ties the service to
  the local store, and the image to the data.
