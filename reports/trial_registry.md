# Trial registry

The other chapters of this registry belong to research lines not published here.

**Rule:** a trial is a configuration that *could have been selected on*
(de Prado's selection-bias criterion) — i.e., its backtest result was seen
and could have influenced the choice of the deployed configuration.
Dimensions derived from first principles without search (and never varied)
are not trials.

## Pre-registered candidate trials (enter future deflation counts from registration date)

| Trial | Description | Registered | Trigger | Evidence |
|---|---|---|---|---|
| T-08 | EGARCH(1,1) student-t volatility feature (replacing symmetric GARCH(1,1)-t) | 2026-08-23 (audit R4c ruling, Q-05 ADOPTED: stay GARCH(1,1) now) | Phase-4 overlay redesign | `reports/q05_garch_family_decision_memo.md`: W10 ΔBIC +4,939; Engle-Ng on the production series — negative size bias t=−6.805 (p=1.0e-11), joint Wald p=4.0e-12 |

**N-impact note:** T-08 is registered BEFORE any of its results exist.
When its backtest results are first viewed, it counts toward the
deflation N of whatever investigation views them (protocol §4: trials
enter the count at registration, never retroactively removed).

## Volatility chapter (VOL) — trial accounting

Opened by PREREG-003 (`docs/prereg/003_vol1_volatility.md`, BTCUSDT, HAR-RV vs
GARCH(1,1)-t). `N_VOL = 2` at commit (models M1 and M2), separate from `N_SA`; the two
counters never sum. PREREG-003b (`docs/prereg/003b_vol_panel_deferred.md`) is deferred and
adds nothing until it is revived. Degrees of freedom registered before any result:

| Row | Degree of freedom | Pre-committed value | Enters `N_VOL` if |
|---|---|---|---|
| VOL-PRE-01 | Data | BTCUSDT USDⓈ-M perpetual 1h klines, PREREG-000 store, `[2023-09-12, 2026-09-12)` UTC | any other series or window is used to decide |
| VOL-PRE-02 | RV estimator | Σ of 24 squared 1h log returns; a day is complete iff all 25 closes exist and RV > 0; no noise correction | any alternative estimator or completeness rule decides |
| VOL-PRE-03 | Horizon | h = 1 day | another horizon decides |
| VOL-PRE-04 | M1 specification | log-HAR, 1/7/30-day windows, OLS via `lstsq`, forecast `exp(μ̂ + s²/2)`, `s² = SSR/(n−4)` | windows, estimator or correction change |
| VOL-PRE-05 | M2 specification | GARCH(1,1), zero mean, standardized Student-t, QMLE with `arch`'s density, bounds and constraint, maximised by SLSQP (`ftol` 1e-10) from 49 pre-registered starts (PREREG-003 Amendment A1, 2026-10-21), boundary fits kept | mean, distribution, constraints, boundary handling, or the Amendment A1 starts or SLSQP settings change |
| VOL-PRE-06 | GARCH initialisation | σ²₀ = mean r² over the first 104 days of each contiguous run; those days excluded from likelihood and scoring; restart after any gap | B or the σ²₀ rule changes |
| VOL-PRE-07 | Walk-forward | expanding; first scored day 2024-09-11; 91-day blocks, 8 blocks; refit at each block start, frozen within | any other geometry decides |
| VOL-PRE-08 | Loss | QLIKE primary; MSE reported only | MSE decides |
| VOL-PRE-09 | Test | Diebold–Mariano, Newey–West lag 30, N(0,1), two-sided α = 0.05; block bootstrap (block 30, 10,000 reps, seed 20261021) as a cross-check | any alternative decides |
| VOL-PRE-10 | Missing data and failures | paired scoring; a failed fit drops its block for both models; all counts reported | a dropped day or block is reinstated or removed after results |
| VOL-PRE-11 | Robustness rows | 1/5/22-day HAR; VR diagnostic; per-block DM; reported only | any of them decides |
| VOL-PRE-12 | Model set | exactly M1 and M2 | any addition or substitution |

**Count as of 2026-10-22: `N_VOL = 2 evaluated`.** The two evaluated configurations are
M1 (log-HAR-RV) and M2 (GARCH(1,1)-t), as specified in PREREG-003 with Amendment A1,
compared once under H1 (VOL-RUN-01; `reports/vol1_prereg003_2026-10-22.md`). The
robustness row (VOL-RUN-02), VR and the per-block DM are reported alongside and decide
nothing; they enter `N_VOL` the moment any of them decides (VOL-PRE-11).

| Row | Outcome | Values | Evidence |
|---|---|---|---|
| VOL-RUN-01 | H1 (§5) rejects H0: HAR-RV has lower QLIKE | T = 731, d̄ = -0.07686, DM = -5.64, p = 1.65e-08, Δ_min = 0.03812 | `reports/vol1_prereg003_2026-10-22.md` at `05f4ebd8b518` |
| VOL-RUN-02 | Robustness row (§7), decides nothing | T = 731, d̄ = -0.06154, DM = -4.77, p = 1.86e-06 | `reports/vol1_prereg003_2026-10-22.md` at `05f4ebd8b518` |
