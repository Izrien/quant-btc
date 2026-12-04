# SA-0 — Perpetual futures data layer: pre-registration

**ID:** PREREG-000 · **Phase:** SA-0 · **Date:** 2026-09-11 · **Status:** committed before implementation
**Base:** `develop @ 4d5aa8f` · **Roadmap:** `docs/ROADMAP_futures_statarb.md` v0.3 §6 SA-0
**Registry impact:** none — infrastructure, no configuration is evaluated

---

## 1. Problem statement

`src/data/binance_client.py:232` calls `client.get_klines(**kwargs)`, the **spot** klines
method (`GET /api/v3/klines`). Every downstream artifact that believed it was using
perpetual-futures data was using spot. This is not a data-quality issue; it is a
market-identity error. Spot and USDⓈ-M perp prices differ by a basis that is
systematically nonzero (it is what funding is paid to close), so no downstream stat-arb
result built on the current loader is interpretable.

This document pre-commits the acceptance criteria for the fix **before** it is
implemented, per roadmap §7.

## 2. Design decision — separate function, separate storage, not a flag

The fix is **not** to add a `futures=True` flag to `get_klines`. Rationale:

1. `get_klines` has ~20 existing call sites in week-numbered notebooks that are a dated
   historical record of the directional curriculum. Their spot semantics must not change.
2. The original failure was *silent*: the return schema of `/api/v3/klines` and
   `/fapi/v1/klines` is field-for-field identical (12 columns), so nothing in the data
   itself reveals which market it came from. A boolean flag preserves that silence.
3. The fix must make market confusion **structurally impossible**, not merely correct today.

Therefore:

| Concern | Decision |
|---|---|
| Client | New `get_perp_klines(symbol, interval, start, end)` in `src/data/binance_client.py`, calling `client.futures_klines` (`GET /fapi/v1/klines`, `limit ≤ 1500`). `get_klines` untouched. |
| Funding | New `get_funding_rates(symbol, start, end)` calling `client.futures_funding_rate` (`GET /fapi/v1/fundingRate`, `limit ≤ 1000`, 3 rows/day at 00:00/08:00/16:00 UTC). |
| Storage | Perp parquet under `data/perp/um/<SYMBOL>/<interval>.parquet`; funding under `data/perp/um/<SYMBOL>/funding.parquet`. Spot stays where it is. The path encodes the market. |
| Schema | `src/data/schemas.py` pandera contract `PerpKlineSchema` with a **required constant column** `market == "um_perp"`. Any DataFrame entering `src/stats/` or `src/models/signals/statarb.py` is validated against it. A spot frame fails validation on the missing column. |
| Loader | `src/data/perp_loader.py` orchestrates backfill → validate → parquet; `funding_loader.py` likewise. |

## 3. Acceptance gates — two tiers, pre-specified

The roadmap's SA-0 gate ("reconciles against CoinGecko/Kraken within 0.1%") is
**retracted**. Both are spot sources; a *correctly* loaded perp series would fail it by
the basis. Replaced by:

### Tier 1 — Loader correctness (hard gate, exact)

Source of truth: Binance's own bulk archive,
`https://data.binance.vision/data/futures/um/daily/klines/<SYMBOL>/<interval>/`.
Same venue, same matching engine, same data. Any discrepancy is a loader bug, not market
noise, so the tolerance is **zero**:

- `T1-a` For each of the 10 largest-ADV symbols, 30 randomly sampled UTC days (seeded,
  seed recorded), all 1h bars: `open, high, low, close, volume` equal after parsing to
  `float64`, `open_time` equal to the millisecond. **Pass iff zero mismatches.**
- `T1-b` **Negative control — must fail against spot.** Same bars pulled via the
  existing `get_klines`: the fraction of bars where `close_perp != close_spot` must exceed
  0.95. This is the test that would have caught the original error. If it passes with a
  fraction below 0.95, the new function is still hitting spot.
- `T1-c` Funding: rows exist at every 8h boundary in the backfill window with no gaps and
  no duplicates; `funding_time` mod 8h == 0 in UTC; count == 3 × days.
- `T1-d` Schema: `PerpKlineSchema.validate` raises on a spot frame; passes on a perp frame.

### Tier 2 — Market-identity sanity (investigation trigger, statistical)

Independent venue: one other exchange's USDT-margined perp for the same symbols (Bybit or
OKX; choose one and record it). This is a different order book, so exact equality is not
expected. The question is whether Binance perp closes look like *perp* closes.

**Tolerance derivation.** Two venues' perp prices for the same underlying are tethered by
cross-venue arbitrage, not by a redemption mechanism. A retail taker round trip across two
venues is four taker fills ≈ 4 × 5 bps = 20 bps plus two half-spreads, so a *persistent*
gap beyond ~20–25 bps is arbitrageable at retail cost and beyond ~5–10 bps at market-maker
cost. Transient gaps during volatility spikes are larger and legitimate. Tick size is
irrelevant at this scale (BTC tick 0.1 on ~1e5 price is 0.1 bp). The test is therefore on
the **distribution** of the gap, not per bar:

```
d_t = 10^4 · | ln(close_binance,t / close_venue,t) |     # bps
```

- `T2-a` median(d_t) < 5 bps, and p99(d_t) < 30 bps, per symbol, over the same 30 sampled
  days as T1-a, on 1h closes.
- `T2-b` **Positive control for basis** — **SUPERSEDED 2026-09-11 — see Amendment A1** (original text kept): median over the window of
  `10^4 · (close_perp − close_spot) / close_spot` must be nonzero and its sign must agree
  with the sign of the cumulative funding rate over the same window (funding is positive
  when perp trades above spot). This checks that the basis behaves like a basis.

A Tier 2 failure does **not** kill SA-0. It opens an investigation item in
`reports/trial_registry.md` (non-trial section). A Tier 1 failure blocks the PR.

## 4. Survivorship

Roadmap §5.1 requires delisted symbols in historical windows. `GET /fapi/v1/exchangeInfo`
lists current symbols only. Delisted symbols' historical klines remain in the bulk archive
(**verify before relying on it** — record the check). SA-0 deliverable: a
`configs/universe.yaml` field `delisted:` populated from the archive listing minus current
`exchangeInfo`, with each symbol's last available bar date. Not a gate; a deliverable.

## 5. Out of scope for SA-0

- 5m bars for HAR-RV (roadmap SA-0 mentions them; deferred to the RV work in SA-1, since
  nothing in SA-0/SA-1 factor+OU consumes them and the backfill is ~300× the volume).
- Open interest and long/short ratio (`funding_loader.py` per roadmap tree) — deferred;
  no SA-1..SA-3 gate reads them.
- Any change to `engine.py`, `costs.py`, or the notebooks.

## 6. Falsification

SA-0 is falsified — the loader is wrong — if T1-a shows any mismatch or T1-b shows
`< 0.95` disagreement with spot. There is no partial credit and no tolerance to widen.

## 7. Tests required (`tests/test_perp_data.py`)

| Test | Tier | Network |
|---|---|---|
| `test_perp_klines_match_archive` | T1-a | yes, marked `@pytest.mark.network`, skipped in CI, run and logged in the PR body |
| `test_perp_klines_differ_from_spot` | T1-b | yes, same marking |
| `test_funding_rows_complete` | T1-c | on a committed 7-day fixture |
| `test_schema_rejects_spot_frame` | T1-d | no |
| `test_cross_venue_gap_distribution` | T2-a | yes, same marking |
| `test_basis_sign_matches_funding` | T2-b | on committed fixtures |

Network tests are excluded from CI because they are not reproducible; their outputs
(mismatch counts, gap percentiles, seed) are pasted into the PR body as evidence.

---

## Amendment A1 — T2-b premise corrected (2026-09-11)

**What failed.** On the committed 7-day fixture (2026-09-03..09 UTC,
BTCUSDT): median basis (perp − spot)/spot = −4.62 bps, fraction < 0 =
1.000; cumulative funding +0.001016, mean +0.484 bps per 8h, 20 of 21
settlements positive. Original T2-b: FAIL. Tier 1 unaffected (T1-c
pass; perp frame matched the archive exactly in the b2 smoke).

**Why it failed.** The original premise ignored the interest component
and the clamp in Binance's funding formula:
  F = P + clamp(I − P, −0.05%, +0.05%),  I = +0.01% per 8h,
where P is the time-weighted premium index. For −0.04% ≤ P ≤ +0.06%
funding equals I exactly and is uninformative about sign(P). For
P < −0.04%, F = P + 0.05%. The fixture is in that regime:
F_pred = −4.62 + 5.00 = +0.38 bps vs observed +0.484 bps.

**Amended T2-b.** Let P̂ = median over the window of
10^4·(close_perp − close_spot)/close_spot, in bps, as a proxy for the
premium index. Predicted funding per 8h:
  F_pred = P̂ + clamp(1 − P̂, −5, +5)   [bps]
Gate: |F_pred − mean(F_obs)| < 1.0 bp per symbol.
Tolerance: P̂ proxies the premium index with three known error sources —
Binance spot vs the multi-venue composite index price, hourly closes
vs the 8h time-weighted average of impact prices, and last price vs
impact bid/ask. Each is O(1 bp) or less for the ADV-ranked universe;
the median over ≥ 21 settlements shrinks the first two. 1.0 bp is set
before the evidence run; alt-coin breaches are investigation items.
Classification: factual correction of the gate's premise, not a
tolerance change. The amended gate is a quantitative prediction from
the funding mechanism and is stricter than the sign test it replaces.

---

## Amendment A2 — delisted-symbol representation (2026-09-11)

**Hypothesis tested and rejected.** `<SYM>SETTLED` archive folders were
hypothesised to hold the history of an earlier, delisted incarnation of
a relisted ticker. Archive ranges refute this: AERGOUSDTSETTLED
(2025-04-16, 1 file) lies inside AERGOUSDT's continuous run
(2024-09-10..2026-07-23); BNXUSDTSETTLED overlaps BNXUSDT entirely, and
BNXUSDT is currently SETTLING. The data is consistent with one folder
per settlement event holding that day's bars, the base folder running
through it, and `SETTLEDSETTLED` denoting a second event.

**Representation.** `configs/universe.yaml`:
  current:
    symbols: {SYM: status}          # from exchangeInfo, all statuses
    tradable: [SYM, ...]            # status == TRADING only
  delisted:
    SYM:
      last_bar_date: <date>         # last daily file in the base folder
      settlement_events: [<dates>]  # from <SYM>SETTLED… folders
      gaps: [[start, end], ...]     # holes > 1 day in the base folder's
                                    # daily sequence; empty if none
  excluded:
    delivery_contracts: [SYM_YYMMDD, ...]   # quarterly futures, not perps
A non-empty `gaps` entry is the actual relisting signature and must be
listed in the PR body if any symbol has one.

**Downstream consequence (not SA-0).** A settlement event is a forced
flat at the settlement price. SA-2's engine must not carry a position
across a date in `settlement_events`, and the cost model must price
that exit. Recorded here so it reaches roadmap v0.4 and the SA-2 spec.

---

## Amendment A3 — per-symbol funding interval (2026-09-11)

**What failed.** GET /fapi/v1/fundingInfo: 467 symbols settle every
4h, 313 every 8h, 2 every 1h; caps ±0.3% to ±2% per symbol. Three of
ten evidence symbols (HYPEUSDT, TRUMPUSDT, ENAUSDT) are 4h.
get_funding_rates refuses non-8h stamps by design, so T1-c and
Amendment A1 as written cover the 8h case only. Tier 1 kline gates
are unaffected (T1-a: 0 mismatches / 7,200 bars; T1-b: 0.9826).

**Facts.** Interest is 0.03%/day, so per settlement I_h = 1.0·(h/8)
bp. Funding intervals change over a symbol's life (8h→4h migrations
in 2024–25), so the current fundingInfo interval is not valid
historically. Cap/floor are per symbol (adjustedFundingRateCap,
adjustedFundingRateFloor).

**Loader.** Snap raw stamps to the nearest 1h boundary (jitter
tolerance 60 s unchanged; further than that raises). Derive
interval_hours for each row as the difference to the next stamp
(last row: difference from the previous). Store interval_hours in
funding.parquet; add it to the funding schema. No fixed grid anywhere.

**T1-c amended.** For each symbol over the backfill window: all
stamps on 1h boundaries; no duplicates; every consecutive difference
∈ {1, 4, 8} h; the set of distinct intervals partitions the window
into contiguous segments (an interval may change, but not flip back
and forth); the final segment's interval equals fundingInfo's current
fundingIntervalHours. Completeness = no consecutive difference
exceeds the segment's interval. Expected row count follows from the
segments; it is a derived quantity, not an input.

**T2-b amended (supersedes A1's formula, keeps its tolerance).**
  F_pred = clip( P̂ + clamp(I_h − P̂, −5, +5), floor_sym, cap_sym )
per settlement, with h the interval in force. Gate: |F_pred − mean
F_obs| < 1.0 bp, per symbol, on settlements whose interval is
constant over the window. Hypothesis H0 (pre-committed): the ±5 bp
clamp is fixed regardless of h. Alternative H1: it scales to
±5·(h/8). The two differ only when |I_h − P̂| > 5·(h/8); report which
regime each 4h symbol falls in and whether the evidence discriminates.
Do not switch to H1 to make a symbol pass — if H0 fails and H1 passes
on a discriminating symbol, that is a finding to record, and the
amendment is A4.

**A2 clarifications.** tradable = status TRADING ∧ contractType
PERPETUAL ∧ quote USDT; TRADIFI_PERPETUAL contracts are listed under
excluded.tradifi_perpetual (190 at generation). Gap threshold is ≥ 2
consecutive missing daily files. The four shared windows observed
(2020-03-02..06, 2020-11-30..12-04, 2021-03-01..05, 2022-09-22..26)
are recorded as archive_outage_windows; backfill sources those days
from REST, which T1-a validated against the archive.

**Downstream (not SA-0).** SA-2's cost model accrues funding at the
stored stamps with the stored interval; no 8h assumption. Roadmap
v0.4 item.

## Amendment A4 — funding completeness rule corrected (2026-09-12)

**What failed.** SA-1 backfill (`reports/sa1_backfill_2026-09-12.md`):
FundingSchema (A3) rejected 85 symbols at interval-migration
transitions (e.g. 0GUSDT 1h→4h on 2026-02-15, a 2h transition
difference) and flagged 313 symbols on the no-flip-back condition.
Tier 1 kline gates are unaffected (0 unexplained missing bars over
601 symbols).

**Facts.** Binance changes funding intervals in both directions
routinely; a transition stamp is the first boundary of the new grid,
not a missing settlement.

**T1-c amended.** All stamps on 1h boundaries; no duplicates; within
each segment every consecutive difference equals the segment interval
∈ {1, 4, 8} h; at a segment boundary the difference is any positive
value ≤ max(old, new) interval with the new stamp on the new grid. The
no-flip-back condition is retracted. Segment count per symbol is
reported as data. `interval_hours` for the last stamp of a segment is
that segment's interval (the transition difference is not an
interval). Classification: factual correction of a premise, not a
tolerance change.

**§0 source (PREREG-001).** REST, with archive fallback for symbols
REST rejects with -1121 (settled): daily 1h zips from
data.binance.vision through the same `_raw_klines_to_df` path and the
same schema. T1-a established REST/archive equality, so this is the
same data, not a second source.

**§0 range convention (PREREG-001).** "to 2026-09-12" means the end
is 2026-09-12 00:00 UTC, exclusive: bars through the last complete UTC
day before that date; delisted symbols run to the day after
`last_bar_date`. Expected bar counts follow from this.

## Amendment A5 — archive monthly fallback, 2h interval, single-diff segments (2026-09-12)

**What failed.** SA-1 backfill run 2 (`reports/sa1_backfill_2026-09-12.md`
§Run 2): SXPUSDT's whole UTC day 2025-10-05 was unexplained because the
archive has no *daily* file for it (HTTP 404, neighbouring days 200) while
A4 names daily zips as the only fallback source; 11 funding windows stayed
incomplete under A4, six of them because a symbol ran a settlement grid
outside {1, 4, 8} h.

**Archive monthly file admitted as fallback.** When the daily zip for a
day is absent, the day's rows are taken from the archive **monthly** file
of the same symbol and interval (same archive, same data through the same
`_raw_klines_to_df` path and schema), **conditional on a one-day equality
check**: the daily and monthly rows for a day where both exist must match
on every field. Check recorded here: SXPUSDT 1h, day **2025-10-04**, daily
`SXPUSDT-1h-2025-10-04.zip` vs monthly `SXPUSDT-1h-2025-10.zip` — **24 rows,
all 12 fields identical** (stamps normalised to ms); both files committed
as fixtures and the comparison is a test. Days absent from both files stay
missing and are classified by the completeness log.

**Allowed intervals {1, 2, 4, 8} h.** Evidence: AERGOUSDT settled every
**2 h** from 2025-04-16 16:00 to 2025-04-25 12:00 UTC (105 stamps, a
regular 2h grid between two 4h segments; REST `fundingRate` records
2025-04-14..27 committed as a fixture, 106 two-hour and 30 four-hour
differences). A4's rule applies unchanged with the enlarged set: within a
segment every difference equals the segment interval; at a boundary the
difference is positive, ≤ max(old, new), and the new stamp is on the new
grid.

**Single-difference segments.** A segment of exactly two stamps (one
difference) is reported per symbol as data (`n_single_diff_segments`); no
minimum segment length is imposed. A4's recorded limit stands: a single
missing stamp landing on a coarser allowed grid reads as such a segment
and is visible only through this count.

**BTCSTUSDT premium series.** `premiumIndexKlines` returns no rows for
BTCSTUSDT on REST, and the archive has no `premiumIndexKlines` files for
it (checked 2026-07-01: 404). Recorded: the symbol has klines and funding
but no premium-index series on either transport; PREREG-001's funding
check cannot use the premium index for it.
