"""PREREG-003 walk-forward: blocks, fits, pairing, scoring and the H1 test (§4–§7).

Implements the run plan for ``docs/prereg/003_vol1_volatility.md``:

- **Blocks (§4, VOL-PRE-07).** Eight test blocks of target days; the first
  target is 2024-09-11, blocks 1–7 hold 91 targets and block 8 runs to
  2026-09-11 (94). Block k's start ``s_k`` is its first target and its fit
  cutoff.
- **Fits (§3, §4).** At ``s_k``: ``fit_har(daily, s_k)``, the robustness
  ``fit_har(daily, s_k, HAR_WINDOWS_ROBUST)`` and ``fit_garch_t(daily, s_k)``,
  each frozen for the block. No fit sees a day at or after ``s_k``.
- **Pairing (§4, VOL-PRE-10).** For target τ, both forecasts are the values at
  origin ``τ − 1`` of series indexed by origin, matched by an explicit
  ``reindex(τ − 1 day)`` against ``RV`` at τ, never by row position::

      d_τ = L(RV_τ, ĥ¹_τ) − L(RV_τ, ĥ²_τ),   L = QLIKE

  τ is scored iff both forecasts are finite and day τ is complete.
- **Failed fits (§4).** ``fit_garch_t`` with ``converged = False``, or a
  ``ValueError`` / ``LinAlgError`` from a fit, drops the block for both
  models. Any other exception propagates and aborts the run. The robustness
  row drops a block iff its own HAR or the GARCH fit failed, and it never
  changes a primary number.
- **Test (§5).** ``dm_test`` (lag 30) on the scored ``d`` in time order, the
  circular block bootstrap as a cross-check, ``Δ_min``, and the §6 sentence,
  rejecting iff ``p < 0.05``.

Everything here is pure and deterministic: no file, clock or network access.
``scripts/vol1_prereg003_run.py`` owns the side effects.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Literal

import numpy as np
import pandas as pd

from src.data.schemas import epoch_ms
from src.models.garch_t import GarchTFit, fit_garch_t, forecast_garch_t, garch_runs
from src.models.har import (
    HAR_WINDOWS,
    HAR_WINDOWS_ROBUST,
    HarFit,
    fit_har,
    forecast_har,
)
from src.stats.forecast_eval import (
    BOOTSTRAP_BLOCK,
    BOOTSTRAP_REPS,
    BOOTSTRAP_SEED,
    NW_LAG,
    BootstrapResult,
    DMResult,
    block_bootstrap_mean,
    dm_test,
    qlike,
)
from src.stats.realized import utc_day, validate_daily_frame

logger = logging.getLogger(__name__)

DATA_START: date = date(2023, 9, 12)
"""First UTC day of the data window (PREREG-003 §1, VOL-PRE-01)."""

DATA_END: date = date(2026, 9, 12)
"""Exclusive end of the data window (§1)."""

EXPECTED_BARS: int = 26_304
"""Hourly bars in ``[DATA_START, DATA_END)``: 1,096 days × 24."""

FIRST_TARGET: date = date(2024, 9, 11)
"""First scored target day, 365 days after the data start (§4)."""

LAST_TARGET: date = date(2026, 9, 11)
"""Last target day; block 8 runs to it (§4)."""

N_BLOCKS: int = 8
"""Test blocks (§4)."""

BLOCK_DAYS: int = 91
"""Targets in blocks 1 … 7 (§4)."""

SIGNIFICANCE: float = 0.05
"""Two-sided level of H1 (§5); the test rejects iff ``p < SIGNIFICANCE``."""

FIT_FAILURES: tuple[type[Exception], ...] = (ValueError, np.linalg.LinAlgError)
"""Exceptions that count as a failed fit (run plan); any other aborts."""

DM_SIZE_MEASURED: tuple[tuple[float, float], ...] = ((0.0, 0.067), (0.5, 0.0735))
"""(φ, rejection rate) of ``dm_test`` at 5 % on Gaussian AR(1) d, T = 731."""

DM_SIZE_MC_SE: float = 0.004
"""Monte Carlo s.e. of those rates (4,000 replications)."""

N_VOL: int = 2
"""Trials in the VOL chapter (``reports/trial_registry.md``; PREREG-003 §8)."""

SIGN_CONVENTION: str = (
    "d_τ = QLIKE(HAR-RV) − QLIKE(GARCH(1,1)-t), so d̄ < 0 favours HAR-RV. "
    f"N_VOL = {N_VOL} (`reports/trial_registry.md`)."
)
"""Printed under the decision sentence: the sign of d and the trial count."""

MSE_DISPLAY_SCALE: float = 1e8
"""The report shows MSE × 10⁸ (decimal⁴ is unreadable); the JSON is raw."""

OUTCOME_WORDS: dict[str, str] = {
    "har_lower": "rejects H0: HAR-RV has lower QLIKE",
    "garch_lower": "rejects H0: GARCH(1,1)-t has lower QLIKE",
    "not_rejected": "does not reject H0",
}
"""Plain words for the decision label, used in the registry row."""

UNDER_EVERY_OUTCOME: str = (
    "Under every outcome, v1.0's `/forecast` serves both models side by side, "
    "unranked. One series supports no claim about other assets or periods."
)
"""PREREG-003 §6's closing line, printed after the decision sentence."""

PREREG: str = "PREREG-003"
"""The pre-registration this module runs."""

AMENDMENTS: tuple[str, ...] = ("A1",)
"""PREREG-003 amendments in force (A1: M2's 49-start maximisation)."""

_DAY = pd.Timedelta(days=1)
_DAILY_COLUMNS = [
    "target",
    "origin",
    "block",
    "rv",
    "h_har",
    "h_garch",
    "h_har_robust",
    "loss_har",
    "loss_garch",
    "loss_har_robust",
    "d",
    "d_robust",
    "scored",
    "scored_robust",
]


class StudyDataError(ValueError):
    """The data do not match PREREG-003 §1's window; the run must not start."""


@dataclass(frozen=True)
class Block:
    """One test block (PREREG-003 §4).

    Attributes:
        k: Block number, from 1.
        start: ``s_k``, the first target day and the fit cutoff.
        last: The last target day.
    """

    k: int
    start: date
    last: date

    @property
    def n_targets(self) -> int:
        """Number of target days in the block."""
        return (self.last - self.start).days + 1

    def targets(self) -> pd.DatetimeIndex:
        """Target days τ as daily-frame labels."""
        return pd.date_range(utc_day(self.start), utc_day(self.last), freq="D")

    def origins(self) -> pd.DatetimeIndex:
        """Origins τ − 1, one per target."""
        return self.targets() - _DAY


@dataclass(frozen=True)
class BlockFits:
    """The three fits of a block and why any of them failed (PREREG-003 §4).

    Attributes:
        block: The block.
        har: M1 fit, or None if it raised.
        har_robust: The (1, 5, 22) robustness fit, or None if it raised.
        garch: M2 fit, or None if it raised; kept when it did not converge.
        har_failure: Why M1 failed, or None.
        robust_failure: Why the robustness HAR failed, or None.
        garch_failure: Why M2 failed (raised, or no start converged), or None.
    """

    block: Block
    har: HarFit | None
    har_robust: HarFit | None
    garch: GarchTFit | None
    har_failure: str | None
    robust_failure: str | None
    garch_failure: str | None

    @property
    def failure(self) -> str | None:
        """Why the primary comparison drops this block, or None."""
        reasons = [r for r in (self.har_failure, self.garch_failure) if r is not None]
        return "; ".join(reasons) if reasons else None

    @property
    def dropped(self) -> bool:
        """The block is dropped for both models in the primary comparison."""
        return self.failure is not None

    @property
    def robust_dropped(self) -> bool:
        """The robustness row drops this block: its HAR or the GARCH fit failed."""
        return self.robust_failure is not None or self.garch_failure is not None


@dataclass(frozen=True)
class WalkForward:
    """All block fits and one row per target day (PREREG-003 §4).

    Attributes:
        fits: One :class:`BlockFits` per block, in block order.
        days: :func:`score_block` rows of every block, indexed by target.
    """

    fits: tuple[BlockFits, ...]
    days: pd.DataFrame


@dataclass(frozen=True)
class Vol1Result:
    """H1 and everything reported alongside it (PREREG-003 §5–§7).

    Attributes:
        test: Diebold–Mariano test on the scored differentials.
        bootstrap: Circular block bootstrap of ``d̄`` (decides nothing).
        decision: ``"har_lower"``, ``"garch_lower"`` or ``"not_rejected"``.
        sentence: §6's decision sentence, filled in by :func:`decision_sentence`.
        first_scored: First scored target day.
        last_scored: Last scored target day.
        reported: The §7 items; NaN marks an undefined number, and
            :func:`result_payload` turns it into null.
    """

    test: DMResult
    bootstrap: BootstrapResult = field(repr=False)
    decision: Literal["har_lower", "garch_lower", "not_rejected"]
    sentence: str
    first_scored: date
    last_scored: date
    reported: dict[str, Any] = field(repr=False)


def prereg_blocks() -> tuple[Block, ...]:
    """The eight test blocks of PREREG-003 §4 (VOL-PRE-07).

    Returns:
        Blocks 1 … 7 of ``BLOCK_DAYS`` targets from ``FIRST_TARGET``, and
        block 8 from the next day to ``LAST_TARGET``.
    """
    starts = [FIRST_TARGET + timedelta(days=BLOCK_DAYS * i) for i in range(N_BLOCKS)]
    lasts = [s - timedelta(days=1) for s in starts[1:]] + [LAST_TARGET]
    return tuple(
        Block(k=i + 1, start=s, last=last)
        for i, (s, last) in enumerate(zip(starts, lasts, strict=True))
    )


def restrict_to_study(
    frame: pd.DataFrame,
    start: date = DATA_START,
    end: date = DATA_END,
    expected_bars: int = EXPECTED_BARS,
) -> pd.DataFrame:
    """Keep the bars opening in ``[start, end)`` UTC and check their count (§1).

    Args:
        frame: Validated hourly perp frame, indexed by bar open time.
        start: First day of the window.
        end: Exclusive end of the window.
        expected_bars: The bar count the window must hold.

    Returns:
        The rows inside the window, in time order.

    Raises:
        StudyDataError: If the window does not hold exactly ``expected_bars``.
    """
    index = pd.DatetimeIndex(frame.index)
    kept = frame.loc[(index >= utc_day(start)) & (index < utc_day(end))]
    if len(kept) != expected_bars:
        raise StudyDataError(
            f"{len(kept):,} bars in [{start}, {end}), expected {expected_bars:,}"
        )
    return kept


def content_sha256(frame: pd.DataFrame) -> str:
    """SHA-256 of each bar's open time and close, not of the parquet bytes (§1).

    Each bar contributes 16 bytes, in time order: its open time as int64 epoch
    milliseconds, then its close as float64, both little-endian. A re-backfill
    with the same values hashes the same even if the file's bytes differ.

    Args:
        frame: Hourly perp frame in time order.

    Returns:
        The hex digest.
    """
    rows = np.empty(len(frame), dtype=[("open_time_ms", "<i8"), ("close", "<f8")])
    rows["open_time_ms"] = epoch_ms(pd.DatetimeIndex(frame.index))
    rows["close"] = frame["close"].to_numpy(dtype="float64")
    return hashlib.sha256(rows.tobytes()).hexdigest()


def _attempt(fit: Any, *args: Any) -> tuple[Any, str | None]:
    """Run a fit; a ``FIT_FAILURES`` exception becomes ``(None, reason)``."""
    try:
        return fit(*args), None
    except FIT_FAILURES as error:
        return None, f"{type(error).__name__}: {error}"


def _finite_har(fit: HarFit) -> bool:
    """§4's "non-finite parameters" rule, applied to a HAR fit."""
    return bool(np.isfinite(fit.beta).all()) and math.isfinite(fit.s2)


def fit_block(daily: pd.DataFrame, block: Block) -> BlockFits:
    """Fit M1, the robustness HAR and M2 at ``s_k``, frozen for the block (§3, §4).

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        block: The block; its start is every fit's cutoff.

    Returns:
        :class:`BlockFits`. A ``ValueError`` or ``LinAlgError``, a HAR fit
        with non-finite parameters, or ``fit_garch_t`` with
        ``converged = False`` is recorded as a failure.
    """
    har, har_failure = _attempt(fit_har, daily, block.start)
    robust, robust_failure = _attempt(fit_har, daily, block.start, HAR_WINDOWS_ROBUST)
    garch, garch_failure = _attempt(fit_garch_t, daily, block.start)
    if har is not None and not _finite_har(har):
        har_failure = "HAR: non-finite parameters"
    if robust is not None and not _finite_har(robust):
        robust_failure = "HAR: non-finite parameters"
    if garch is not None and not garch.converged:
        garch_failure = f"GARCH-t: no start converged ({garch.message})"
    for model, reason in (
        ("HAR", har_failure),
        ("robustness HAR", robust_failure),
        ("GARCH-t", garch_failure),
    ):
        if reason is not None:
            logger.warning("block %d: %s fit failed: %s", block.k, model, reason)
    return BlockFits(
        block=block,
        har=har,
        har_robust=robust,
        garch=garch,
        har_failure=har_failure,
        robust_failure=robust_failure,
        garch_failure=garch_failure,
    )


def _at_origins(series: pd.Series, origins: pd.DatetimeIndex) -> np.ndarray:
    values: np.ndarray = series.reindex(origins).to_numpy(dtype="float64")
    return values


def score_block(daily: pd.DataFrame, fits: BlockFits) -> pd.DataFrame:
    """Pair, score and difference one block's targets (§4–§5, VOL-PRE-10).

    For target τ the forecasts are taken at origin ``τ − 1`` by label. Each
    loss column depends on its own model only; ``d`` needs both primary
    forecasts and ``d_robust`` the robustness HAR and GARCH.

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        fits: The block's fits.

    Returns:
        One row per target τ, indexed by τ, with ``origin``, ``block``,
        ``rv``, the three forecasts, the three QLIKE losses, ``d``,
        ``d_robust``, ``scored`` and ``scored_robust``; NaN where undefined.

    Assumptions:
        Both forecast series are indexed by origin, the value at ``t`` being
        the forecast of ``RV_{t+1}`` (as ``forecast_har`` and
        ``forecast_garch_t`` return them), and the daily labels are
        consecutive UTC days (``validate_daily_frame``).
    """
    frame = validate_daily_frame(daily, ("rv", "r"))
    block = fits.block
    targets, origins = block.targets(), block.origins()
    n = len(targets)
    missing = np.full(n, np.nan)

    garch_ok = fits.garch is not None and fits.garch_failure is None
    h_garch = (
        _at_origins(forecast_garch_t(fits.garch, frame), origins)
        if garch_ok and fits.garch is not None
        else missing.copy()
    )
    h_har = (
        _at_origins(forecast_har(fits.har, frame), origins)
        if fits.har is not None
        else missing.copy()
    )
    h_robust = (
        _at_origins(forecast_har(fits.har_robust, frame), origins)
        if fits.har_robust is not None
        else missing.copy()
    )
    rv = frame["rv"].reindex(targets).to_numpy(dtype="float64")
    complete = frame["complete"].reindex(targets, fill_value=False).to_numpy(dtype=bool)

    def losses(h: np.ndarray) -> np.ndarray:
        defined = complete & np.isfinite(h)
        out = missing.copy()
        out[defined] = qlike(rv[defined], h[defined])
        return out

    loss_har, loss_garch, loss_robust = losses(h_har), losses(h_garch), losses(h_robust)
    scored = (not fits.dropped) & np.isfinite(loss_har) & np.isfinite(loss_garch)
    scored_robust = (
        (not fits.robust_dropped) & np.isfinite(loss_robust) & np.isfinite(loss_garch)
    )
    return pd.DataFrame(
        {
            "origin": origins,
            "block": block.k,
            "rv": rv,
            "h_har": h_har,
            "h_garch": h_garch,
            "h_har_robust": h_robust,
            "loss_har": loss_har,
            "loss_garch": loss_garch,
            "loss_har_robust": loss_robust,
            "d": np.where(scored, loss_har - loss_garch, np.nan),
            "d_robust": np.where(scored_robust, loss_robust - loss_garch, np.nan),
            "scored": scored,
            "scored_robust": scored_robust,
        },
        index=pd.DatetimeIndex(targets, name="target"),
    )


def walk_forward(
    daily: pd.DataFrame, blocks: tuple[Block, ...] | None = None
) -> WalkForward:
    """Fit every block at its start and score its targets (PREREG-003 §4).

    Args:
        daily: A :func:`~src.stats.realized.daily_realized` frame.
        blocks: The blocks; :func:`prereg_blocks` by default.

    Returns:
        :class:`WalkForward`.
    """
    chosen = prereg_blocks() if blocks is None else blocks
    fits = tuple(fit_block(daily, block) for block in chosen)
    days = pd.concat([score_block(daily, f) for f in fits])
    return WalkForward(fits=fits, days=days)


def _finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _dm_fields(d: np.ndarray, *, descriptive: bool) -> dict[str, float]:
    """``T``, ``dbar``, ``dm``, ``p``, ``omega``, ``delta_min``; NaN where undefined.

    A descriptive (per-block) test with ``T ≤ L`` reports NaN instead of
    raising (run plan).
    """
    nan = math.nan
    if descriptive and d.size <= NW_LAG:
        dbar = float(np.mean(d)) if d.size else nan
        return {
            "T": d.size,
            "dbar": dbar,
            "dm": nan,
            "p": nan,
            "omega": nan,
            "delta_min": nan,
        }
    test = dm_test(d, lag=NW_LAG)
    return {
        "T": test.T,
        "dbar": test.dbar,
        "dm": test.stat,
        "p": test.pvalue,
        "omega": test.omega,
        "delta_min": test.delta_min,
    }


def _mean(values: pd.Series) -> float:
    return float(np.mean(values.to_numpy(dtype="float64"))) if len(values) else math.nan


def decision_label(
    test: DMResult,
) -> Literal["har_lower", "garch_lower", "not_rejected"]:
    """The H1 decision (PREREG-003 §5–§6): reject iff ``p < 0.05``.

    Args:
        test: The H1 Diebold–Mariano test.

    Returns:
        ``"har_lower"`` (rejects, ``d̄ < 0``), ``"garch_lower"`` (rejects,
        ``d̄ > 0``) or ``"not_rejected"``.
    """
    if test.pvalue >= SIGNIFICANCE:
        return "not_rejected"
    return "har_lower" if test.dbar < 0 else "garch_lower"


def _format_p(p: float) -> str:
    """``.3g``, with more digits when that would round onto α = 0.05."""
    digits, text = 3, f"{p:.3g}"
    while float(text) == SIGNIFICANCE and p != SIGNIFICANCE and digits < 17:
        digits += 1
        text = f"{p:.{digits}g}"
    return text


def decision_sentence(test: DMResult, first: date, last: date) -> str:
    """PREREG-003 §6's decision sentence, completed from the H1 test.

    The decision is :func:`decision_label`'s. Numbers are formatted d̄ and
    Δ_min ``.4g``, DM ``.2f`` and p ``.3g``; p gets more digits when ``.3g``
    would print it as 0.05, so the printed p never contradicts the decision.

    Args:
        test: The H1 Diebold–Mariano test.
        first: First scored target day.
        last: Last scored target day.

    Returns:
        The sentence, never edited by hand.
    """
    dbar, stat, p = f"{test.dbar:.4g}", f"{test.stat:.2f}", _format_p(test.pvalue)
    label = decision_label(test)
    if label != "not_rejected":
        lower, higher = (
            ("HAR-RV", "GARCH(1,1)-t")
            if label == "har_lower"
            else ("GARCH(1,1)-t", "HAR-RV")
        )
        return (
            f"On the BTCUSDT perpetual from {first} to {last} scored day, {lower} "
            f"forecasts next-day realized variance with lower QLIKE loss than {higher}: "
            f"mean differential {dbar}, DM = {stat}, p = {p}, T = {test.T} days."
        )
    return (
        "HAR-RV and GARCH(1,1)-t are not distinguishable by QLIKE at the 5 % level on "
        f"the BTCUSDT perpetual over {first} to {last} (mean differential {dbar}, "
        f"DM = {stat}, p = {p}). The design could detect a mean differential of "
        f"{test.delta_min:.4g} with 80 % power."
    )


def evaluate(walk: WalkForward, daily: pd.DataFrame) -> Vol1Result:
    """H1, the bootstrap cross-check and the §7 items (PREREG-003 §5–§7).

    ``vr_penalty = VR − 1 − ln VR`` is GARCH's expected QLIKE handicap if
    ``E[RV | F] = VR · E[r² | F]`` with a constant VR: forecasting ``m``
    instead of ``VR·m`` costs exactly that. It decides nothing.

    Args:
        walk: The walk-forward.
        daily: The daily frame it was run on.

    Returns:
        :class:`Vol1Result`.

    Raises:
        ValueError: If fewer than ``L + 1`` days are scored (H1 is undefined).

    Assumptions:
        Under H0 the scored ``d_t`` have mean zero and a long-run variance that
        the Bartlett estimator at L = 30 estimates consistently, so DM is
        approximately N(0, 1) (§5). Gaussian AR(1) simulations put the size
        of the 5 % test at 0.067 (φ = 0) and 0.0735 (φ = 0.5), reported with
        the result. M1 and M2 are not nested.
    """
    days = walk.days
    scored = days[days["scored"]]
    d = scored["d"].to_numpy(dtype="float64")
    test = dm_test(d, lag=NW_LAG)
    bootstrap = block_bootstrap_mean(d)
    first, last = scored.index[0].date(), scored.index[-1].date()

    r = daily["r"].reindex(scored.index).to_numpy(dtype="float64")
    rv = scored["rv"].to_numpy(dtype="float64")
    per_model = {
        name: {
            "mean_qlike": _mean(scored[f"loss_{key}"]),
            "mse": float(
                np.mean((rv - scored[f"h_{key}"].to_numpy(dtype="float64")) ** 2)
            ),
        }
        for name, key in (("log_har_rv", "har"), ("garch_1_1_t", "garch"))
    }
    vr = float(np.mean(rv) / np.mean(r**2))

    blocks = []
    for fits in walk.fits:
        rows = days[days["block"] == fits.block.k]
        in_block = rows[rows["scored"]]
        blocks.append(
            {
                "k": fits.block.k,
                **_dm_fields(in_block["d"].to_numpy(dtype="float64"), descriptive=True),
                "mean_qlike_har": _mean(in_block["loss_har"]),
                "mean_qlike_garch": _mean(in_block["loss_garch"]),
                "n_scored_robust": int(rows["scored_robust"].sum()),
            }
        )

    robust_rows = days[days["scored_robust"]]
    robust = {
        **_dm_fields(
            robust_rows["d_robust"].to_numpy(dtype="float64"), descriptive=True
        ),
        "mean_qlike_har_robust": _mean(robust_rows["loss_har_robust"]),
        "mean_qlike_garch": _mean(robust_rows["loss_garch"]),
    }

    test_labels = pd.date_range(
        utc_day(walk.fits[0].block.start), utc_day(walk.fits[-1].block.last)
    )
    complete = daily["complete"]
    reported = {
        "per_model": per_model,
        "vr": vr,
        "vr_penalty": vr - 1.0 - math.log(vr),
        "blocks": blocks,
        "counts": {
            "incomplete_days": int((~complete).sum()),
            "incomplete_days_in_test": int(
                (~complete.reindex(test_labels, fill_value=False)).sum()
            ),
            "boundary_fits": sum(
                1
                for f in walk.fits
                if f.garch is not None and f.garch_failure is None and f.garch.boundary
            ),
            "failed_fits": sum(
                (f.har_failure is not None) + (f.garch_failure is not None)
                for f in walk.fits
            ),
            "dropped_blocks": sum(1 for f in walk.fits if f.dropped),
            "failed_robust_fits": sum(
                1 for f in walk.fits if f.robust_failure is not None
            ),
            "dropped_robust_blocks": sum(1 for f in walk.fits if f.robust_dropped),
        },
        "robust": robust,
        "dm_size_reference": [
            {"phi": phi, "rate": rate, "mc_se": DM_SIZE_MC_SE}
            for phi, rate in DM_SIZE_MEASURED
        ],
    }
    return Vol1Result(
        test=test,
        bootstrap=bootstrap,
        decision=decision_label(test),
        sentence=decision_sentence(test, first, last),
        first_scored=first,
        last_scored=last,
        reported=reported,
    )


def daily_table(walk: WalkForward) -> pd.DataFrame:
    """Rows of the days scored in the primary or the robustness row (§4).

    Args:
        walk: The walk-forward.

    Returns:
        Columns ``target, origin, block, rv, h_har, h_garch, h_har_robust,
        loss_har, loss_garch, loss_har_robust, d, d_robust, scored,
        scored_robust``, dates as ISO strings.
    """
    days = walk.days
    rows = days[days["scored"] | days["scored_robust"]].reset_index()
    rows["target"] = [t.date().isoformat() for t in rows["target"]]
    rows["origin"] = [t.date().isoformat() for t in rows["origin"]]
    return rows[_DAILY_COLUMNS]


def _fit_columns(fits: BlockFits) -> dict[str, Any]:
    nan = math.nan
    out: dict[str, Any] = {}
    for prefix, har in (("har", fits.har), ("robust", fits.har_robust)):
        beta = har.beta if har is not None else (nan,) * (len(HAR_WINDOWS) + 1)
        for j, b in enumerate(beta):
            out[f"{prefix}_b{j}"] = b
        out[f"{prefix}_s2"] = har.s2 if har is not None else nan
        out[f"{prefix}_n_obs"] = har.n_obs if har is not None else 0
    g = fits.garch
    out.update(
        {
            "garch_omega": g.omega if g else nan,
            "garch_alpha": g.alpha if g else nan,
            "garch_beta": g.beta if g else nan,
            "garch_persistence": g.persistence if g else nan,
            "garch_nu": g.nu if g else nan,
            "garch_boundary": g.boundary if g else False,
            "garch_converged": g.converged if g else False,
            "garch_n_lik": g.n_lik if g else 0,
            "garch_loglik": g.loglik if g else nan,
            "garch_n_starts": g.n_starts if g else 0,
            "garch_n_starts_ok": g.n_starts_ok if g else 0,
            "garch_loglik_spread": g.loglik_spread if g else nan,
        }
    )
    return out


def blocks_table(walk: WalkForward, result: Vol1Result) -> pd.DataFrame:
    """One row per block: geometry, failures, fits and block results (§4, §7).

    Args:
        walk: The walk-forward.
        result: Its evaluation.

    Returns:
        The ``_blocks.csv`` table of the run plan, block results prefixed
        ``block_``.
    """
    rows = []
    for fits, res in zip(walk.fits, result.reported["blocks"], strict=True):
        block = fits.block
        rows.append(
            {
                "k": block.k,
                "s_k": block.start.isoformat(),
                "first_target": block.start.isoformat(),
                "last_target": block.last.isoformat(),
                "n_targets": block.n_targets,
                "n_scored": res["T"],
                "n_scored_robust": res["n_scored_robust"],
                "failure": fits.failure or "",
                "robust_failure": fits.robust_failure or "",
                **_fit_columns(fits),
                "block_T": res["T"],
                "block_dbar": res["dbar"],
                "block_dm": res["dm"],
                "block_p": res["p"],
                "block_mean_qlike_har": res["mean_qlike_har"],
                "block_mean_qlike_garch": res["mean_qlike_garch"],
            }
        )
    return pd.DataFrame(rows)


def _json_ready(value: Any) -> Any:
    """Replace NaN and infinities by None, recursively; numpy scalars to Python."""
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return _finite_or_none(value)
    return value


def _runs(daily: pd.DataFrame) -> Iterable[dict[str, Any]]:
    for run in garch_runs(daily):
        yield {
            "first_day": run.first_day.date().isoformat(),
            "last_day": run.last_day.date().isoformat(),
            "n_days": run.n_days,
        }


def result_payload(
    result: Vol1Result, walk: WalkForward, daily: pd.DataFrame
) -> dict[str, Any]:
    """Every number of the report, JSON-ready (PREREG-003 §5–§7).

    The script adds ``git_sha``, ``code_root``, ``tag``, ``reason``, ``data``,
    ``outputs`` and ``run``.

    Args:
        result: The evaluation.
        walk: The walk-forward it evaluates.
        daily: The daily frame.

    Returns:
        A dict of str keys, lists and numbers; NaN is None. The §7 items sit
        under ``reported``, the block rows under ``blocks``.
    """
    test = result.test
    incomplete = daily.index[~daily["complete"].to_numpy(dtype=bool)]
    reported = {
        k: v
        for k, v in result.reported.items()
        if k not in ("blocks", "dm_size_reference")
    }
    payload = {
        "prereg": PREREG,
        "amendments": list(AMENDMENTS),
        "n_vol": N_VOL,
        "sign_convention": SIGN_CONVENTION,
        "daily": {
            "n_days": len(daily),
            "first_day": daily.index[0].date().isoformat(),
            "last_day": daily.index[-1].date().isoformat(),
            "incomplete_days": [d.date().isoformat() for d in incomplete],
            "runs": list(_runs(daily)),
        },
        "blocks": blocks_table(walk, result).to_dict(orient="records"),
        "test": {
            "T": test.T,
            "lag": NW_LAG,
            "significance": SIGNIFICANCE,
            "dbar": test.dbar,
            "omega": test.omega,
            "stat": test.stat,
            "pvalue": test.pvalue,
            "delta_min": test.delta_min,
            "decision": result.decision,
            "sentence": result.sentence,
            "first_scored": result.first_scored.isoformat(),
            "last_scored": result.last_scored.isoformat(),
        },
        "bootstrap": {
            "pvalue": result.bootstrap.pvalue,
            "lower": result.bootstrap.lower,
            "upper": result.bootstrap.upper,
            "block": BOOTSTRAP_BLOCK,
            "reps": BOOTSTRAP_REPS,
            "seed": BOOTSTRAP_SEED,
        },
        "reported": reported,
        "dm_size_reference": result.reported["dm_size_reference"],
    }
    ready: dict[str, Any] = _json_ready(payload)
    return ready


def _num(value: Any, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return text.replace("|", "\\|").replace("\n", " ") if text else "—"


def render_report(payload: dict[str, Any]) -> str:
    """The Markdown report, rendered from the full payload only (PREREG-003 §6–§7).

    Args:
        payload: :func:`result_payload` plus the script's ``git_sha``,
            ``code_root``, ``tag``, ``reason``, ``data``, ``outputs`` and ``run``.

    Returns:
        The report text.
    """
    t, data, run = payload["test"], payload["data"], payload["run"]
    rep, boot = payload["reported"], payload["bootstrap"]
    sha12 = payload["git_sha"][:12]
    rerun = (
        f" Rerun `{payload['tag']}`: {_cell(payload['reason'])}."
        if payload["tag"]
        else ""
    )
    sizes = ", ".join(
        f"{r['rate']} at φ = {r['phi']} (MC s.e. {r['mc_se']})"
        for r in payload["dm_size_reference"]
    )
    lines = [
        f"# {PREREG} on BTCUSDT: HAR-RV vs GARCH(1,1)-t ({run['started_utc'][:10]})",
        "",
        "## Result (§6)",
        "",
        t["sentence"],
        "",
        UNDER_EVERY_OUTCOME,
        "",
        payload["sign_convention"],
        "",
        f"- DM = {_num(t['stat'], '.4f')}, p = {_num(t['pvalue'], '.4g')}, T = {t['T']}, "
        f"d̄ = {_num(t['dbar'], '.6g')}, Δ_min = {_num(t['delta_min'], '.6g')} "
        f"(Newey–West lag {t['lag']}, α = {t['significance']}).",
        f"- Size of this 5 % test measured in #94 (Gaussian AR(1) d, T = 731): {sizes}. "
        "Δ_min = 2.8 · se, with se = √(Ω̂/T), assumes DM ~ N(Δ/se, 1), which this "
        "measured size shows is loose at T = 731, so Δ_min is approximate.",
        f"- Bootstrap cross-check (decides nothing): p = {_num(boot['pvalue'], '.4g')}, "
        f"95 % interval of d̄* [{_num(boot['lower'], '.6g')}, {_num(boot['upper'], '.6g')}].",
        "",
        "## Provenance",
        "",
        f"- Pre-registration: {payload['prereg']} with amendments "
        f"{', '.join(payload['amendments'])}.",
        f"- Code: `{payload['git_sha']}`, from `{payload['code_root']}`.{rerun}",
        f"- Data: `{data['file']}` under `{data['root']}`, {data['n_bars']:,} bars in "
        f"[{data['start']}, {data['end']}).",
        f"  - file SHA-256 `{data['file_sha256']}`",
        f"  - content SHA-256 `{data['content_sha256']}`",
        f"- Run: started {run['started_utc']}, {run['seconds']:.1f} s.",
        "",
        "## Reported alongside, deciding nothing (§7)",
        "",
        "| model | mean QLIKE | MSE ×10⁸ |",
        "|---|---|---|",
    ]
    for name, row in rep["per_model"].items():
        mse = None if row["mse"] is None else row["mse"] * MSE_DISPLAY_SCALE
        lines.append(
            f"| {name} | {_num(row['mean_qlike'], '.6g')} | {_num(mse, '.6g')} |"
        )
    counts = rep["counts"]
    lines += [
        "",
        f"VR = mean(RV) / mean(r²) over the scored days: {_num(rep['vr'], '.4f')}. "
        "If E[RV | F] = VR · E[r² | F] with VR constant, GARCH's expected QLIKE "
        f"handicap from the level alone is VR − 1 − ln VR = {_num(rep['vr_penalty'], '.4g')}.",
        "",
        f"Incomplete days: {counts['incomplete_days']} "
        f"({', '.join(payload['daily']['incomplete_days']) or 'none'}); in the test "
        f"period: {counts['incomplete_days_in_test']}. Boundary fits: "
        f"{counts['boundary_fits']}. Failed fits: {counts['failed_fits']}, dropping "
        f"{counts['dropped_blocks']} block(s). Robustness HAR failures: "
        f"{counts['failed_robust_fits']}, dropping {counts['dropped_robust_blocks']} "
        "block(s) from the robustness row.",
        "",
        "| k | s_k | T | d̄ | DM (descriptive) | nominal p | α̂ | β̂ | α̂+β̂ | ν̂ | boundary "
        "| starts ok | log-lik spread | failure |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for b in payload["blocks"]:
        failure = "; ".join(
            part
            for part in (
                b["failure"],
                b["robust_failure"] and f"robust: {b['robust_failure']}",
            )
            if part
        )
        lines.append(
            f"| {b['k']} | {b['s_k']} | {b['block_T']} | {_num(b['block_dbar'], '.4g')} | "
            f"{_num(b['block_dm'], '.2f')} | {_num(b['block_p'], '.3g')} | "
            f"{_num(b['garch_alpha'], '.4f')} | {_num(b['garch_beta'], '.4f')} | "
            f"{_num(b['garch_persistence'], '.4f')} | {_num(b['garch_nu'], '.3f')} | "
            f"{b['garch_boundary']} | {b['garch_n_starts_ok']}/{b['garch_n_starts']} | "
            f"{_num(b['garch_loglik_spread'], '.3g')} | {_cell(failure)} |"
        )
    rob = rep["robust"]
    lines += [
        "",
        f"Per-block DM uses the same lag, L = {t['lag']}, on about 91 days (b = L/T ≈ 0.33), "
        "where the N(0, 1) reference over-rejects badly: the nominal p is not a test, "
        "and no block result decides anything.",
        "",
        "Robustness row, log-HAR(1, 5, 22) against GARCH(1,1)-t, scored the same way "
        f"(decides nothing): T = {rob['T']}, d̄ = {_num(rob['dbar'], '.4g')}, "
        f"DM = {_num(rob['dm'], '.2f')}, p = {_num(rob['p'], '.3g')}; mean QLIKE "
        f"{_num(rob['mean_qlike_har_robust'], '.6g')} against "
        f"{_num(rob['mean_qlike_garch'], '.6g')}.",
        "",
        "## Registry rows",
        "",
        "To paste as their own table in the VOL section of `reports/trial_registry.md`:",
        "",
        "| Row | Outcome | Values | Evidence |",
        "|---|---|---|---|",
        f"| VOL-RUN-01 | H1 (§5) {OUTCOME_WORDS[t['decision']]} | T = {t['T']}, "
        f"d̄ = {_num(t['dbar'], '.4g')}, DM = {_num(t['stat'], '.2f')}, "
        f"p = {_format_p(t['pvalue'])}, Δ_min = {_num(t['delta_min'], '.4g')} | "
        f"`{payload['outputs']['report']}` at `{sha12}` |",
        f"| VOL-RUN-02 | Robustness row (§7), decides nothing | T = {rob['T']}, "
        f"d̄ = {_num(rob['dbar'], '.4g')}, DM = {_num(rob['dm'], '.2f')}, "
        f"p = {_num(rob['p'], '.3g')} | `{payload['outputs']['report']}` at `{sha12}` |",
        "",
    ]
    return "\n".join(lines)
