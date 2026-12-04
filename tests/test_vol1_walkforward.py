"""PREREG-003 walk-forward: blocks, fits, pairing, scoring, test.

Synthetic, seeded data only: nothing under ``data/`` is read.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.models.garch_t import GarchTFit
from src.models.har import HAR_WINDOWS, HAR_WINDOWS_ROBUST, HarFit
from src.research import vol1_walkforward as wf
from src.research.vol1_walkforward import (
    DATA_START,
    Block,
    BlockFits,
    StudyDataError,
    WalkForward,
    content_sha256,
    daily_table,
    decision_label,
    decision_sentence,
    evaluate,
    fit_block,
    prereg_blocks,
    restrict_to_study,
    result_payload,
    score_block,
    walk_forward,
)
from src.stats.forecast_eval import DMResult, qlike
from src.stats.realized import daily_realized
from tests.vol1_synthetic import (
    SEED,
    STUDY_START,
    har_study_closes,
    perp_frame,
    study_closes,
)

PREREG_TABLE = [
    (1, date(2024, 9, 11), date(2024, 12, 10)),
    (2, date(2024, 12, 11), date(2025, 3, 11)),
    (3, date(2025, 3, 12), date(2025, 6, 10)),
    (4, date(2025, 6, 11), date(2025, 9, 9)),
    (5, date(2025, 9, 10), date(2025, 12, 9)),
    (6, date(2025, 12, 10), date(2026, 3, 10)),
    (7, date(2026, 3, 11), date(2026, 6, 9)),
    (8, date(2026, 6, 10), date(2026, 9, 11)),
]
"""The run plan's block table, written out independently of the module."""


@dataclass(frozen=True)
class _Study:
    closes: np.ndarray
    daily: pd.DataFrame
    walk: WalkForward
    result: wf.Vol1Result


def _daily_from(closes: np.ndarray) -> pd.DataFrame:
    return daily_realized(restrict_to_study(perp_frame(closes, start=STUDY_START)))


@pytest.fixture(scope="module")
def study() -> _Study:
    closes = study_closes(np.random.default_rng(SEED))
    daily = _daily_from(closes)
    walk = walk_forward(daily)
    return _Study(closes=closes, daily=daily, walk=walk, result=evaluate(walk, daily))


def _cached_fits(study: _Study) -> dict[date, BlockFits]:
    return {fits.block.start: fits for fits in study.walk.fits}


def _perturbed_after(closes: np.ndarray, day: date) -> np.ndarray:
    """Closes of every bar opening on ``day`` or later multiplied by noise."""
    first = (day - DATA_START).days * 24
    moved = closes.copy()
    moved[first:] *= np.exp(
        np.random.default_rng(SEED + 1).normal(0.0, 0.05, moved[first:].size)
    )
    return moved


# --- Block geometry (§4) --------------------------------------------------------


def test_blocks_are_the_prereg_table() -> None:
    blocks = prereg_blocks()

    assert [(b.k, b.start, b.last) for b in blocks] == PREREG_TABLE
    assert [b.n_targets for b in blocks] == [91] * 7 + [94]
    assert sum(b.n_targets for b in blocks) == 731


def test_block_fits_use_the_planned_samples(study: _Study) -> None:
    # The run plan's counts for one incomplete day (2023-09-12): HAR pairs with
    # a target before s_k, GARCH days before s_k minus B. A cutoff moved by a
    # day changes every count by one.
    fits = study.walk.fits

    assert [f.har.n_obs for f in fits if f.har] == [334 + 91 * i for i in range(8)]
    assert [f.har_robust.n_obs for f in fits if f.har_robust] == [
        342 + 91 * i for i in range(8)
    ]
    assert [f.garch.n_lik for f in fits if f.garch] == [260 + 91 * i for i in range(8)]


def test_block_targets_and_origins_are_consecutive_utc_days() -> None:
    block = prereg_blocks()[0]

    targets, origins = block.targets(), block.origins()

    assert targets[0] == pd.Timestamp("2024-09-11", tz="UTC")
    assert targets[-1] == pd.Timestamp("2024-12-10", tz="UTC")
    assert (targets - origins == pd.Timedelta(days=1)).all()


# --- Data window and hashes (§1) -------------------------------------------------


def test_restrict_to_study_keeps_exactly_the_window() -> None:
    closes = study_closes(np.random.default_rng(SEED), n_days=1_098)
    frame = perp_frame(closes, start="2023-09-11")  # one extra day each side

    kept = restrict_to_study(frame)

    assert len(kept) == 26_304
    assert kept.index[0] == pd.Timestamp("2023-09-12 00:00", tz="UTC")
    assert kept.index[-1] == pd.Timestamp("2026-09-11 23:00", tz="UTC")


def test_restrict_to_study_refuses_a_missing_bar() -> None:
    frame = perp_frame(study_closes(np.random.default_rng(SEED)), start=STUDY_START)

    with pytest.raises(StudyDataError, match="26,304"):
        restrict_to_study(frame.drop(frame.index[5_000]))


def test_content_hash_is_sha256_of_open_time_ms_and_close_rows() -> None:
    frame = perp_frame(np.array([100.5, 101.25]), start=STUDY_START)
    t0 = 1_694_476_800_000  # 2023-09-12 00:00 UTC in ms

    expected = hashlib.sha256(
        struct.pack("<qd", t0, 100.5) + struct.pack("<qd", t0 + 3_600_000, 101.25)
    ).hexdigest()

    assert content_sha256(frame) == expected


def test_content_hash_reads_only_open_time_and_close() -> None:
    frame = perp_frame(np.array([100.5, 101.25, 99.0]), start=STUDY_START)
    other = frame.assign(volume=7.0, high=frame["high"] * 2.0)
    moved = frame.assign(
        close=frame["close"].where(frame.index != frame.index[1], 101.0)
    )

    assert content_sha256(other) == content_sha256(frame)
    assert content_sha256(moved) != content_sha256(frame)


# --- Pairing: origin τ − 1 with RV_τ (§4, VOL-PRE-10) ----------------------------


def _hand_daily(rv: dict[str, float], complete_days: set[str]) -> pd.DataFrame:
    index = pd.date_range("2024-09-08", "2024-09-14", freq="D", tz="UTC", name="day")
    values = np.array([rv.get(str(day.date()), 1.0) for day in index])
    complete = np.array([str(day.date()) in complete_days for day in index])
    return pd.DataFrame(
        {
            "rv": np.where(complete, values, np.nan),
            "r": np.where(complete, 0.01, np.nan),
            "complete": complete,
        },
        index=index,
    )


def _series(daily: pd.DataFrame, values: dict[str, float]) -> pd.Series:
    labels = [str(day.date()) for day in daily.index]
    return pd.Series([values.get(day, np.nan) for day in labels], index=daily.index)


def _fixed_har() -> HarFit:
    return HarFit(beta=(0.0, 1.0, 0.0, 0.0), s2=0.0, n_obs=10, windows=HAR_WINDOWS)


def _fixed_garch(converged: bool = True) -> GarchTFit:
    return GarchTFit(
        omega=1e-6,
        alpha=0.08,
        beta=0.9,
        nu=5.0,
        converged=converged,
        n_lik=100,
        loglik=0.0,
        status=0,
        message="fixed",
        start=(1e-6, 0.08, 0.9, 5.0),
        start_from_arch=True,
        n_starts=49,
        n_starts_ok=49 if converged else 0,
        loglik_spread=0.0 if converged else math.nan,
    )


def _hand_fits(block: Block) -> BlockFits:
    return BlockFits(
        block=block,
        har=_fixed_har(),
        har_robust=replace(_fixed_har(), windows=HAR_WINDOWS_ROBUST),
        garch=_fixed_garch(),
        har_failure=None,
        robust_failure=None,
        garch_failure=None,
    )


def test_target_is_paired_with_the_forecasts_made_at_its_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    days = ["2024-09-09", "2024-09-10", "2024-09-11", "2024-09-12", "2024-09-13"]
    daily = _hand_daily({"2024-09-10": 1.0, "2024-09-11": 2.0}, set(days))
    # Origin 2024-09-10 forecasts target 2024-09-11: ĥ¹ = 1, ĥ² = 4.
    har = _series(daily, {"2024-09-10": 1.0, "2024-09-11": 3.0})
    garch = _series(daily, {"2024-09-10": 4.0, "2024-09-11": 5.0})
    monkeypatch.setattr(wf, "forecast_har", lambda fit, frame: har)
    monkeypatch.setattr(wf, "forecast_garch_t", lambda fit, frame: garch)
    block = Block(k=1, start=date(2024, 9, 11), last=date(2024, 9, 12))

    scored = score_block(daily, _hand_fits(block))

    row = scored.loc[pd.Timestamp("2024-09-11", tz="UTC")]
    hand = (2.0 / 1.0 - math.log(2.0) - 1.0) - (2.0 / 4.0 - math.log(0.5) - 1.0)
    # rtol 1e-12: qlike's log1p branch against the direct formula at RV/h = 2, 0.5.
    np.testing.assert_allclose(row["d"], hand, rtol=1e-12)
    wrong_day = float(
        qlike(np.array([1.0]), np.array([1.0]))[0]
        - qlike(np.array([1.0]), np.array([4.0]))[0]
    )
    assert not math.isclose(row["d"], wrong_day)  # pairing with RV_{τ−1} differs
    assert row["origin"] == pd.Timestamp("2024-09-10", tz="UTC")


@pytest.mark.parametrize(
    ("complete_days", "har_value", "garch_value", "reason"),
    [
        ({"2024-09-10"}, 1.0, 4.0, "RV_τ incomplete"),
        ({"2024-09-10", "2024-09-11"}, np.nan, 4.0, "ĥ¹ missing"),
        ({"2024-09-10", "2024-09-11"}, 1.0, np.nan, "ĥ² missing"),
    ],
)
def test_target_is_unscored_without_rv_or_a_forecast(
    monkeypatch: pytest.MonkeyPatch,
    complete_days: set[str],
    har_value: float,
    garch_value: float,
    reason: str,
) -> None:
    daily = _hand_daily({"2024-09-11": 2.0}, complete_days)
    monkeypatch.setattr(
        wf, "forecast_har", lambda fit, frame: _series(frame, {"2024-09-10": har_value})
    )
    monkeypatch.setattr(
        wf,
        "forecast_garch_t",
        lambda fit, frame: _series(frame, {"2024-09-10": garch_value}),
    )
    block = Block(k=1, start=date(2024, 9, 11), last=date(2024, 9, 11))

    scored = score_block(daily, _hand_fits(block))

    assert not scored["scored"].iloc[0], reason
    assert np.isnan(scored["d"].iloc[0])


# --- No look-ahead --------------------------------------------------------------


def test_closes_from_s_k_on_change_no_fit_of_block_k(study: _Study) -> None:
    block = prereg_blocks()[1]
    moved = _daily_from(_perturbed_after(study.closes, block.start))

    assert fit_block(moved, block) == study.walk.fits[1]


# The last day of a block: a forecast built from the next block's fit, whose
# cutoff is τ + 1, would move with the perturbation of τ.
@pytest.mark.parametrize("target", [date(2024, 12, 10), date(2026, 6, 9)])
def test_days_from_tau_on_change_no_forecast_for_tau(
    study: _Study, target: date
) -> None:
    moved_daily = _daily_from(_perturbed_after(study.closes, target))

    moved = walk_forward(moved_daily).days

    label = pd.Timestamp(target, tz="UTC")
    columns = ["h_har", "h_garch", "h_har_robust"]
    assert np.isfinite(study.walk.days.loc[label, columns].to_numpy(dtype=float)).all()
    pd.testing.assert_series_equal(
        moved.loc[label, columns], study.walk.days.loc[label, columns], check_exact=True
    )
    # The perturbation is real: the realized variance of τ itself moved.
    assert moved.loc[label, "rv"] != study.walk.days.loc[label, "rv"]


# --- Failed fits (§4) -----------------------------------------------------------


def _patched_fits(
    monkeypatch: pytest.MonkeyPatch,
    study: _Study,
    *,
    fail_garch: date | None = None,
    fail_har: date | None = None,
    robust: Any = None,
) -> None:
    cached = _cached_fits(study)

    def fake_har(
        daily: pd.DataFrame, cutoff: date, windows: tuple[int, ...] = HAR_WINDOWS
    ) -> HarFit:
        fits = cached[cutoff]
        if windows == HAR_WINDOWS_ROBUST:
            if robust is not None:
                return robust(fits)
            assert fits.har_robust is not None
            return fits.har_robust
        if cutoff == fail_har:
            raise ValueError("forced primary HAR failure")
        assert fits.har is not None
        return fits.har

    def fake_garch(daily: pd.DataFrame, cutoff: date) -> GarchTFit:
        fit = cached[cutoff].garch
        assert fit is not None
        return (
            replace(fit, converged=False, n_starts_ok=0)
            if cutoff == fail_garch
            else fit
        )

    monkeypatch.setattr(wf, "fit_har", fake_har)
    monkeypatch.setattr(wf, "fit_garch_t", fake_garch)


def test_unconverged_garch_drops_its_block_for_both_rows(
    monkeypatch: pytest.MonkeyPatch, study: _Study
) -> None:
    third = prereg_blocks()[2]
    _patched_fits(monkeypatch, study, fail_garch=third.start)

    walk = walk_forward(study.daily)
    result = evaluate(walk, study.daily)

    in_block = walk.days["block"] == 3
    assert not walk.days.loc[in_block, "scored"].any()
    assert not walk.days.loc[in_block, "scored_robust"].any()
    assert walk.fits[2].garch_failure is not None and walk.fits[2].dropped
    assert result.reported["counts"]["failed_fits"] == 1
    assert result.reported["counts"]["dropped_blocks"] == 1
    assert result.reported["counts"]["dropped_robust_blocks"] == 1
    assert result.test.T == 731 - 91
    others = ~in_block
    pd.testing.assert_frame_equal(
        walk.days[others], study.walk.days[others], check_exact=True
    )


def test_primary_har_failure_drops_only_the_primary_row(
    monkeypatch: pytest.MonkeyPatch, study: _Study
) -> None:
    third = prereg_blocks()[2]
    _patched_fits(monkeypatch, study, fail_har=third.start)

    walk = walk_forward(study.daily)
    counts = evaluate(walk, study.daily).reported["counts"]

    in_block = walk.days["block"] == 3
    assert walk.fits[2].har_failure == "ValueError: forced primary HAR failure"
    assert not walk.days.loc[in_block, "scored"].any()
    assert (counts["failed_fits"], counts["dropped_blocks"]) == (1, 1)
    assert counts["dropped_robust_blocks"] == 0
    pd.testing.assert_frame_equal(
        walk.days[~in_block], study.walk.days[~in_block], check_exact=True
    )
    # The robustness row keeps its own GARCH forecasts for the block.
    base = study.walk.days.loc[in_block]
    pd.testing.assert_series_equal(
        walk.days.loc[in_block, "d_robust"], base["d_robust"], check_exact=True
    )
    assert walk.days.loc[in_block, "scored_robust"].all()


def test_an_unexpected_exception_aborts_the_run(
    monkeypatch: pytest.MonkeyPatch, study: _Study
) -> None:
    def broken(daily: pd.DataFrame, cutoff: date) -> GarchTFit:
        raise KeyError("a bug, not a failed fit")

    monkeypatch.setattr(wf, "fit_garch_t", broken)

    with pytest.raises(KeyError):
        fit_block(study.daily, prereg_blocks()[0])


@pytest.mark.parametrize("windows", [HAR_WINDOWS, HAR_WINDOWS_ROBUST])
def test_a_har_fit_with_non_finite_parameters_fails(
    monkeypatch: pytest.MonkeyPatch, study: _Study, windows: tuple[int, ...]
) -> None:
    def fake_har(
        daily: pd.DataFrame, cutoff: date, w: tuple[int, ...] = HAR_WINDOWS
    ) -> HarFit:
        beta = (math.nan, 1.0, 0.0, 0.0) if w == windows else (0.0, 1.0, 0.0, 0.0)
        return HarFit(beta=beta, s2=0.1, n_obs=10, windows=w)

    monkeypatch.setattr(wf, "fit_har", fake_har)
    monkeypatch.setattr(wf, "fit_garch_t", lambda daily, cutoff: _fixed_garch())

    fits = fit_block(study.daily, prereg_blocks()[0])

    failure = fits.har_failure if windows == HAR_WINDOWS else fits.robust_failure
    assert failure == "HAR: non-finite parameters"
    assert fits.dropped == (windows == HAR_WINDOWS)
    assert fits.robust_dropped == (windows == HAR_WINDOWS_ROBUST)


@pytest.mark.parametrize(
    "error", [ValueError("degenerate"), np.linalg.LinAlgError("SVD")]
)
def test_value_and_linalg_errors_are_failed_fits(
    monkeypatch: pytest.MonkeyPatch, study: _Study, error: Exception
) -> None:
    def failing(daily: pd.DataFrame, cutoff: date) -> GarchTFit:
        raise error

    monkeypatch.setattr(wf, "fit_garch_t", failing)

    fits = fit_block(study.daily, prereg_blocks()[0])

    assert fits.garch is None and fits.dropped and fits.robust_dropped


# --- Robustness isolation (§7) --------------------------------------------------


@pytest.mark.parametrize("variant", ["raises", "other coefficients"])
def test_the_robustness_row_cannot_change_a_primary_number(
    monkeypatch: pytest.MonkeyPatch, study: _Study, variant: str
) -> None:
    def robust(fits: BlockFits) -> HarFit:
        if variant == "raises":
            raise ValueError("forced robustness failure")
        assert fits.har_robust is not None
        return replace(
            fits.har_robust, beta=tuple(2.0 * b for b in fits.har_robust.beta)
        )

    _patched_fits(monkeypatch, study, robust=robust)

    walk = walk_forward(study.daily)
    result = evaluate(walk, study.daily)

    primary = [
        "origin",
        "block",
        "rv",
        "h_har",
        "h_garch",
        "loss_har",
        "loss_garch",
        "d",
        "scored",
    ]
    pd.testing.assert_frame_equal(
        walk.days[primary], study.walk.days[primary], check_exact=True
    )
    assert result.test == study.result.test
    assert result.bootstrap == study.result.bootstrap
    assert result.sentence == study.result.sentence
    assert result.reported["per_model"] == study.result.reported["per_model"]
    assert result.reported["vr"] == study.result.reported["vr"]
    if variant == "raises":
        assert all(f.robust_failure is not None for f in walk.fits)
        assert result.reported["counts"]["failed_robust_fits"] == 8
        assert result.reported["counts"]["failed_fits"] == 0


def test_robust_forecasts_come_from_the_1_5_22_fit(study: _Study) -> None:
    fits = study.walk.fits[4]
    assert fits.har_robust is not None and fits.har_robust.windows == (1, 5, 22)
    targets = fits.block.targets()

    expected = wf.forecast_har(fits.har_robust, study.daily).reindex(
        targets - pd.Timedelta(days=1)
    )

    got = study.walk.days.loc[targets, "h_har_robust"].to_numpy()
    np.testing.assert_array_equal(got, expected.to_numpy())
    assert not np.array_equal(got, study.walk.days.loc[targets, "h_har"].to_numpy())


# --- Test, decision and reporting (§5–§7) ---------------------------------------


def _dm(dbar: float, pvalue: float) -> DMResult:
    return DMResult(
        dbar=dbar,
        omega=0.01,
        T=731,
        stat=dbar / 0.0037,
        pvalue=pvalue,
        delta_min=0.0104,
    )


@pytest.mark.parametrize(
    ("dbar", "pvalue", "expected"),
    [
        (
            -0.0213,
            0.0042,
            "On the BTCUSDT perpetual from 2024-09-11 to 2026-09-11 scored day, HAR-RV "
            "forecasts next-day realized variance with lower QLIKE loss than GARCH(1,1)-t: "
            "mean differential -0.0213, DM = -5.76, p = 0.0042, T = 731 days.",
        ),
        (
            0.0213,
            0.0042,
            "On the BTCUSDT perpetual from 2024-09-11 to 2026-09-11 scored day, GARCH(1,1)-t "
            "forecasts next-day realized variance with lower QLIKE loss than HAR-RV: "
            "mean differential 0.0213, DM = 5.76, p = 0.0042, T = 731 days.",
        ),
        (
            -0.0213,
            0.04996,
            "On the BTCUSDT perpetual from 2024-09-11 to 2026-09-11 scored day, HAR-RV "
            "forecasts next-day realized variance with lower QLIKE loss than GARCH(1,1)-t: "
            "mean differential -0.0213, DM = -5.76, p = 0.04996, T = 731 days.",
        ),
        (
            -0.0050,
            0.0500004,
            "HAR-RV and GARCH(1,1)-t are not distinguishable by QLIKE at the 5 % level on the "
            "BTCUSDT perpetual over 2024-09-11 to 2026-09-11 (mean differential -0.005, "
            "DM = -1.35, p = 0.0500004). The design could detect a mean differential of "
            "0.0104 with 80 % power.",
        ),
        (
            -0.0050,
            0.05,
            "HAR-RV and GARCH(1,1)-t are not distinguishable by QLIKE at the 5 % level on the "
            "BTCUSDT perpetual over 2024-09-11 to 2026-09-11 (mean differential -0.005, "
            "DM = -1.35, p = 0.05). The design could detect a mean differential of 0.0104 "
            "with 80 % power.",
        ),
    ],
    ids=[
        "har-lower",
        "garch-lower",
        "p-just-below-alpha-shows-digits",
        "p-just-above-alpha-shows-digits",
        "p-equal-to-alpha-does-not-reject",
    ],
)
def test_decision_sentence_fills_the_section_6_wording(
    dbar: float, pvalue: float, expected: str
) -> None:
    sentence = decision_sentence(
        _dm(dbar, pvalue), date(2024, 9, 11), date(2026, 9, 11)
    )

    assert sentence == expected


def test_evaluation_covers_every_target_and_reports_section_7(study: _Study) -> None:
    result = study.result

    assert result.test.T == 731
    assert (result.first_scored, result.last_scored) == (
        date(2024, 9, 11),
        date(2026, 9, 11),
    )
    assert set(result.reported) >= {
        "per_model",
        "vr",
        "blocks",
        "counts",
        "robust",
        "dm_size_reference",
    }
    assert result.reported["counts"]["incomplete_days"] == 1  # 2023-09-12
    assert result.reported["counts"]["failed_fits"] == 0
    assert result.reported["counts"]["dropped_blocks"] == 0
    assert result.reported["dm_size_reference"] == [
        {"phi": 0.0, "rate": 0.067, "mc_se": 0.004},
        {"phi": 0.5, "rate": 0.0735, "mc_se": 0.004},
    ]
    vr = result.reported["vr"]
    # rtol 1e-15: the same expression.
    np.testing.assert_allclose(
        result.reported["vr_penalty"], vr - 1 - math.log(vr), rtol=1e-15
    )
    scored = study.walk.days[study.walk.days["scored"]]
    r = study.daily["r"].reindex(scored.index)
    # rtol 1e-12: pandas and numpy means may sum in different orders.
    np.testing.assert_allclose(
        result.reported["vr"], scored["rv"].mean() / (r**2).mean(), rtol=1e-12
    )


def test_per_block_dm_is_nan_for_a_dropped_block(
    monkeypatch: pytest.MonkeyPatch, study: _Study
) -> None:
    third = prereg_blocks()[2]
    _patched_fits(monkeypatch, study, fail_garch=third.start)
    walk = walk_forward(study.daily)

    blocks = {row["k"]: row for row in evaluate(walk, study.daily).reported["blocks"]}

    assert blocks[3]["T"] == 0
    assert math.isnan(blocks[3]["dm"]) and math.isnan(blocks[3]["p"])
    assert not math.isnan(blocks[1]["dm"])


@pytest.mark.parametrize(
    ("start", "n"), [(date(2026, 8, 13), 30), (date(2026, 8, 12), 31)]
)
def test_per_block_dm_is_nan_exactly_when_t_is_at_most_the_lag(
    study: _Study, start: date, n: int
) -> None:
    short = Block(k=9, start=start, last=date(2026, 9, 11))
    walk = walk_forward(study.daily, (prereg_blocks()[0], short))

    rows = evaluate(walk, study.daily).reported["blocks"]

    assert rows[1]["T"] == n
    assert math.isnan(rows[1]["dm"]) == (n <= 30)  # T ≤ L = 30 reports NaN
    assert not math.isnan(rows[1]["dbar"])  # the mean is still reported
    assert not math.isnan(rows[0]["dm"])


def test_daily_table_is_the_union_of_scored_rows(
    monkeypatch: pytest.MonkeyPatch, study: _Study
) -> None:
    third = prereg_blocks()[2]
    _patched_fits(monkeypatch, study, fail_har=third.start)
    walk = walk_forward(study.daily)

    table = daily_table(walk)

    assert len(table) == 731  # block 3 kept through its robustness row
    assert table["scored"].sum() == 731 - 91 and table["scored_robust"].all()


def test_repeated_runs_give_bit_identical_payloads(study: _Study) -> None:
    walk = walk_forward(study.daily)

    first = json.dumps(
        result_payload(study.result, study.walk, study.daily), sort_keys=True
    )
    again = json.dumps(
        result_payload(evaluate(walk, study.daily), walk, study.daily), sort_keys=True
    )

    assert first == again
    pd.testing.assert_frame_equal(
        daily_table(walk), daily_table(study.walk), check_exact=True
    )


def test_payload_is_strict_json(study: _Study) -> None:
    payload = result_payload(study.result, study.walk, study.daily)

    text = json.dumps(payload, allow_nan=False)  # NaN is written as null

    assert json.loads(text)["test"]["T"] == 731


@pytest.mark.parametrize(
    "name",
    [
        "prereg_blocks",
        "restrict_to_study",
        "content_sha256",
        "fit_block",
        "score_block",
        "walk_forward",
        "evaluate",
        "decision_label",
        "decision_sentence",
        "daily_table",
        "blocks_table",
        "result_payload",
        "render_report",
    ],
)
def test_public_function_cites_its_prereg_section(name: str) -> None:
    function = getattr(wf, name)

    assert callable(function)
    assert function.__doc__ is not None and "§" in function.__doc__


def test_block_dates_follow_from_the_first_target() -> None:
    blocks = prereg_blocks()

    assert blocks[0].start - DATA_START == timedelta(days=365)
    assert all(
        b.start + timedelta(days=b.n_targets) == n.start
        for b, n in zip(blocks, blocks[1:])
    )


# --- The decision follows the data-generating process ---------------------------


def test_a_garch_dgp_is_decided_for_garch(study: _Study) -> None:
    assert study.result.decision == "garch_lower" == decision_label(study.result.test)
    assert study.result.test.dbar > 0 and study.result.test.pvalue < 0.05


def test_a_log_har_dgp_is_decided_for_har() -> None:
    """The stats review's sign check: a log-HAR DGP must give har_lower."""
    daily = _daily_from(har_study_closes(np.random.default_rng(SEED)))
    walk = walk_forward(daily)

    result = evaluate(walk, daily)

    assert result.decision == "har_lower"
    assert result.test.dbar < 0 and result.test.pvalue < 0.05
