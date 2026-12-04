"""The core reproduces the recorded block-8 forecasts on the real data.

The check takes block 8's parameters from ``reports/vol1_prereg003_2026-10-22_blocks.csv``
and, for each of block 8's rows in ``..._daily.csv``, feeds the numpy core the
full history from the study start through bar 23 of the row's origin. It
requires the recorded ``h_har`` and ``h_garch`` at rtol 1e-12, and the core's
daily ``rv``, ``r`` and ``complete`` to match ``daily_realized`` on the whole
real frame. With the history starting at the study start, the core's GARCH
run starts where research's does, so the parity is exact, not bounded. No
loss is computed. Each check prints its maximum relative error, so gate 2
reports the measured agreement, not only that rtol 1e-12 held.

Both CSVs are read with pandas' ``round_trip`` float parser, so block 8's
parameters are the float64 values written. On 100,000 values drawn between
1e-6 and 1e-3 (the range of ω, RV and both forecasts), pandas 3.0.5's default
parser read 64 % of the ``%.17g`` fields back as another float64, up to
9.8e-13 off, next to the tolerance itself; ``round_trip`` read back every one.

The real-data tests read the pinned parquet. They run only locally at gate 2
and skip when the file is absent (CI, and any checkout without ``data/``);
a file with another SHA-256 fails them. A worktree has no ``data/``, so the
root comes from ``QUANT_BTC_PERP_ROOT``, and ``-s`` shows the printed errors::

    QUANT_BTC_PERP_ROOT=/path/to/data/perp/um pytest tests/test_vol1_serving_real.py -q -rs -s

The same check runs in CI on a synthetic walk-forward written through CSV the
way the recorded files were, so the comparison itself is tested before it
touches real data.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src
from scripts.vol1_prereg003_run import (
    EXPECTED_FILE_SHA256,
    INTERVAL,
    SYMBOL,
    file_sha256,
)
from src.data.perp_loader import load_perp_klines, perp_kline_path
from src.research.vol1_walkforward import (
    blocks_table,
    daily_table,
    evaluate,
    restrict_to_study,
    walk_forward,
)
from src.stats.realized import daily_realized
from src.utils.config import PATHS
from src.vol1_core.contract import forecast_both
from src.vol1_core.garch import GarchParams
from src.vol1_core.har import HarParams
from src.vol1_core.realized import daily_series
from tests.vol1_synthetic import SEED, STUDY_START, perp_frame, study_closes

REPO = Path(src.__file__).resolve().parent.parent
REPORTS = REPO / "reports"
BLOCKS_CSV = REPORTS / "vol1_prereg003_2026-10-22_blocks.csv"
DAILY_CSV = REPORTS / "vol1_prereg003_2026-10-22_daily.csv"

PERP_ROOT = Path(os.environ.get("QUANT_BTC_PERP_ROOT", str(PATHS.perp_data)))
PARQUET = perp_kline_path(SYMBOL, INTERVAL, PERP_ROOT)

BLOCK = 8
"""The block whose recorded forecasts are reproduced."""

RTOL = 1e-12
"""Same operations in the same order as research (tests/test_vol1_core.py)."""

ONE_DAY = pd.Timedelta(days=1)

real_data = pytest.mark.skipif(not PARQUET.is_file(), reason=f"no data at {PARQUET}")


def _arrays(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    hours = pd.DatetimeIndex(frame.index).tz_convert(None).to_numpy()
    return hours.astype("datetime64[h]"), frame["close"].to_numpy(dtype="float64")


def _read_csv(source: Path | io.StringIO) -> pd.DataFrame:
    """A recorded table, each float read back as the float64 written (docstring)."""
    return pd.read_csv(source, float_precision="round_trip")


def _as_csv(table: pd.DataFrame) -> pd.DataFrame:
    """A table read back from the CSV text the run script writes (%.17g)."""
    text = table.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    return _read_csv(io.StringIO(text))


def max_relative_error(actual: np.ndarray, desired: np.ndarray) -> float:
    """Largest ``|actual − desired| / |desired|`` where ``desired`` is finite and non-zero.

    Elsewhere ``assert_allclose`` with an rtol alone already requires equality
    (NaN with NaN, 0 with 0), so those entries carry no relative error.

    Args:
        actual: The core's values.
        desired: The reference values, of the same shape.

    Returns:
        The largest relative error, 0.0 when no entry qualifies.
    """
    keep = np.isfinite(desired) & (desired != 0.0)
    gap = np.abs(actual[keep] - desired[keep]) / np.abs(desired[keep])
    return float(gap.max(initial=0.0))


def _report(label: str, errors: dict[str, float]) -> None:
    # Printed for gate 2's PR (``-s``), the way the evidence tests report.
    measured = ", ".join(f"{name} {error:.3e}" for name, error in errors.items())
    print(f"\n=== EVIDENCE: {label}: max relative error {measured}")


def reproduce_block(
    frame: pd.DataFrame, blocks: pd.DataFrame, daily: pd.DataFrame, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """The core's forecasts at block ``k``'s recorded origins, and the recorded ones.

    Rows are selected by their ``origin`` within block ``k``'s origins
    (first target − 1 … last target − 1), after checking ``origin = target − 1``
    on every row of the table.

    Args:
        frame: The study's hourly frame.
        blocks: The ``_blocks.csv`` table.
        daily: The ``_daily.csv`` table.
        k: The block.

    Returns:
        ``(core, recorded)``, each of shape ``(n, 2)``: ``h_har`` and
        ``h_garch`` at the ``n`` rows where both were recorded.
    """
    targets = pd.to_datetime(daily["target"])
    origins = pd.to_datetime(daily["origin"])
    assert ((targets - origins) == ONE_DAY).all(), "a row's origin is not target − 1"

    (row,) = blocks.loc[blocks["k"] == k].itertuples(index=False)
    first = pd.Timestamp(row.first_target) - ONE_DAY
    last = pd.Timestamp(row.last_target) - ONE_DAY
    rows = daily.loc[(origins >= first) & (origins <= last)]
    assert (rows["block"] == k).all()
    rows = rows.loc[np.isfinite(rows["h_har"]) & np.isfinite(rows["h_garch"])]
    assert len(rows) > 0, f"block {k} has no row with both forecasts to compare"

    har = HarParams(
        beta=tuple(float(getattr(row, f"har_b{j}")) for j in range(4)),
        s2=float(row.har_s2),
    )
    garch = GarchParams(
        omega=float(row.garch_omega),
        alpha=float(row.garch_alpha),
        beta=float(row.garch_beta),
        nu=float(row.garch_nu),
    )
    hours, closes = _arrays(frame)
    core = []
    for origin in pd.to_datetime(rows["origin"]):
        end = np.datetime64(origin.date().isoformat() + "T23", "h")
        through = hours <= end
        result = forecast_both(har, garch, hours[through], closes[through])
        assert result.origin == origin.date()
        core.append((result.log_har_rv, result.garch_1_1_t))
    return np.array(core), rows[["h_har", "h_garch"]].to_numpy(dtype="float64")


def _assert_block_parity(core: np.ndarray, recorded: np.ndarray) -> None:
    _report(
        f"block {BLOCK}, {len(core)} origins",
        {
            "h_har": max_relative_error(core[:, 0], recorded[:, 0]),
            "h_garch": max_relative_error(core[:, 1], recorded[:, 1]),
        },
    )
    np.testing.assert_allclose(core, recorded, rtol=RTOL)


def _assert_daily_parity(frame: pd.DataFrame) -> None:
    research = daily_realized(frame)
    core = daily_series(*_arrays(frame))

    _report(
        f"daily series, {len(research)} days",
        {
            "rv": max_relative_error(core.rv, research["rv"].to_numpy()),
            "r": max_relative_error(core.r, research["r"].to_numpy()),
        },
    )
    np.testing.assert_array_equal(core.complete, research["complete"])
    np.testing.assert_allclose(core.rv, research["rv"], rtol=RTOL)
    np.testing.assert_allclose(core.r, research["r"], rtol=RTOL)


# --- CI: the check on a synthetic walk-forward ---------------------------------


@pytest.fixture(scope="module")
def synthetic() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = perp_frame(study_closes(np.random.default_rng(SEED)), start=STUDY_START)
    daily = daily_realized(frame)
    walk = walk_forward(daily)
    result = evaluate(walk, daily)
    return frame, _as_csv(blocks_table(walk, result)), _as_csv(daily_table(walk))


def test_the_block_check_reproduces_a_synthetic_walk_forward(
    synthetic: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    frame, blocks, daily = synthetic

    core, recorded = reproduce_block(frame, blocks, daily, BLOCK)

    assert len(core) > 80
    _assert_block_parity(core, recorded)


def test_the_daily_check_passes_on_the_synthetic_study(
    synthetic: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    frame, _, _ = synthetic

    _assert_daily_parity(frame)


def test_max_relative_error_skips_entries_that_must_be_equal() -> None:
    desired = np.array([2.0, 4.0, 0.0, np.nan])
    actual = np.array([2.0 * (1.0 + 1e-13), 4.0, 0.0, np.nan])

    error = max_relative_error(actual, desired)

    # rtol 1e-2: rounding 2(1 + 1e-13) to float64 moves the error by at most
    # one ulp of 2 relative to 2, 1.1e-16, about 1e-3 of the error itself.
    np.testing.assert_allclose(error, 1e-13, rtol=1e-2)


def test_the_round_trip_read_returns_every_float_written() -> None:
    values = np.random.default_rng(SEED).uniform(1e-6, 1e-3, 10_000)

    read = _as_csv(pd.DataFrame({"x": values}))["x"].to_numpy()

    np.testing.assert_array_equal(read, values)


def test_the_block_check_fails_on_a_shifted_origin(
    synthetic: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    frame, blocks, daily = synthetic
    shifted = daily.copy()
    shifted.loc[shifted.index[-1], "origin"] = shifted["target"].iloc[-1]

    with pytest.raises(AssertionError, match="origin is not target"):
        reproduce_block(frame, blocks, shifted, BLOCK)


# --- Gate 2: the real data ------------------------------------------------------


@pytest.fixture(scope="module")
def real_frame() -> pd.DataFrame:
    assert file_sha256(PARQUET) == EXPECTED_FILE_SHA256, f"{PARQUET} is not pinned"
    return restrict_to_study(load_perp_klines(SYMBOL, INTERVAL, PERP_ROOT))


@real_data
def test_core_daily_series_matches_daily_realized_on_the_real_frame(
    real_frame: pd.DataFrame,
) -> None:
    _assert_daily_parity(real_frame)


@real_data
def test_core_reproduces_the_recorded_block_8_forecasts(
    real_frame: pd.DataFrame,
) -> None:
    blocks = _read_csv(BLOCKS_CSV)
    daily = _read_csv(DAILY_CSV)

    core, recorded = reproduce_block(real_frame, blocks, daily, BLOCK)

    _assert_block_parity(core, recorded)
