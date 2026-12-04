"""Run PREREG-003 once on BTCUSDT and write the result.

Usage (from the repo root, at the approved commit, with a clean tree)::

    python -m scripts.vol1_prereg003_run [--data-root DATA_ROOT]
    python -m scripts.vol1_prereg003_run --tag rerun-1 --reason "why the rerun"

``--data-root`` lets a worktree read the main checkout's store; the pinned
file hash makes any root safe.

The script refuses, exits 2 and reads no data if:

- any of its files already exists (nothing is ever overwritten);
- an earlier result or attempt record exists in ``reports/`` and
  ``--tag``/``--reason`` are absent (a rerun on any day is logged with its
  reason);
- exactly one of ``--tag`` and ``--reason`` is given, or the tag is not
  ``rerun-<n>``;
- ``git status --porcelain`` is not empty, untracked files included, or the
  imported ``src`` is not this checkout's, so the recorded commit is the code
  that ran.

It then refuses, still before loading, if the parquet is missing or its
SHA-256 is not the pinned ``EXPECTED_FILE_SHA256``. Past that check, and
before any data is loaded, it creates the attempt record ``.attempt.json``
with exclusive create: the git SHA, code root, start time, tag, reason and
file SHA-256. The record is kept whatever happens next, so a run that is
refused after loading (the study window does not hold 26,304 bars) or that
crashes still leaves a trace, and its name matches the earlier-result check,
so every later run needs ``--tag`` and ``--reason``. All four output texts
are built before any of them is created; they are then created together with
exclusive create. Files share the stem ``vol1_prereg003_<UTC date>[_<tag>]``:
``.attempt.json``, ``.md`` (the report), ``_daily.csv``, ``_blocks.csv`` and
``.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import pandas as pd

import src
from src.data.perp_loader import load_perp_klines, perp_kline_path
from src.research.vol1_walkforward import (
    DATA_END,
    DATA_START,
    StudyDataError,
    blocks_table,
    content_sha256,
    daily_table,
    evaluate,
    render_report,
    restrict_to_study,
    result_payload,
    walk_forward,
)
from src.stats.realized import daily_realized
from src.utils.config import PATHS

logger = logging.getLogger(__name__)

SYMBOL = "BTCUSDT"
"""The one series PREREG-003 §1 admits."""

INTERVAL = "1h"
"""Kline interval (§1)."""

EXPECTED_FILE_SHA256 = (
    "b6335dac9c6c875e816ff00367bb7f1a97502ee52f5b4cc8b6475f9d94354490"
)
"""SHA-256 of the owner's ``data/perp/um/BTCUSDT/1h.parquet`` (run plan)."""

STEM = "vol1_prereg003"
"""Output file stem."""

TAG_PATTERN = re.compile(r"rerun-[1-9][0-9]*")
"""The only admissible ``--tag``: ``rerun-<n>``."""

REFUSED = 2
"""Exit code of a refused run."""

PACKAGES = ("numpy", "pandas", "scipy", "statsmodels", "arch", "pandera", "pyarrow")
"""Package versions recorded with the run."""

_HASH_CHUNK = 1 << 20

GitFn = Callable[[Sequence[str]], str]


def output_paths(out_dir: Path, run_date: date, tag: str | None) -> dict[str, Path]:
    """The attempt record and the four output paths of a run.

    Args:
        out_dir: Directory of the outputs (``reports/``).
        run_date: UTC date at the start of the run.
        tag: Rerun tag, or None.

    Returns:
        Paths keyed ``attempt``, ``report``, ``daily``, ``blocks`` and
        ``json``. Both JSON names match ``vol1_prereg003_*.json``, the
        earlier-run check.
    """
    stem = f"{STEM}_{run_date.isoformat()}" + (f"_{tag}" if tag else "")
    return {
        "attempt": out_dir / f"{stem}.attempt.json",
        "report": out_dir / f"{stem}.md",
        "daily": out_dir / f"{stem}_daily.csv",
        "blocks": out_dir / f"{stem}_blocks.csv",
        "json": out_dir / f"{stem}.json",
    }


def code_root() -> Path:
    """The checkout whose ``src`` package this process imported."""
    return Path(src.__file__).resolve().parent.parent


def refusal_reasons(
    paths: dict[str, Path],
    *,
    tag: str | None,
    reason: str | None,
    git_status: str,
    earlier: Sequence[Path] = (),
    imported_from: Path | None = None,
    repo: Path | None = None,
) -> list[str]:
    """Why the run must not start; empty when it may.

    Args:
        paths: The run's attempt record and output paths.
        tag: ``--tag``.
        reason: ``--reason``.
        git_status: Output of ``git status --porcelain``, untracked included.
        earlier: Result and attempt JSON files already in the output
            directory.
        imported_from: :func:`code_root` of this process.
        repo: The repository the run records.

    Returns:
        One message per reason, each starting with a fixed label.
    """
    reasons = [f"output exists: {p}" for p in paths.values() if p.exists()]
    if earlier and tag is None:
        names = ", ".join(p.name for p in earlier)
        reasons.append(
            f"an earlier run exists: {names}; a rerun needs --tag and --reason"
        )
    if (tag is None) != (reason is None):
        reasons.append("--tag and --reason go together: give both for a rerun")
    if tag is not None and not TAG_PATTERN.fullmatch(tag):
        reasons.append(f"--tag must look like rerun-N: got {tag!r}")
    if git_status.strip():
        reasons.append(f"working tree is not clean: {git_status.strip()!r}")
    if (
        imported_from is not None
        and repo is not None
        and imported_from != repo.resolve()
    ):
        reasons.append(
            f"code is not from this checkout: src imported from {imported_from}, "
            f"repo is {repo.resolve()}"
        )
    return reasons


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, read in 1 MiB chunks.

    Args:
        path: The file.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _git_in(repo: Path) -> GitFn:
    def git(args: Sequence[str]) -> str:
        done = subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        )
        return done.stdout

    return git


def write_all_new(texts: dict[Path, str]) -> None:
    """Create every file exclusively, then write them; all or nothing on a clash.

    All files are opened with mode ``"x"`` before any byte is written. If one
    already exists, the files this call just created (still empty) are
    removed and ``FileExistsError`` propagates, so no partial set is left.

    Args:
        texts: Text per path, written as UTF-8 with LF line endings.

    Raises:
        FileExistsError: If any path exists.
    """
    created: list[Path] = []
    with contextlib.ExitStack() as stack:
        handles = []
        try:
            for path in texts:
                handles.append(
                    stack.enter_context(path.open("x", encoding="utf-8", newline="\n"))
                )
                created.append(path)
        except FileExistsError:
            stack.close()
            for path in created:
                path.unlink()
            raise
        for handle, text in zip(handles, texts.values(), strict=True):
            handle.write(text)


def _json(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def _csv(frame: pd.DataFrame) -> str:
    text: str = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n")
    return text


def _relative(path: Path, base: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(base.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def run(
    *,
    repo: Path,
    out_dir: Path,
    data_root: Path | None = None,
    tag: str | None = None,
    reason: str | None = None,
    expected_file_sha256: str = EXPECTED_FILE_SHA256,
    git: GitFn | None = None,
    now: Callable[[], datetime] | None = None,
) -> int:
    """Run PREREG-003 once and write its attempt record and four outputs.

    The attempt record is created after every check that reads no data and
    before the data is loaded, and it is kept on success and on failure.

    Args:
        repo: Repository root, for git and the code check.
        out_dir: Directory of the outputs.
        data_root: Perp store root; ``PATHS.perp_data`` by default.
        tag: Rerun tag.
        reason: Why the rerun was needed.
        expected_file_sha256: The parquet's pinned SHA-256.
        git: Runs a git command and returns its stdout (tests pass a stub).
        now: The clock (tests pass a fixed one).

    Returns:
        0 when the outputs are written, ``REFUSED`` when the run is refused.

    Raises:
        FileExistsError: If the attempt record or an output appears after the
            refusal checks.
    """
    git = git if git is not None else _git_in(repo)
    started = (now if now is not None else lambda: datetime.now(UTC))()
    clock = time.perf_counter()
    paths = output_paths(out_dir, started.date(), tag)
    imported_from = code_root()

    reasons = refusal_reasons(
        paths,
        tag=tag,
        reason=reason,
        git_status=git(["status", "--porcelain"]),
        earlier=sorted(out_dir.glob(f"{STEM}_*.json")),
        imported_from=imported_from,
        repo=repo,
    )
    if reasons:
        for message in reasons:
            logger.error("refused: %s", message)
        return REFUSED
    git_sha = git(["rev-parse", "HEAD"]).strip()

    root = data_root if data_root is not None else PATHS.perp_data
    parquet = perp_kline_path(SYMBOL, INTERVAL, root)
    if not parquet.is_file():
        logger.error("refused: no data file at %s", parquet)
        return REFUSED
    file_hash = file_sha256(parquet)
    if file_hash != expected_file_sha256:
        logger.error(
            "refused: %s has SHA-256 %s, expected %s",
            parquet,
            file_hash,
            expected_file_sha256,
        )
        return REFUSED
    attempt = {
        "git_sha": git_sha,
        "code_root": imported_from.as_posix(),
        "started_utc": started.isoformat(timespec="seconds"),
        "tag": tag,
        "reason": reason,
        "file_sha256": file_hash,
    }
    write_all_new({paths["attempt"]: _json(attempt)})
    logger.info("attempt recorded in %s", paths["attempt"])
    try:
        frame = restrict_to_study(load_perp_klines(SYMBOL, INTERVAL, root))
    except StudyDataError as error:
        logger.error("refused: %s", error)
        return REFUSED

    daily = daily_realized(frame)
    walk = walk_forward(daily)
    result = evaluate(walk, daily)
    payload = result_payload(result, walk, daily)
    payload |= {
        "git_sha": attempt["git_sha"],
        "code_root": attempt["code_root"],
        "tag": tag,
        "reason": reason,
        "data": {
            "root": _relative(root, repo),
            "file": parquet.relative_to(root).as_posix(),
            "file_sha256": file_hash,
            "content_sha256": content_sha256(frame),
            "n_bars": len(frame),
            "start": DATA_START.isoformat(),
            "end": DATA_END.isoformat(),
        },
        "outputs": {key: _relative(path, repo) for key, path in paths.items()},
        "run": {
            "started_utc": attempt["started_utc"],
            "seconds": time.perf_counter() - clock,
            "python": platform.python_version(),
            "packages": {name: metadata.version(name) for name in PACKAGES},
        },
    }
    texts = {
        paths["json"]: _json(payload),
        paths["daily"]: _csv(daily_table(walk)),
        paths["blocks"]: _csv(blocks_table(walk, result)),
        paths["report"]: render_report(payload),
    }
    write_all_new(texts)
    logger.info(
        "wrote %s (%.1f s): %s",
        paths["report"],
        payload["run"]["seconds"],
        result.sentence,
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments and run from the repository root.

    Args:
        argv: Command-line arguments; ``sys.argv[1:]`` by default.

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tag", help="rerun tag, rerun-<n> (needs --reason)")
    parser.add_argument("--reason", help="why the rerun was needed (needs --tag)")
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="perp store root (default: data/perp/um under this checkout); "
        "the parquet's SHA-256 is checked either way",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    repo = Path(__file__).resolve().parents[1]
    return run(
        repo=repo,
        out_dir=repo / "reports",
        data_root=args.data_root,
        tag=args.tag,
        reason=args.reason,
    )


if __name__ == "__main__":
    sys.exit(main())
