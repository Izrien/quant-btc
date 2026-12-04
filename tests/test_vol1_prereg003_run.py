"""The one-shot PREREG-003 run script: refusals and outputs.

Every run here uses a synthetic parquet under ``tmp_path`` and a stub git; the
real store under ``data/`` is never opened.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import scripts.vol1_prereg003_run as script
import src
import src.research.vol1_walkforward as wf
from scripts.vol1_prereg003_run import (
    EXPECTED_FILE_SHA256,
    file_sha256,
    main,
    output_paths,
    refusal_reasons,
    run,
    write_all_new,
)
from tests.vol1_synthetic import SEED, STUDY_START, perp_frame, study_closes

RUN_DAY = datetime(2026, 10, 22, 9, 30, tzinfo=UTC)
REPO = Path(src.__file__).resolve().parent.parent
"""The checkout under test: the code check passes only for this ``repo``."""

ATTEMPT = "vol1_prereg003_2026-10-22.attempt.json"
"""The attempt record of an untagged run on ``RUN_DAY``."""


@dataclass
class _Git:
    """A stub for ``git``: fixed status and HEAD, and a record of the calls."""

    status: str = ""
    head: str = "0123456789abcdef0123456789abcdef01234567"
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def __call__(self, args: Sequence[str]) -> str:
        self.calls.append(tuple(args))
        if args[0] == "status":
            # Plain porcelain: untracked files must count.
            assert tuple(args) == ("status", "--porcelain"), args
            return self.status
        if args[0] == "rev-parse":
            return self.head + "\n"
        raise AssertionError(f"unexpected git call {args}")


def _synthetic_store(root: Path, drop_bar: int | None = None) -> Path:
    path = root / "BTCUSDT" / "1h.parquet"
    path.parent.mkdir(parents=True)
    frame = perp_frame(study_closes(np.random.default_rng(SEED)), start=STUDY_START)
    if drop_bar is not None:
        frame = frame.drop(frame.index[drop_bar])
    frame.index.name = "open_time"
    frame.to_parquet(path, engine="pyarrow")
    return path


def _run(tmp_path: Path, **overrides: Any) -> int:
    """``run`` on this checkout with a stub git and a fixed clock."""
    kwargs: dict[str, Any] = {
        "repo": REPO,
        "out_dir": tmp_path,
        "data_root": tmp_path / "no-such-store",
        "git": _Git(),
        "now": lambda: RUN_DAY,
    }
    kwargs.update(overrides)
    code: int = run(**kwargs)
    return code


def _refused_for(caplog: pytest.LogCaptureFixture, label: str) -> bool:
    return any(
        r.levelno == logging.ERROR and r.getMessage().startswith(f"refused: {label}")
        for r in caplog.records
    )


def _store_and_reports(tmp_path: Path) -> dict[str, Any]:
    """``run`` arguments for a synthetic store that passes every check."""
    store = _synthetic_store(tmp_path / "store")
    out = tmp_path / "reports"
    out.mkdir()
    return {
        "out_dir": out,
        "data_root": tmp_path / "store",
        "expected_file_sha256": file_sha256(store),
    }


def _raising(error: Exception) -> Callable[..., Any]:
    def fit(*args: Any, **kwargs: Any) -> Any:
        raise error

    return fit


def test_the_pinned_file_hash_is_the_owners_store() -> None:
    assert EXPECTED_FILE_SHA256 == (
        "b6335dac9c6c875e816ff00367bb7f1a97502ee52f5b4cc8b6475f9d94354490"
    )


def test_output_paths_share_one_dated_stem(tmp_path: Path) -> None:
    plain = output_paths(tmp_path, date(2026, 10, 22), tag=None)
    tagged = output_paths(tmp_path, date(2026, 10, 22), tag="rerun-1")

    assert sorted(p.name for p in plain.values()) == [
        ATTEMPT,
        "vol1_prereg003_2026-10-22.json",
        "vol1_prereg003_2026-10-22.md",
        "vol1_prereg003_2026-10-22_blocks.csv",
        "vol1_prereg003_2026-10-22_daily.csv",
    ]
    assert tagged["report"].name == "vol1_prereg003_2026-10-22_rerun-1.md"


@pytest.mark.parametrize(
    ("status", "tag", "reason", "existing", "earlier", "imported", "expected"),
    [
        ("", None, None, False, False, REPO, []),
        (
            " M src/models/har.py\n",
            None,
            None,
            False,
            False,
            REPO,
            ["working tree is not clean"],
        ),
        (
            "?? src/models/stray.py\n",
            None,
            None,
            False,
            False,
            REPO,
            ["working tree is not clean"],
        ),
        ("", "rerun-1", None, False, False, REPO, ["--tag and --reason go together"]),
        ("", None, "why", False, False, REPO, ["--tag and --reason go together"]),
        ("", "../x", "why", False, False, REPO, ["--tag must look like rerun-N"]),
        ("", "", "why", False, False, REPO, ["--tag must look like rerun-N"]),
        ("", None, None, True, False, REPO, ["output exists"]),
        ("", None, None, False, True, REPO, ["an earlier run exists"]),
        ("", "rerun-1", "why", False, True, REPO, []),
        (
            "",
            None,
            None,
            False,
            False,
            Path("/elsewhere"),
            ["code is not from this checkout"],
        ),
    ],
    ids=[
        "clean",
        "modified",
        "untracked",
        "tag-only",
        "reason-only",
        "path-tag",
        "empty-tag",
        "exists",
        "earlier-untagged",
        "earlier-tagged",
        "foreign-src",
    ],
)
def test_refusal_reasons(
    tmp_path: Path,
    status: str,
    tag: str | None,
    reason: str | None,
    existing: bool,
    earlier: bool,
    imported: Path,
    expected: list[str],
) -> None:
    paths = output_paths(tmp_path, date(2026, 10, 22), tag=tag or None)
    if existing:
        paths["json"].write_text("{}", encoding="utf-8")
    previous = [tmp_path / "vol1_prereg003_2026-10-20.json"] if earlier else []

    reasons = refusal_reasons(
        paths,
        tag=tag,
        reason=reason,
        git_status=status,
        earlier=previous,
        imported_from=imported,
        repo=REPO,
    )

    assert [r.split(":")[0] for r in reasons] == expected


def test_main_refuses_an_unpaired_tag_without_reading_data(tmp_path: Path) -> None:
    code = main(["--tag", "rerun-1", "--data-root", str(tmp_path / "no-such-store")])

    assert code == 2


def test_file_hash_is_sha256_of_the_bytes(tmp_path: Path) -> None:
    path = tmp_path / "abc.bin"
    path.write_bytes(b"abc")

    assert file_sha256(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_an_existing_output_refuses_before_any_data_is_opened(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output_paths(tmp_path, RUN_DAY.date(), tag=None)["daily"].write_text(
        "", encoding="utf-8"
    )

    code = _run(tmp_path)  # data_root does not exist: opening it would raise

    assert code == 2 and _refused_for(caplog, "output exists")


def test_an_earlier_result_refuses_an_untagged_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "vol1_prereg003_2026-10-20.json").write_text("{}", encoding="utf-8")

    code = _run(tmp_path)

    assert code == 2 and _refused_for(caplog, "an earlier run exists")


def test_an_untracked_file_refuses_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code = _run(tmp_path, git=_Git(status="?? src/research/extra.py\n"))

    assert code == 2 and _refused_for(caplog, "working tree is not clean")


def test_code_from_another_checkout_refuses_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code = _run(tmp_path, repo=tmp_path)

    assert code == 2 and _refused_for(caplog, "code is not from this checkout")


def test_a_missing_data_file_refuses_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code = _run(tmp_path)

    assert code == 2 and _refused_for(caplog, "no data file")


def test_a_file_hash_mismatch_refuses_before_loading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _synthetic_store(tmp_path / "store")

    def never(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise AssertionError("the parquet was loaded before its hash was checked")

    monkeypatch.setattr(script, "load_perp_klines", never)

    code = _run(tmp_path, data_root=tmp_path / "store")

    assert code == 2 and _refused_for(caplog, str(tmp_path / "store" / "BTCUSDT"))
    assert not list(tmp_path.glob("vol1_prereg003_*"))


def test_a_bar_count_other_than_26304_refuses_the_run(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = _synthetic_store(tmp_path / "store", drop_bar=10_000)

    code = _run(
        tmp_path,
        data_root=tmp_path / "store",
        expected_file_sha256=file_sha256(store),  # the hash passes; the count does not
    )

    assert code == 2 and _refused_for(caplog, "26,303 bars")
    # The data were read, so the attempt is on record.
    assert [p.name for p in tmp_path.glob("vol1_prereg003_*")] == [ATTEMPT]


def test_write_all_new_leaves_nothing_when_one_path_exists(tmp_path: Path) -> None:
    first, second = tmp_path / "a.txt", tmp_path / "b.txt"
    second.write_text("already here", encoding="utf-8")

    with pytest.raises(FileExistsError):
        write_all_new({first: "new", second: "new"})

    assert not first.exists()
    assert second.read_text(encoding="utf-8") == "already here"


def test_an_output_appearing_mid_run_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _synthetic_store(tmp_path / "store")
    paths = output_paths(tmp_path, RUN_DAY.date(), tag=None)
    real = script.walk_forward

    def racing(daily: pd.DataFrame) -> Any:
        paths["report"].write_text("written by someone else", encoding="utf-8")
        return real(daily)

    monkeypatch.setattr(script, "walk_forward", racing)

    with pytest.raises(FileExistsError):
        _run(
            tmp_path,
            data_root=tmp_path / "store",
            expected_file_sha256=file_sha256(store),
        )

    assert paths["report"].read_text(encoding="utf-8") == "written by someone else"
    assert not any(paths[key].exists() for key in ("json", "daily", "blocks"))


def test_a_run_writes_four_outputs_and_reruns_need_a_tag(tmp_path: Path) -> None:
    store = _synthetic_store(tmp_path / "store")
    out = tmp_path / "reports"
    out.mkdir()
    git = _Git()
    common: dict[str, Any] = {
        "out_dir": out,
        "data_root": tmp_path / "store",
        "git": git,
        "expected_file_sha256": file_sha256(store),
    }

    first = _run(tmp_path, **common)
    second = _run(tmp_path, **common)
    later_untagged = _run(tmp_path, **common, now=lambda: RUN_DAY.replace(day=23))
    rerun = _run(tmp_path, **common, tag="rerun-1", reason="test rerun")

    assert (first, second, later_untagged, rerun) == (0, 2, 2, 0)
    paths = output_paths(out, RUN_DAY.date(), tag=None)
    assert all(b"\r\n" not in p.read_bytes() for p in paths.values())
    payload = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert payload["git_sha"] == git.head
    assert payload["code_root"] == REPO.as_posix()
    assert payload["data"]["file"] == "BTCUSDT/1h.parquet"
    assert payload["data"]["file_sha256"] == file_sha256(store)
    assert payload["data"]["n_bars"] == 26_304
    assert len(payload["data"]["content_sha256"]) == 64
    assert payload["test"]["T"] == 731
    assert set(payload["reported"]) >= {
        "per_model",
        "vr",
        "vr_penalty",
        "counts",
        "robust",
    }
    report = paths["report"].read_text(encoding="utf-8")
    assert payload["test"]["sentence"] in report
    assert git.head in report and file_sha256(store) in report
    assert f"`{payload['outputs']['report']}` at `{git.head[:12]}`" in report
    assert payload["outputs"]["report"].endswith("vol1_prereg003_2026-10-22.md")
    daily_lines = paths["daily"].read_text(encoding="utf-8").splitlines()
    assert len(daily_lines) == 1 + 731
    tagged = json.loads(
        output_paths(out, RUN_DAY.date(), tag="rerun-1")["json"].read_text(
            encoding="utf-8"
        )
    )
    assert (tagged["tag"], tagged["reason"]) == ("rerun-1", "test rerun")


# --- The attempt record ---------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "raised"),
    [
        # Anything but ValueError or LinAlgError aborts inside walk_forward.
        (KeyError("a bug, not a failed fit"), "a bug"),
        # Owner's answer 3: every block drops, so H1 is undefined.
        (ValueError("every GARCH fit fails"), "T = 0"),
    ],
    ids=["aborting-exception", "every-block-drops"],
)
def test_a_crashed_run_leaves_exactly_its_attempt_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception, raised: str
) -> None:
    common = _store_and_reports(tmp_path)
    monkeypatch.setattr(wf, "fit_garch_t", _raising(error))

    with pytest.raises(type(error), match=raised):
        _run(tmp_path, **common)

    assert [p.name for p in common["out_dir"].iterdir()] == [ATTEMPT]


def test_the_run_after_a_crash_needs_a_tag_and_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    common = _store_and_reports(tmp_path)
    monkeypatch.setattr(wf, "fit_garch_t", _raising(KeyError("a bug")))
    with pytest.raises(KeyError):
        _run(tmp_path, **common)
    monkeypatch.undo()  # the bug is fixed; the next day's run would now succeed

    code = _run(tmp_path, **common, now=lambda: RUN_DAY.replace(day=23))

    assert code == 2 and _refused_for(caplog, "an earlier run exists")


def test_a_completed_run_keeps_an_attempt_record_matching_its_result(
    tmp_path: Path,
) -> None:
    common = _store_and_reports(tmp_path)
    out = common["out_dir"]

    code = _run(tmp_path, **common, tag="rerun-1", reason="kept on success")

    assert code == 0
    attempt_path = out / "vol1_prereg003_2026-10-22_rerun-1.attempt.json"
    assert b"\r\n" not in attempt_path.read_bytes()
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    payload = json.loads(
        output_paths(out, RUN_DAY.date(), tag="rerun-1")["json"].read_text(
            encoding="utf-8"
        )
    )
    assert attempt == {
        "git_sha": payload["git_sha"],
        "code_root": payload["code_root"],
        "started_utc": payload["run"]["started_utc"],
        "tag": "rerun-1",
        "reason": "kept on success",
        "file_sha256": payload["data"]["file_sha256"],
    }
