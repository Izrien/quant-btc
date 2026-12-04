"""The mypy pre-commit hook: which interpreter runs ``mypy src``.

``scripts/hooks/mypy_src.sh`` must run mypy with the checkout's venv whether or
not that venv is active, and never with whatever ``mypy`` or ``python`` comes
first on PATH. With no venv active, PATH can hold another Python's mypy, which
would check ``src/`` against that Python's packages.

Each launcher test builds a scratch repository whose venv interpreter is a stub
that records how it was called, so nothing here runs mypy. The launcher tests
need ``sh`` and ``git``; Git for Windows provides both.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
LAUNCHER = REPO / "scripts" / "hooks" / "mypy_src.sh"
CONFIG = REPO / ".pre-commit-config.yaml"

SH = shutil.which("sh")
needs_sh = pytest.mark.skipif(SH is None, reason="needs sh (Git Bash on Windows)")

RECORD_ENV = "MYPY_HOOK_RECORD"
"""Where a stub interpreter writes ``$0`` and its arguments, one per line."""

STUB = '#!/bin/sh\nprintf \'%s\\n\' "$0" "$@" > "$MYPY_HOOK_RECORD"\n'

IDENTITY = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _env(**extra: str) -> dict[str, str]:
    """This process's environment without any venv or git state, plus ``extra``.

    Dropping ``GIT_*`` keeps a run inside a git hook (where git sets
    ``GIT_INDEX_FILE`` and the like) from pointing the scratch repository's git
    at the real one.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if k != "VIRTUAL_ENV" and not k.startswith("GIT_")
    }
    env.update(extra)
    return env


def _git(cwd: Path, *args: str, stdin: str | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(cwd), *args],
        input=stdin,
        capture_output=True,
        text=True,
        check=True,
        env=_env(**IDENTITY),
    )
    return done.stdout.strip()


def _stub_venv(root: Path) -> Path:
    """A venv at ``root`` whose ``bin/python`` records its call."""
    python = root / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text(STUB, encoding="utf-8", newline="\n")
    python.chmod(0o755)
    return python


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A scratch repository with one empty commit, made without running hooks."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    tree = _git(root, "mktree", stdin="")
    commit = _git(root, "commit-tree", tree, "-m", "init")
    _git(root, "update-ref", "HEAD", commit)
    return root


def _run_hook(
    cwd: Path, record: Path, **extra: str
) -> subprocess.CompletedProcess[str]:
    assert SH is not None
    return subprocess.run(
        [SH, LAUNCHER.as_posix()],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
        env=_env(**{RECORD_ENV: record.as_posix()}, **extra),
    )


def _called(record: Path) -> tuple[Path, list[str]]:
    executable, *args = record.read_text(encoding="utf-8").splitlines()
    return Path(executable), args


# --- The launcher ---------------------------------------------------------------


@needs_sh
def test_the_checkouts_venv_runs_mypy_src_when_no_venv_is_active(
    repo: Path, tmp_path: Path
) -> None:
    stub = _stub_venv(repo / ".venv")
    record = tmp_path / "record.txt"

    done = _run_hook(repo, record)

    assert done.returncode == 0, done.stderr
    executable, args = _called(record)
    assert executable.samefile(stub) and args == ["-m", "mypy", "src"]


@needs_sh
def test_an_active_venv_comes_before_the_checkouts(repo: Path, tmp_path: Path) -> None:
    _stub_venv(repo / ".venv")
    active = _stub_venv(tmp_path / "active-venv")
    record = tmp_path / "record.txt"

    # str() keeps Windows' backslashes, as an activated venv sets them.
    done = _run_hook(repo, record, VIRTUAL_ENV=str(tmp_path / "active-venv"))

    assert done.returncode == 0, done.stderr
    executable, _ = _called(record)
    assert executable.samefile(active)


@needs_sh
def test_a_worktree_without_a_venv_uses_the_main_checkouts(
    repo: Path, tmp_path: Path
) -> None:
    stub = _stub_venv(repo / ".venv")
    worktree = tmp_path / "worktree"
    _git(repo, "worktree", "add", "-q", "--detach", str(worktree), "HEAD")
    record = tmp_path / "record.txt"

    done = _run_hook(worktree, record)

    assert done.returncode == 0, done.stderr
    executable, _ = _called(record)
    assert executable.samefile(stub)


@needs_sh
def test_no_venv_fails_closed_without_trying_path(repo: Path, tmp_path: Path) -> None:
    # A python and a mypy first on PATH, as a global install would be.
    on_path = tmp_path / "on-path"
    on_path.mkdir()
    for name in ("python", "mypy"):
        (on_path / name).write_text(STUB, encoding="utf-8", newline="\n")
        (on_path / name).chmod(0o755)
    record = tmp_path / "record.txt"

    done = _run_hook(
        repo, record, PATH=os.pathsep.join([str(on_path), os.environ["PATH"]])
    )

    assert done.returncode == 1
    assert "no venv found" in done.stderr
    assert not record.exists()


# --- The pre-commit configuration ---------------------------------------------


def _mypy_hook() -> dict[str, Any]:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    (hook,) = [
        h
        for r in config["repos"]
        if r["repo"] == "local"
        for h in r["hooks"]
        if h["id"] == "mypy-src"
    ]
    return dict(hook)


def test_the_mypy_hook_runs_the_launcher_once_as_a_system_hook() -> None:
    hook = _mypy_hook()

    assert hook["language"] == "system"
    assert hook["entry"] == "sh scripts/hooks/mypy_src.sh"
    assert hook["pass_filenames"] is False  # one run of `mypy src`, not per file


def test_the_mypy_hook_triggers_on_python_files_under_src() -> None:
    hook = _mypy_hook()

    assert hook["types"] == ["python"] and hook["files"] == "^src/"
