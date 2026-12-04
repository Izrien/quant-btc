"""The served fit: refusals, §4's rule, the MLflow round trip and the export.

Every run here reads a synthetic parquet shaped like the study and writes a
temporary SQLite MLflow store; nothing touches ``data/`` or the network
(``tests/conftest.py`` turns MLflow's telemetry off). Most runs replace the
two estimators with fixed fits, real :class:`HarFit` and :class:`GarchTFit`
instances, so a test controls exactly what is served; one runs the real
estimators end to end.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import scripts.vol1_serving_fit as script
import src
from scripts.vol1_prereg003_run import file_sha256
from scripts.vol1_serving_fit import (
    AS_OF,
    GARCH_NAME,
    HAR_NAME,
    SERVED_CUTOFF,
    STORE_DB,
    Registered,
    export_served,
    output_paths,
    run,
    store_client,
)
from src.api.artifact import load_served_models
from src.models.garch_t import GarchTFit
from src.models.har import HarFit
from tests.vol1_synthetic import SEED, STUDY_START, perp_frame, study_closes

RUN_DAY = datetime(2026, 10, 23, 9, 30, tzinfo=UTC)
REPO = Path(src.__file__).resolve().parent.parent
"""The checkout under test: the code check passes only for this ``repo``."""

SCRIPT = REPO / "scripts" / "vol1_serving_fit.py"

HAR_FIT = HarFit(
    beta=(-0.6, 0.35, 0.35, 0.22), s2=0.25, n_obs=1_065, windows=(1, 7, 30)
)
GARCH_FIT = GarchTFit(
    omega=3e-5,
    alpha=0.08,
    beta=0.88,
    nu=5.0,
    converged=True,
    n_lik=991,
    loglik=2_500.5,
    status=0,
    message="Optimization terminated successfully",
    start=(3e-5, 0.08, 0.88, 5.0),
    start_from_arch=True,
    n_starts=49,
    n_starts_ok=47,
    loglik_spread=0.0123,
)


@dataclass
class _Git:
    """A stub for ``git``: fixed status and HEAD, and a record of the calls."""

    status: str = ""
    head: str = "0123456789abcdef0123456789abcdef01234567"
    calls: list[tuple[str, ...]] = field(default_factory=list)

    def __call__(self, args: Sequence[str]) -> str:
        self.calls.append(tuple(args))
        if args[0] == "status":
            assert tuple(args) == ("status", "--porcelain"), args
            return self.status
        if args[0] == "rev-parse":
            return self.head + "\n"
        raise AssertionError(f"unexpected git call {args}")


@dataclass
class _Layout:
    """Where one test's run reads and writes."""

    data_root: Path
    store_root: Path
    reports: Path
    artifact: Path
    file_hash: str


@pytest.fixture(scope="module")
def parquet_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("store")
    path = root / "BTCUSDT" / "1h.parquet"
    path.parent.mkdir(parents=True)
    frame = perp_frame(study_closes(np.random.default_rng(SEED)), start=STUDY_START)
    frame.index.name = "open_time"
    frame.to_parquet(path, engine="pyarrow")
    return root


@pytest.fixture
def layout(tmp_path: Path, parquet_dir: Path) -> _Layout:
    reports = tmp_path / "reports"
    reports.mkdir()
    return _Layout(
        data_root=parquet_dir,
        store_root=tmp_path / "mlflow",
        reports=reports,
        artifact=tmp_path / "artifacts" / "vol1_models.json",
        file_hash=file_sha256(parquet_dir / "BTCUSDT" / "1h.parquet"),
    )


def _fixed(fit: Any) -> Callable[[pd.DataFrame, date], Any]:
    def fitter(daily: pd.DataFrame, cutoff: date) -> Any:
        assert cutoff == SERVED_CUTOFF  # every study day, nothing after
        return fit

    return fitter


def _raising(error: Exception) -> Callable[..., Any]:
    def fitter(*args: Any, **kwargs: Any) -> Any:
        raise error

    return fitter


@pytest.fixture
def fixed_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(script, "fit_har", _fixed(HAR_FIT))
    monkeypatch.setattr(script, "fit_garch_t", _fixed(GARCH_FIT))


def _run(layout: _Layout, **overrides: Any) -> int:
    kwargs: dict[str, Any] = {
        "repo": REPO,
        "store_root": layout.store_root,
        "data_root": layout.data_root,
        "reports": layout.reports,
        "artifact": layout.artifact,
        "expected_file_sha256": layout.file_hash,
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


def _never_load(monkeypatch: pytest.MonkeyPatch) -> None:
    def never(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise AssertionError("the data were loaded although the run was refused")

    monkeypatch.setattr(script, "load_perp_klines", never)


# --- A served run -------------------------------------------------------------


@pytest.mark.usefixtures("fixed_fits")
def test_a_run_registers_version_1_and_exports_what_the_registry_holds(
    layout: _Layout,
) -> None:
    code = _run(layout)

    assert code == 0
    served = load_served_models(layout.artifact)
    assert b"\r\n" not in layout.artifact.read_bytes()
    har, garch = served.models.log_har_rv, served.models.garch_1_1_t
    assert (har.registry_version, garch.registry_version) == (1, 1)
    assert (har.as_of, har.cutoff) == (AS_OF, SERVED_CUTOFF)
    assert (har.beta, har.s2, har.n_obs) == (HAR_FIT.beta, HAR_FIT.s2, HAR_FIT.n_obs)
    assert (garch.omega, garch.alpha, garch.beta, garch.nu) == (
        GARCH_FIT.omega,
        GARCH_FIT.alpha,
        GARCH_FIT.beta,
        GARCH_FIT.nu,
    )
    assert served.git_sha == _Git().head
    assert served.data.file_sha256 == layout.file_hash
    assert served.data.n_bars == 26_304
    client = store_client(layout.store_root)
    assert client.get_model_version(HAR_NAME, "1").run_id == served.mlflow_run_id
    assert client.get_model_version(GARCH_NAME, "1").run_id == served.mlflow_run_id


@pytest.mark.usefixtures("fixed_fits")
def test_the_run_logs_the_params_metrics_and_tags_of_the_plan(layout: _Layout) -> None:
    _run(layout)
    served = load_served_models(layout.artifact)

    data = store_client(layout.store_root).get_run(served.mlflow_run_id).data

    assert data.params["cutoff"] == "2026-09-12"
    assert data.params["as_of"] == "2026-09-11"
    assert data.params["har_windows"] == "1,7,30"
    assert data.params["burn_in"] == "104"
    assert data.metrics["har_b3"] == HAR_FIT.beta[3]
    assert data.metrics["har_s2"] == HAR_FIT.s2
    assert data.metrics["garch_persistence"] == GARCH_FIT.persistence
    assert data.metrics["garch_boundary"] == 0.0
    assert data.metrics["garch_n_starts_ok"] == 47.0
    assert data.metrics["garch_loglik_spread"] == GARCH_FIT.loglik_spread
    assert data.tags["git_sha"] == _Git().head
    assert data.tags["file_sha256"] == layout.file_hash
    assert len(data.tags["content_sha256"]) == 64
    assert {"version.mlflow", "version.arch", "python"} <= set(data.tags)


@pytest.mark.usefixtures("fixed_fits")
def test_the_export_reads_back_what_was_registered(layout: _Layout) -> None:
    _run(layout)
    committed = load_served_models(layout.artifact)
    registered = Registered(committed.mlflow_run_id, 1, 1)

    exported = export_served(store_client(layout.store_root), registered)

    assert exported == committed


@pytest.mark.usefixtures("fixed_fits")
def test_the_run_reports_the_hashes_of_what_it_wrote(
    layout: _Layout, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)

    _run(layout)

    attempt = output_paths(layout.reports, RUN_DAY.date(), None)["attempt"]
    messages = [r.getMessage() for r in caplog.records]
    for path in (attempt, layout.artifact):
        line = f"sha256 {file_sha256(path)}  {path.stat().st_size} bytes"
        assert any(line in m for m in messages), line
    assert any(f"both record git SHA {_Git().head}" in m for m in messages)


@pytest.mark.usefixtures("fixed_fits")
def test_a_tagged_rerun_after_removing_the_artifact_registers_version_2(
    layout: _Layout,
) -> None:
    first = _run(layout)
    layout.artifact.unlink()  # in the repo, a reviewed commit removes it (ADR-014)

    rerun = _run(layout, tag="rerun-1", reason="test rerun")

    served = load_served_models(layout.artifact)
    assert (first, rerun) == (0, 0)
    assert served.models.log_har_rv.registry_version == 2
    assert served.models.garch_1_1_t.registry_version == 2


def test_the_real_estimators_produce_a_fit_the_service_accepts(
    layout: _Layout,
) -> None:
    # No fixed fits: fit_har and the 49-start fit_garch_t on the synthetic study.
    code = _run(layout)

    served = load_served_models(layout.artifact)
    assert code == 0
    assert served.models.garch_1_1_t.converged
    assert served.models.garch_1_1_t.n_starts in (48, 49)


# --- Refusals: nothing read, nothing written ----------------------------------


@pytest.mark.usefixtures("fixed_fits")
def test_a_registry_holding_the_names_refuses_an_untagged_run(
    layout: _Layout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert _run(layout) == 0
    layout.artifact.unlink()
    for attempt in layout.reports.iterdir():
        attempt.unlink()  # only the registry still says a run happened
    _never_load(monkeypatch)

    code = _run(layout)

    assert code == 2 and _refused_for(caplog, "the registry already holds")


def test_the_command_line_refuses_a_missing_store_root(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The only copy of the registry never lands in a checkout by
    # omission. The stub keeps a parser that accepts the omission from running.
    calls: list[dict[str, Any]] = []

    def never_run(**kwargs: Any) -> int:
        calls.append(kwargs)
        return 0

    monkeypatch.setattr(script, "run", never_run)

    with pytest.raises(SystemExit) as exit_info:
        script.main(["--data-root", "/elsewhere"])

    assert exit_info.value.code == 2 and calls == []
    assert "--store-root" in capsys.readouterr().err


def _artifact_exists(lay: _Layout) -> None:
    lay.artifact.parent.mkdir(parents=True)
    lay.artifact.write_text("{}", encoding="utf-8")


def _earlier_attempt(lay: _Layout) -> None:
    (lay.reports / "vol1_serving_fit_2026-10-22.attempt.json").write_text(
        "{}", encoding="utf-8"
    )


def _as_is(lay: _Layout) -> None:
    return None


@pytest.mark.parametrize(
    ("setup", "overrides", "label"),
    [
        (_artifact_exists, {}, "output exists"),
        (_earlier_attempt, {}, "an earlier run exists"),
        (_as_is, {"git": _Git(status="?? stray.py\n")}, "working tree is not clean"),
        (_as_is, {"tag": "rerun-1"}, "--tag and --reason go together"),
        (_as_is, {"repo": Path("/elsewhere")}, "code is not from this checkout"),
    ],
    ids=[
        "artifact-exists",
        "earlier-attempt",
        "dirty-tree",
        "tag-without-reason",
        "foreign-src",
    ],
)
def test_a_refused_run_reads_and_writes_nothing(
    layout: _Layout,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    setup: Callable[[_Layout], None],
    overrides: dict[str, Any],
    label: str,
) -> None:
    setup(layout)
    _never_load(monkeypatch)

    code = _run(layout, **overrides)

    assert code == 2 and _refused_for(caplog, label)
    assert not (layout.store_root / STORE_DB).exists()
    assert not list(layout.reports.glob("*_2026-10-23.attempt.json"))


def test_a_file_hash_mismatch_refuses_before_loading(
    layout: _Layout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _never_load(monkeypatch)

    code = _run(layout, expected_file_sha256="0" * 64)

    assert code == 2 and _refused_for(caplog, str(layout.data_root / "BTCUSDT"))
    assert not list(layout.reports.iterdir())


def test_a_missing_data_file_refuses_the_run(
    layout: _Layout, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    code = _run(layout, data_root=tmp_path / "no-such-store")

    assert code == 2 and _refused_for(caplog, "no data file")
    assert not list(layout.reports.iterdir())


def test_a_bar_count_other_than_26304_refuses_after_the_attempt_record(
    layout: _Layout, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    root = tmp_path / "short-store"
    path = root / "BTCUSDT" / "1h.parquet"
    path.parent.mkdir(parents=True)
    frame = perp_frame(study_closes(np.random.default_rng(SEED)), start=STUDY_START)
    frame = frame.drop(frame.index[10_000])
    frame.index.name = "open_time"
    frame.to_parquet(path, engine="pyarrow")

    code = _run(layout, data_root=root, expected_file_sha256=file_sha256(path))

    assert code == 2 and _refused_for(caplog, "26,303 bars")
    attempt = output_paths(layout.reports, RUN_DAY.date(), None)["attempt"]
    assert [p.name for p in layout.reports.iterdir()] == [attempt.name]
    assert not (layout.store_root / STORE_DB).exists()


@pytest.mark.usefixtures("fixed_fits")
def test_an_artifact_appearing_mid_run_is_not_overwritten(
    layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = script.export_served

    def racing(client: Any, registered: Registered) -> Any:
        layout.artifact.parent.mkdir(parents=True, exist_ok=True)
        layout.artifact.write_text("written by someone else", encoding="utf-8")
        return real(client, registered)

    monkeypatch.setattr(script, "export_served", racing)

    with pytest.raises(FileExistsError):
        _run(layout)

    assert layout.artifact.read_text(encoding="utf-8") == "written by someone else"


@pytest.mark.usefixtures("fixed_fits")
def test_a_failure_after_registration_reports_the_registry_and_blocks_reruns(
    layout: _Layout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(client: Any, registered: Registered) -> Any:
        raise RuntimeError("export failed")

    monkeypatch.setattr(script, "export_served", broken)

    with pytest.raises(RuntimeError, match="export failed"):
        _run(layout)
    rerun = _run(layout, now=lambda: RUN_DAY.replace(day=24))

    assert any(
        "failed after the first MLflow write" in r.getMessage()
        and f"'{HAR_NAME}': 1" in r.getMessage()
        and f"'{GARCH_NAME}': 1" in r.getMessage()
        for r in caplog.records
    )
    assert not layout.artifact.exists()
    assert rerun == 2 and _refused_for(caplog, "an earlier run exists")
    assert _refused_for(caplog, "the registry already holds")


# --- Fits that are not served: nothing reaches MLflow -------------------------


@pytest.mark.parametrize(
    ("har", "garch", "reason"),
    [
        (_raising(ValueError("rank deficient")), _fixed(GARCH_FIT), "HAR: ValueError"),
        (
            _fixed(replace(HAR_FIT, beta=(math.nan, 0.35, 0.35, 0.22))),
            _fixed(GARCH_FIT),
            "HAR: non-finite parameters",
        ),
        (
            _fixed(HAR_FIT),
            _fixed(replace(GARCH_FIT, converged=False)),
            "GARCH-t: no start converged",
        ),
        (
            _fixed(HAR_FIT),
            _raising(np.linalg.LinAlgError("singular")),
            "GARCH-t: LinAlgError",
        ),
    ],
    ids=["har-raises", "har-nan", "garch-not-converged", "garch-raises"],
)
def test_a_fit_section_4_drops_is_not_served(
    layout: _Layout,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    har: Callable[..., Any],
    garch: Callable[..., Any],
    reason: str,
) -> None:
    monkeypatch.setattr(script, "fit_har", har)
    monkeypatch.setattr(script, "fit_garch_t", garch)

    code = _run(layout)

    assert code == 1
    assert any(reason in r.getMessage() for r in caplog.records)
    assert not (layout.store_root / STORE_DB).exists()
    assert not layout.artifact.exists()
    attempt = output_paths(layout.reports, RUN_DAY.date(), None)["attempt"]
    assert attempt.exists()  # the data were read, so the attempt stays on record


def test_a_fit_the_loader_refuses_writes_nothing_to_mlflow(
    layout: _Layout, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # Converged, so §4 keeps it, but α + β exceeds 1 by more than the slack.
    beyond = replace(GARCH_FIT, alpha=0.1, beta=0.9 + 1e-8)
    monkeypatch.setattr(script, "fit_har", _fixed(HAR_FIT))
    monkeypatch.setattr(script, "fit_garch_t", _fixed(beyond))

    code = _run(layout)

    assert code == 1
    assert any("loader refuses" in r.getMessage() for r in caplog.records)
    assert not (layout.store_root / STORE_DB).exists()
    assert not layout.artifact.exists()


def test_a_fit_one_ulp_outside_a_box_bound_is_served(
    layout: _Layout, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What SLSQP can return for a fit research keeps (scipy gh-11403).
    edge = replace(GARCH_FIT, alpha=-float(np.spacing(1.0)), beta=0.95)
    monkeypatch.setattr(script, "fit_har", _fixed(HAR_FIT))
    monkeypatch.setattr(script, "fit_garch_t", _fixed(edge))

    code = _run(layout)

    assert code == 0
    assert load_served_models(layout.artifact).models.garch_1_1_t.alpha == edge.alpha


# --- Telemetry and the committed artifact -------------------------------------


def test_telemetry_is_switched_off_before_mlflow_is_imported() -> None:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    lines = {"setdefault": [], "mlflow": []}
    for node in tree.body:
        text = ast.unparse(node)
        if "os.environ.setdefault" in text:
            lines["setdefault"].append(node.lineno)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
            "mlflow"
        ):
            lines["mlflow"].append(node.lineno)

    assert len(lines["setdefault"]) == 2
    assert max(lines["setdefault"]) < min(lines["mlflow"])
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"


COMMITTED = REPO / "src" / "api" / "artifacts" / "vol1_models.json"
LOCAL_STORE = Path(os.environ.get("QUANT_BTC_MLFLOW_STORE", str(REPO)))
"""The gate-2 store: ``QUANT_BTC_MLFLOW_STORE``, else the repo root."""


@pytest.mark.skipif(
    not (COMMITTED.exists() and (LOCAL_STORE / STORE_DB).exists()),
    reason="needs the committed artifact and the local MLflow store of gate 2",
)
def test_committed_artifact_matches_the_local_registry() -> None:
    committed = load_served_models(COMMITTED)
    har, garch = committed.models.log_har_rv, committed.models.garch_1_1_t
    registered = Registered(
        committed.mlflow_run_id, har.registry_version, garch.registry_version
    )

    exported = export_served(store_client(LOCAL_STORE), registered)

    assert exported == committed
    assert json.loads(COMMITTED.read_text(encoding="utf-8")) == exported.model_dump(
        mode="json"
    )
