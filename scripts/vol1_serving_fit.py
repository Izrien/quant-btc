"""Fit, register and export the served PREREG-003 models once (ADR-014).

Usage (from the repo root, at the approved and pushed commit, clean tree)::

    python -m scripts.vol1_serving_fit --data-root DATA --store-root STORE
    python -m scripts.vol1_serving_fit ... --tag rerun-1 --reason "why the rerun"

The served fit passes ``--data-root`` (any store: the pinned hash makes any
root safe) and ``--store-root``, a directory outside every checkout
(ADR-014). ``--store-root`` is
required, with no default: the store is the only copy of the registry, and a
default would put it in a checkout by omission.

It runs these steps in order:

1. **Refusals, before any data is read** (exit 2). The same as the PREREG-003 run's:
   an output already exists (the attempt record or the artifact); an earlier
   ``reports/vol1_serving_fit_*.attempt.json`` exists and ``--tag`` and
   ``--reason`` are absent; the tag is malformed; the tree is not clean,
   untracked files included; ``src`` was imported from another checkout.
   Also: the local registry already holds a served name and no ``--tag`` is
   given, so an untagged run always registers version 1.
2. The parquet's SHA-256 must be the pinned ``EXPECTED_FILE_SHA256``.
3. The attempt record is created with exclusive create, and kept whatever
   happens next.
4. The study window is loaded (26,304 bars) and both models are fitted once
   at cutoff 2026-09-12, with all study data: ``fit_har`` and ``fit_garch_t``
   (Amendment A1). The as-of date is 2026-09-11.
5. **§4's rule** (exit 1, nothing written to MLflow): a fit that raises
   ``ValueError`` or ``LinAlgError``, a HAR fit with non-finite parameters,
   or a GARCH fit with ``converged = False`` is not served.
6. **Validation before any MLflow write** (exit 1): the artifact is built
   from the two fits and validated by the service's own loader schema
   (:class:`~src.api.artifact.ServedModels`), so a fit the service would
   refuse never reaches the registry.
7. One MLflow run logs the configuration (params), the estimates (metrics),
   the provenance (tags) and each model's parameters (``params.json``
   artifacts); both names are registered.
8. The export reads the registered versions back (artifacts, run tags,
   versions), requires them to equal what was validated, and writes
   ``src/api/artifacts/vol1_models.json`` with exclusive create.
9. The SHA-256 and byte size of the attempt record and of the artifact, and
   the git SHA they record, are logged for the PR.

Nothing is evaluated, so no trial-registry row is written and ``N_VOL``
stays 2 (ADR-014).

Partial failure
---------------
A failure after the first MLflow write (step 7) leaves the run, and any
version already created, in the registry without an artifact. The script logs
the registry's state and re-raises. The next run needs ``--tag`` and
``--reason``, and registers the next version of each name; the artifact
records which. Versions are never deleted from this store: MLflow numbers a
new version after every version ever created, deleted ones included, while
its search hides deleted ones, so a deletion would make this script predict
the wrong version.
"""

from __future__ import annotations

import os

# MLflow 3 sends usage telemetry by default; both switches must be set before
# mlflow is imported.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")

import argparse
import json
import logging
import math
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Any, get_args

import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from scripts.vol1_prereg003_run import (
    EXPECTED_FILE_SHA256,
    INTERVAL,
    REFUSED,
    SYMBOL,
    GitFn,
    code_root,
    file_sha256,
    refusal_reasons,
    write_all_new,
)
from src.api.artifact import MODELS_PATH, ServedModels
from src.api.schemas import GarchModelName, HarModelName
from src.data.perp_loader import load_perp_klines, perp_kline_path
from src.models.garch_t import BURN_IN, GarchTFit, fit_garch_t
from src.models.har import HarFit, fit_har
from src.research.vol1_walkforward import (
    AMENDMENTS,
    DATA_END,
    DATA_START,
    FIT_FAILURES,
    PREREG,
    StudyDataError,
    content_sha256,
    restrict_to_study,
)
from src.stats.realized import daily_realized
from src.utils.config import PATHS

logger = logging.getLogger(__name__)

SERVED_CUTOFF: date = DATA_END
"""2026-09-12: the fits see every study day (ADR-014)."""

AS_OF: date = SERVED_CUTOFF - timedelta(days=1)
"""2026-09-11: the last day of data the fits use."""

STEM = "vol1_serving_fit"
"""Stem of the attempt record."""

EXPERIMENT = "vol1-serving"
"""MLflow experiment of the served fits."""

HAR_NAME: str = get_args(HarModelName)[0]
"""Registered name of M1: ``vol1-log-har-rv``."""

GARCH_NAME: str = get_args(GarchModelName)[0]
"""Registered name of M2: ``vol1-garch-1-1-t``."""

ARTIFACT_FILES: dict[str, str] = {
    "log_har_rv": "log_har_rv/params.json",
    "garch_1_1_t": "garch_1_1_t/params.json",
}
"""Each model's parameter file inside the run, keyed like the artifact."""

STORE_DB = "mlflow.db"
"""The SQLite store, under ``--store-root``."""

STORE_ARTIFACTS = "mlartifacts"
"""The artifact root, under ``--store-root``."""

FAILED = 1
"""Exit code when the fits are not served."""

PENDING_RUN_ID = "0" * 32
"""Run ID of the artifact validated before the run exists."""

PACKAGES = ("numpy", "pandas", "scipy", "arch", "mlflow")
"""Package versions recorded as run tags."""


@dataclass(frozen=True)
class Provenance:
    """What the served fits were computed from.

    Attributes:
        git_sha: The commit that ran.
        code_root: The checkout whose ``src`` ran.
        file: The parquet, relative to the perp store root.
        file_sha256: SHA-256 of the parquet's bytes.
        content_sha256: SHA-256 of each bar's open time and close.
        n_bars: Bars in the study window.
    """

    git_sha: str
    code_root: str
    file: str
    file_sha256: str
    content_sha256: str
    n_bars: int


@dataclass(frozen=True)
class Registered:
    """The MLflow run and the two model versions it registered.

    Attributes:
        run_id: The run that logged both fits.
        har_version: ``vol1-log-har-rv``'s version.
        garch_version: ``vol1-garch-1-1-t``'s version.
    """

    run_id: str
    har_version: int
    garch_version: int


def output_paths(
    reports: Path, run_date: date, tag: str | None, artifact: Path = MODELS_PATH
) -> dict[str, Path]:
    """The attempt record and the exported artifact of a run.

    Args:
        reports: Directory of the attempt record (``reports/``).
        run_date: UTC date at the start of the run.
        tag: Rerun tag, or None.
        artifact: Where the artifact is written.

    Returns:
        Paths keyed ``attempt`` and ``artifact``.
    """
    stem = f"{STEM}_{run_date.isoformat()}" + (f"_{tag}" if tag else "")
    return {"attempt": reports / f"{stem}.attempt.json", "artifact": artifact}


def store_uris(store_root: Path) -> tuple[str, str]:
    """The tracking URI and the artifact location of a local store.

    Args:
        store_root: Directory of the store.

    Returns:
        ``sqlite:///<root>/mlflow.db`` and the ``file:`` URI of
        ``<root>/mlartifacts``.
    """
    root = store_root.resolve()
    return f"sqlite:///{(root / STORE_DB).as_posix()}", (
        root / STORE_ARTIFACTS
    ).as_uri()


def store_client(store_root: Path) -> MlflowClient:
    """An MLflow client bound to the local store; no global tracking state is set.

    Args:
        store_root: Directory of the store.

    Returns:
        The client, for tracking and the registry.
    """
    tracking, _ = store_uris(store_root)
    return MlflowClient(tracking_uri=tracking, registry_uri=tracking)


def _latest_versions(client: MlflowClient) -> dict[str, int]:
    """The highest registered version of each served name; 0 when absent."""
    latest: dict[str, int] = {}
    for name in (HAR_NAME, GARCH_NAME):
        versions = client.search_model_versions(filter_string=f"name = '{name}'")
        latest[name] = max((int(v.version) for v in versions), default=0)
    return latest


def registry_state(store_root: Path) -> dict[str, int]:
    """The highest registered version of each served name, without creating a store.

    Args:
        store_root: Directory of the store.

    Returns:
        Version per name, 0 when the name (or the whole store) is absent.
    """
    if not (store_root / STORE_DB).is_file():
        return {HAR_NAME: 0, GARCH_NAME: 0}
    return _latest_versions(store_client(store_root))


def fit_served(
    daily: pd.DataFrame,
) -> tuple[HarFit | None, GarchTFit | None, str | None]:
    """Fit both models at the served cutoff and apply §4's failure rule.

    The rule is ``fit_block``'s (PREREG-003 §4): a ``ValueError`` or
    ``LinAlgError``, a HAR fit with non-finite parameters, or a GARCH fit
    with ``converged = False`` fails the fit, and a failed fit is not served.

    Args:
        daily: The study's :func:`~src.stats.realized.daily_realized` frame.

    Returns:
        Both fits (None where one raised) and why they are not served, or None.
    """
    reasons: list[str] = []
    har: HarFit | None = None
    garch: GarchTFit | None = None
    try:
        har = fit_har(daily, SERVED_CUTOFF)
    except FIT_FAILURES as error:
        reasons.append(f"HAR: {type(error).__name__}: {error}")
    else:
        if not (np.isfinite(har.beta).all() and math.isfinite(har.s2)):
            reasons.append("HAR: non-finite parameters")
    try:
        garch = fit_garch_t(daily, SERVED_CUTOFF)
    except FIT_FAILURES as error:
        reasons.append(f"GARCH-t: {type(error).__name__}: {error}")
    else:
        if not garch.converged:
            reasons.append(f"GARCH-t: no start converged ({garch.message})")
    return har, garch, "; ".join(reasons) or None


def git_runner(repo: Path) -> GitFn:
    """A function that runs ``git -C <repo> <args>`` and returns its stdout.

    Args:
        repo: The repository.

    Returns:
        The runner.
    """

    def git(args: Sequence[str]) -> str:
        done = subprocess.run(
            ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
        )
        return done.stdout

    return git


def har_record(fit: HarFit, version: int) -> dict[str, Any]:
    """M1's entry in the artifact.

    Args:
        fit: The HAR fit.
        version: Its registry version.

    Returns:
        The ``models.log_har_rv`` object of the artifact.
    """
    return {
        "name": HAR_NAME,
        "registry_version": version,
        "cutoff": SERVED_CUTOFF.isoformat(),
        "as_of": AS_OF.isoformat(),
        "windows": list(fit.windows),
        "beta": list(fit.beta),
        "s2": fit.s2,
        "n_obs": fit.n_obs,
    }


def garch_record(fit: GarchTFit, version: int) -> dict[str, Any]:
    """M2's entry in the artifact.

    Args:
        fit: The GARCH-t fit.
        version: Its registry version.

    Returns:
        The ``models.garch_1_1_t`` object of the artifact.
    """
    return {
        "name": GARCH_NAME,
        "registry_version": version,
        "cutoff": SERVED_CUTOFF.isoformat(),
        "as_of": AS_OF.isoformat(),
        "burn_in": BURN_IN,
        "omega": fit.omega,
        "alpha": fit.alpha,
        "beta": fit.beta,
        "nu": fit.nu,
        "persistence": fit.persistence,
        "boundary": fit.boundary,
        "converged": fit.converged,
        "n_lik": fit.n_lik,
        "n_starts": fit.n_starts,
        "n_starts_ok": fit.n_starts_ok,
        "loglik": fit.loglik,
        "loglik_spread": fit.loglik_spread,
    }


def served_payload(
    provenance: Provenance,
    har: dict[str, Any],
    garch: dict[str, Any],
    run_id: str,
) -> dict[str, Any]:
    """The artifact as a JSON-ready dict (``src/api/artifact.py`` layout).

    Args:
        provenance: What the fits were computed from.
        har: :func:`har_record` of M1.
        garch: :func:`garch_record` of M2.
        run_id: The MLflow run, or :data:`PENDING_RUN_ID` before it exists.

    Returns:
        The whole artifact.
    """
    return {
        "schema_version": 1,
        "prereg": PREREG,
        "amendments": list(AMENDMENTS),
        "symbol": SYMBOL,
        "git_sha": provenance.git_sha,
        "mlflow_run_id": run_id,
        "data": {
            "file": provenance.file,
            "file_sha256": provenance.file_sha256,
            "content_sha256": provenance.content_sha256,
            "n_bars": provenance.n_bars,
            "start": DATA_START.isoformat(),
            "end": DATA_END.isoformat(),
        },
        "models": {"log_har_rv": har, "garch_1_1_t": garch},
    }


def _json(record: dict[str, Any]) -> str:
    return json.dumps(record, indent=2, allow_nan=False) + "\n"


def validate(payload: dict[str, Any]) -> ServedModels:
    """Validate a payload through the text the service will read.

    Args:
        payload: The artifact as a dict.

    Returns:
        The validated artifact.

    Raises:
        ValueError: If a value is not finite (JSON cannot hold it) or the
            loader's schema refuses the payload.
    """
    return ServedModels.model_validate_json(_json(payload))


def _provenance_tags(provenance: Provenance) -> dict[str, str]:
    return {
        "git_sha": provenance.git_sha,
        "code_root": provenance.code_root,
        "file": provenance.file,
        "file_sha256": provenance.file_sha256,
        "content_sha256": provenance.content_sha256,
        "n_bars": str(provenance.n_bars),
    }


def log_and_register(
    client: MlflowClient,
    artifact_location: str,
    candidate: ServedModels,
    provenance: Provenance,
    run_name: str,
) -> Registered:
    """Log one run holding both fits and register both names (ADR-014).

    Args:
        client: A client bound to the local store.
        artifact_location: The experiment's artifact root, used if the
            experiment is created here.
        candidate: The validated artifact; its registry versions are those
            this registration must produce.
        provenance: The run's provenance, logged as tags.
        run_name: Name of the run (the attempt record's stem).

    Returns:
        The run and the two versions it registered.
    """
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = (
        experiment.experiment_id
        if experiment is not None
        else client.create_experiment(EXPERIMENT, artifact_location=artifact_location)
    )
    run = client.create_run(experiment_id, run_name=run_name)
    run_id = run.info.run_id
    har, garch = candidate.models.log_har_rv, candidate.models.garch_1_1_t

    params = {
        "prereg": PREREG,
        "amendments": ",".join(AMENDMENTS),
        "symbol": SYMBOL,
        "interval": INTERVAL,
        "cutoff": SERVED_CUTOFF.isoformat(),
        "as_of": AS_OF.isoformat(),
        "har_windows": ",".join(str(k) for k in har.windows),
        "burn_in": str(garch.burn_in),
    }
    metrics = {
        **{f"har_b{j}": b for j, b in enumerate(har.beta)},
        "har_s2": har.s2,
        "har_n_obs": float(har.n_obs),
        "garch_omega": garch.omega,
        "garch_alpha": garch.alpha,
        "garch_beta": garch.beta,
        "garch_nu": garch.nu,
        "garch_persistence": garch.persistence,
        "garch_boundary": float(garch.boundary),
        "garch_n_lik": float(garch.n_lik),
        "garch_n_starts": float(garch.n_starts),
        "garch_n_starts_ok": float(garch.n_starts_ok),
        "garch_loglik": garch.loglik,
        "garch_loglik_spread": garch.loglik_spread,
    }
    tags = {
        **_provenance_tags(provenance),
        "python": platform.python_version(),
        **{f"version.{name}": metadata.version(name) for name in PACKAGES},
    }
    stamp = int(time.time() * 1000)
    client.log_batch(
        run_id,
        metrics=[Metric(key, value, stamp, 0) for key, value in metrics.items()],
        params=[Param(key, value) for key, value in params.items()],
        tags=[RunTag(key, value) for key, value in tags.items()],
    )
    for key, model in (("log_har_rv", har), ("garch_1_1_t", garch)):
        record = model.model_dump(mode="json", exclude={"registry_version"})
        client.log_dict(run_id, record, ARTIFACT_FILES[key])
    client.set_terminated(run_id, "FINISHED")

    versions: dict[str, int] = {}
    for key, name in (("log_har_rv", HAR_NAME), ("garch_1_1_t", GARCH_NAME)):
        if not client.search_registered_models(filter_string=f"name = '{name}'"):
            client.create_registered_model(name, tags={"prereg": PREREG})
        version = client.create_model_version(
            name,
            source=f"{run.info.artifact_uri}/{key}",
            run_id=run_id,
            tags={"as_of": AS_OF.isoformat(), "git_sha": provenance.git_sha},
        )
        versions[key] = int(version.version)
    return Registered(run_id, versions["log_har_rv"], versions["garch_1_1_t"])


def export_served(client: MlflowClient, registered: Registered) -> ServedModels:
    """Rebuild the artifact from what the registry holds (ADR-014).

    The versions come from the registry, each model's parameters from its
    run's ``params.json``, and the provenance from the run's tags.

    Args:
        client: A client bound to the local store.
        registered: The two versions to export.

    Returns:
        The validated artifact.

    Raises:
        ValueError: If the versions come from different runs, or the
            artifact does not validate.
    """
    har_version = client.get_model_version(HAR_NAME, str(registered.har_version))
    garch_version = client.get_model_version(GARCH_NAME, str(registered.garch_version))
    if har_version.run_id != garch_version.run_id:
        raise ValueError("the two registered versions come from different runs")
    run_id = har_version.run_id
    tags = client.get_run(run_id).data.tags
    records: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for key, path in ARTIFACT_FILES.items():
            local = Path(client.download_artifacts(run_id, path, tmp))
            records[key] = json.loads(local.read_text(encoding="utf-8"))
    records["log_har_rv"]["registry_version"] = int(har_version.version)
    records["garch_1_1_t"]["registry_version"] = int(garch_version.version)
    provenance = Provenance(
        git_sha=tags["git_sha"],
        code_root=tags["code_root"],
        file=tags["file"],
        file_sha256=tags["file_sha256"],
        content_sha256=tags["content_sha256"],
        n_bars=int(tags["n_bars"]),
    )
    return validate(
        served_payload(
            provenance, records["log_har_rv"], records["garch_1_1_t"], run_id
        )
    )


def _report(label: str, path: Path) -> None:
    logger.info(
        "%s: %s  sha256 %s  %d bytes",
        label,
        path.as_posix(),
        file_sha256(path),
        path.stat().st_size,
    )


def run(
    *,
    repo: Path,
    store_root: Path,
    data_root: Path | None = None,
    reports: Path | None = None,
    artifact: Path = MODELS_PATH,
    tag: str | None = None,
    reason: str | None = None,
    expected_file_sha256: str = EXPECTED_FILE_SHA256,
    git: GitFn | None = None,
    now: Callable[[], datetime] | None = None,
) -> int:
    """Fit, register and export the served models once (module docstring).

    Args:
        repo: Repository root, for git and the code check.
        store_root: Directory of the local MLflow store.
        data_root: Perp store root; ``PATHS.perp_data`` by default.
        reports: Directory of the attempt record; ``<repo>/reports`` by default.
        artifact: Where the artifact is written.
        tag: Rerun tag.
        reason: Why the rerun was needed.
        expected_file_sha256: The parquet's pinned SHA-256.
        git: Runs a git command and returns its stdout (tests pass a stub).
        now: The clock (tests pass a fixed one).

    Returns:
        0 when the artifact is written, ``REFUSED`` (2) when the run is
        refused, ``FAILED`` (1) when the fits are not served.

    Raises:
        RuntimeError: If the registry does not hold what was logged.
        FileExistsError: If the attempt record or the artifact appears after
            the refusal checks.
    """
    git = git if git is not None else git_runner(repo)
    started = (now if now is not None else lambda: datetime.now(UTC))()
    reports = reports if reports is not None else repo / "reports"
    paths = output_paths(reports, started.date(), tag, artifact)
    imported_from = code_root()

    reasons = refusal_reasons(
        paths,
        tag=tag,
        reason=reason,
        git_status=git(["status", "--porcelain"]),
        earlier=sorted(reports.glob(f"{STEM}_*.attempt.json")),
        imported_from=imported_from,
        repo=repo,
    )
    held = [name for name, version in registry_state(store_root).items() if version]
    if held and tag is None:
        reasons.append(
            f"the registry already holds {', '.join(held)}; "
            "a rerun needs --tag and --reason"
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
        "store_root": store_root.resolve().as_posix(),
    }
    write_all_new({paths["attempt"]: _json(attempt)})
    logger.info("attempt recorded in %s", paths["attempt"])
    try:
        frame = restrict_to_study(load_perp_klines(SYMBOL, INTERVAL, root))
    except StudyDataError as error:
        logger.error("refused: %s", error)
        return REFUSED

    har, garch, failure = fit_served(daily_realized(frame))
    if failure is not None or har is None or garch is None:
        logger.error("not served: %s", failure)
        return FAILED
    provenance = Provenance(
        git_sha=git_sha,
        code_root=imported_from.as_posix(),
        file=parquet.relative_to(root).as_posix(),
        file_sha256=file_hash,
        content_sha256=content_sha256(frame),
        n_bars=len(frame),
    )
    latest = registry_state(store_root)
    expected = (latest[HAR_NAME] + 1, latest[GARCH_NAME] + 1)
    try:
        candidate = validate(
            served_payload(
                provenance,
                har_record(har, expected[0]),
                garch_record(garch, expected[1]),
                PENDING_RUN_ID,
            )
        )
    except ValueError as error:
        logger.error("not served: the service's loader refuses these fits: %s", error)
        return FAILED

    store_root.mkdir(parents=True, exist_ok=True)
    _, artifact_location = store_uris(store_root)
    client = store_client(store_root)
    try:
        registered = log_and_register(
            client,
            artifact_location,
            candidate,
            provenance,
            run_name=paths["attempt"].name.removesuffix(".attempt.json"),
        )
        if (registered.har_version, registered.garch_version) != expected:
            raise RuntimeError(
                f"registered versions {registered} are not the expected {expected}"
            )
        exported = export_served(client, registered)
        expected_artifact = candidate.model_copy(
            update={"mlflow_run_id": registered.run_id}
        )
        if exported != expected_artifact:
            raise RuntimeError("the registry does not hold what was validated")
        paths["artifact"].parent.mkdir(parents=True, exist_ok=True)
        write_all_new({paths["artifact"]: _json(exported.model_dump(mode="json"))})
    except Exception:
        # Partial failure (module docstring): say what the registry now holds.
        logger.error(
            "failed after the first MLflow write; the store at %s now holds "
            "versions %s and no artifact was written by this run; a rerun "
            "needs --tag and --reason (ADR-014)",
            store_root,
            registry_state(store_root),
        )
        raise

    _report("attempt record", paths["attempt"])
    _report("artifact", paths["artifact"])
    logger.info(
        "both record git SHA %s; MLflow run %s; versions %d and %d",
        git_sha,
        registered.run_id,
        registered.har_version,
        registered.garch_version,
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
    parser.add_argument(
        "--store-root",
        type=Path,
        required=True,
        help="MLflow store directory, required; gate 2 uses one outside every "
        "checkout (ADR-014)",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    repo = Path(__file__).resolve().parents[1]
    return run(
        repo=repo,
        store_root=args.store_root,
        data_root=args.data_root,
        tag=args.tag,
        reason=args.reason,
    )


if __name__ == "__main__":
    sys.exit(main())
