"""The served-models artifact loader (``src/api/artifact.py``, ADR-014).

The loader must refuse a malformed or implausible artifact, and must accept
every fit research keeps: scipy's SLSQP returns its estimate up to a few ulp
outside ``fit_garch_t``'s box bounds, and up to ``ftol = 1e-10`` above
``α + β = 1``.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from arch.univariate import GARCH, StudentsT

from src.api.artifact import (
    BOUNDARY_TOL,
    BOX_SLACK_ULPS,
    MODELS_PATH,
    MODELS_PATH_ENV,
    NU_BOX,
    PERSISTENCE_SLACK,
    UNIT_BOX,
    ArtifactError,
    box_slack,
    load_served_models,
    models_path,
)
from src.models.garch_t import BOUNDARY_TOL as RESEARCH_BOUNDARY_TOL

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = REPO_ROOT / "tests" / "fixtures" / "api" / "vol1_models_synthetic.json"

UNIT_ULP = float(np.spacing(1.0))
"""One ulp at the scale of α's and β's box [0, 1]."""

NU_ULP = float(np.spacing(500.0))
"""One ulp at the scale of ν's box [2.05, 500]."""

BEYOND = BOX_SLACK_ULPS + 1
"""Ulps outside a bound that the slack no longer covers."""

Edit = Callable[[dict[str, Any]], None]


def _synthetic() -> dict[str, Any]:
    payload: dict[str, Any] = json.loads(SYNTHETIC.read_text(encoding="utf-8"))
    return payload


def _write(tmp_path: Path, payload: dict[str, Any] | str) -> Path:
    path = tmp_path / "vol1_models.json"
    text = payload if isinstance(payload, str) else json.dumps(payload)
    path.write_text(text, encoding="utf-8")
    return path


def _with_garch(alpha: float, beta: float, nu: float = 5.0) -> dict[str, Any]:
    """The synthetic artifact with GARCH (α, β, ν) and consistent derived fields."""
    payload = _synthetic()
    garch = payload["models"]["garch_1_1_t"]
    persistence = alpha + beta
    garch.update(
        alpha=alpha,
        beta=beta,
        nu=nu,
        persistence=persistence,
        boundary=persistence >= 1.0 - BOUNDARY_TOL,
    )
    return payload


def _set(path: str, value: Any) -> Edit:
    def edit(payload: dict[str, Any]) -> None:
        *parents, leaf = path.split(".")
        node = payload
        for key in parents:
            node = node[key]
        node[leaf] = value

    return edit


def test_synthetic_artifact_loads_and_is_marked_synthetic() -> None:
    models = load_served_models(SYNTHETIC)

    assert models.git_sha == "0" * 40 and models.data.file_sha256 == "0" * 64
    assert models.as_of.isoformat() == "2026-01-01"


def test_loader_constants_match_research_and_arch() -> None:
    returns = np.random.default_rng(0).standard_normal(500)

    _, alpha_box, beta_box = GARCH(p=1, o=0, q=1).bounds(returns)
    (nu_box,) = StudentsT().bounds(returns)

    assert BOUNDARY_TOL == RESEARCH_BOUNDARY_TOL
    assert alpha_box == beta_box == UNIT_BOX
    assert nu_box == NU_BOX


def test_box_slack_is_four_ulp_at_the_box_scale() -> None:
    assert box_slack(UNIT_BOX) == 4 * UNIT_ULP
    assert box_slack(NU_BOX) == 4 * NU_ULP


@pytest.mark.parametrize(
    ("alpha", "beta", "nu"),
    [
        (-UNIT_ULP, 0.9, 5.0),
        (0.05, -UNIT_ULP, 5.0),
        (1.0 + UNIT_ULP, 0.0, 5.0),
        (0.0, 1.0 + UNIT_ULP, 5.0),
        (0.05, 0.9, NU_BOX[0] - NU_ULP),
        (0.05, 0.9, NU_BOX[1] + NU_ULP),
        (0.1, 0.9 + 1e-10, 5.0),  # SLSQP's worst at ftol = 1e-10
    ],
    ids=[
        "alpha-1ulp-below-0",
        "beta-1ulp-below-0",
        "alpha-1ulp-above-1",
        "beta-1ulp-above-1",
        "nu-1ulp-below-2.05",
        "nu-1ulp-above-500",
        "persistence-1e-10-above-1",
    ],
)
def test_a_fit_just_outside_a_bound_is_accepted(
    tmp_path: Path, alpha: float, beta: float, nu: float
) -> None:
    models = load_served_models(_write(tmp_path, _with_garch(alpha, beta, nu)))

    assert models.models.garch_1_1_t.alpha == alpha


@pytest.mark.parametrize(
    ("alpha", "beta", "nu"),
    [
        (-BEYOND * UNIT_ULP, 0.9, 5.0),
        (0.05, -BEYOND * UNIT_ULP, 5.0),
        (1.0 + BEYOND * UNIT_ULP, 0.0, 5.0),
        (0.0, 1.0 + BEYOND * UNIT_ULP, 5.0),
        (0.05, 0.9, NU_BOX[0] - BEYOND * NU_ULP),
        (0.05, 0.9, NU_BOX[1] + BEYOND * NU_ULP),
        (0.1, 0.9 + 2 * PERSISTENCE_SLACK, 5.0),
    ],
    ids=[
        "alpha-below-0",
        "beta-below-0",
        "alpha-above-1",
        "beta-above-1",
        "nu-below-2.05",
        "nu-above-500",
        "persistence-above-slack",
    ],
)
def test_a_fit_beyond_the_slack_is_refused(
    tmp_path: Path, alpha: float, beta: float, nu: float
) -> None:
    with pytest.raises(ArtifactError):
        load_served_models(_write(tmp_path, _with_garch(alpha, beta, nu)))


@pytest.mark.parametrize(
    "edit",
    [
        _set("schema_version", 2),
        _set("prereg", "PREREG-004"),
        _set("amendments", []),
        _set("git_sha", "0" * 39),
        _set("git_sha", "A" * 40),
        _set("mlflow_run_id", "x" * 32),
        _set("extra", 1),
        _set("models.log_har_rv.name", "vol1-garch-1-1-t"),
        _set("models.log_har_rv.registry_version", 0),
        _set("models.log_har_rv.registry_version", "1"),
        _set("models.log_har_rv.windows", [1, 5, 22]),
        _set("models.log_har_rv.beta", [0.1, 0.2, 0.3]),
        _set("models.log_har_rv.s2", 0.0),
        _set("models.log_har_rv.cutoff", "2026-01-03"),
        _set("models.garch_1_1_t.omega", 0.0),
        _set("models.garch_1_1_t.converged", False),
        _set("models.garch_1_1_t.burn_in", 100),
        _set("models.garch_1_1_t.persistence", 0.95),
        _set("models.garch_1_1_t.boundary", True),
        _set("models.garch_1_1_t.n_starts_ok", 50),
        _set("models.garch_1_1_t.loglik_spread", -1.0),
        _set("models.garch_1_1_t.cutoff", "2026-01-03"),
    ],
    ids=[
        "schema-version",
        "prereg",
        "amendments",
        "short-sha",
        "uppercase-sha",
        "run-id",
        "extra-field",
        "har-name",
        "version-zero",
        "version-as-string",
        "robust-windows",
        "three-betas",
        "s2-zero",
        "har-as-of-not-cutoff-minus-1",
        "omega-zero",
        "not-converged",
        "burn-in",
        "persistence-mismatch",
        "boundary-mismatch",
        "more-ok-than-starts",
        "negative-spread",
        "garch-as-of-not-cutoff-minus-1",
    ],
)
def test_an_invalid_artifact_is_refused(tmp_path: Path, edit: Edit) -> None:
    payload = copy.deepcopy(_synthetic())
    edit(payload)

    with pytest.raises(ArtifactError):
        load_served_models(_write(tmp_path, payload))


def test_models_with_different_as_of_dates_are_refused(tmp_path: Path) -> None:
    payload = _synthetic()
    payload["models"]["garch_1_1_t"].update(cutoff="2026-01-03", as_of="2026-01-02")

    with pytest.raises(ArtifactError, match="one as_of"):
        load_served_models(_write(tmp_path, payload))


@pytest.mark.parametrize(
    "text",
    ["", "{", "[]", SYNTHETIC.read_text(encoding="utf-8").replace("0.25", "NaN")],
    ids=["empty", "truncated", "not-an-object", "nan"],
)
def test_malformed_json_is_refused(tmp_path: Path, text: str) -> None:
    with pytest.raises(ArtifactError):
        load_served_models(_write(tmp_path, text))


def test_a_missing_artifact_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="cannot read"):
        load_served_models(tmp_path / "absent.json")


def test_models_path_prefers_explicit_then_environment_then_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(MODELS_PATH_ENV, raising=False)
    default = models_path()
    monkeypatch.setenv(MODELS_PATH_ENV, str(tmp_path / "env.json"))

    assert default == MODELS_PATH
    assert models_path() == tmp_path / "env.json"
    assert models_path(tmp_path / "explicit.json") == tmp_path / "explicit.json"
