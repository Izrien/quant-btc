"""The served-models artifact: the parameters ``/forecast`` uses (ADR-014).

``scripts/vol1_serving_fit.py`` fits both PREREG-003 models once, registers
them in a local MLflow store and exports the registered versions to
``src/api/artifacts/vol1_models.json``. The image never calls MLflow: the
service reads that file at start-up through :func:`load_served_models` and
refuses to start if it is missing or invalid. The writer validates through the
same :class:`ServedModels`, so both share one schema.

What the loader refuses
-----------------------
Anything but the exact layout below (``extra="forbid"``, strict types, no NaN
or infinity), and parameters that research would not have kept:

- HAR: windows other than (1, 7, 30), non-finite β, ``s² ≤ 0``.
- GARCH: ``ω ≤ 0``, or ``converged`` false (§4 drops such a fit), or a box
  bound of ``fit_garch_t`` broken by more than its slack, or
  ``α + β > 1 + PERSISTENCE_SLACK``.

The slacks exist because scipy 1.17's SLSQP returns ``x`` unclipped, up to
"1 or 2 ULP" outside its box bounds (``scipy/optimize/_slsqp_py.py``), and
``fit_garch_t`` keeps ``opt.x`` as is. A step that lands on a bound is computed
at the scale of its coordinate, at most ``max(|lo|, |hi|)``, so each box gets
``BOX_SLACK_ULPS`` ulp of that scale. SLSQP declares success only when the
total constraint violation is below ``ftol = 1e-10`` (Amendment A1), so any
converged fit has ``α + β ≤ 1 + 1e-10``; ``PERSISTENCE_SLACK = 1e-9`` admits
it. A strict check could refuse a fit research kept.
"""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    ValidationError,
    model_validator,
)

from src.api.schemas import (
    GarchModelName,
    GarchModelRef,
    HarModelName,
    HarModelRef,
    Prereg,
    ServedModelRefs,
    Symbol,
)
from src.vol1_core.garch import BURN_IN, GarchParams
from src.vol1_core.har import HAR_WINDOWS, HarParams

MODELS_PATH: Path = Path(__file__).resolve().parent / "artifacts" / "vol1_models.json"
"""Where the image finds the artifact unless :data:`MODELS_PATH_ENV` says otherwise."""

MODELS_PATH_ENV: str = "QUANT_BTC_VOL1_MODELS"
"""Environment variable that overrides :data:`MODELS_PATH` (CI's synthetic artifact)."""

SCHEMA_VERSION: int = 1
"""Layout version of the artifact."""

UNIT_BOX: tuple[float, float] = (0.0, 1.0)
"""``fit_garch_t``'s bounds on α and on β."""

NU_BOX: tuple[float, float] = (2.05, 500.0)
"""``fit_garch_t``'s bounds on ν (PREREG-003 §3 M2)."""

BOX_SLACK_ULPS: int = 4
"""Slack on each box bound, in ulp at the box's scale: scipy says 1 or 2, doubled."""

PERSISTENCE_SLACK: float = 1e-9
"""Admitted excess of ``α + β`` over 1: above SLSQP's ``ftol = 1e-10``."""

BOUNDARY_TOL: float = 1e-6
"""A fit is a boundary fit if ``α + β ≥ 1 − BOUNDARY_TOL`` (PREREG-003 §3).

The same value as ``src.models.garch_t.BOUNDARY_TOL``, which the image cannot
import; ``tests/test_api_artifact.py`` checks they agree.
"""

_ARTIFACT = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

Finite = Annotated[float, Field(allow_inf_nan=False)]
PositiveFinite = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]
GitSha = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
RunId = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ArtifactError(ValueError):
    """The served-models artifact is missing or invalid; the service must not start."""


def box_slack(box: tuple[float, float]) -> float:
    """``BOX_SLACK_ULPS`` ulp at the scale of a box ``[lo, hi]``.

    Args:
        box: The bounds ``(lo, hi)``.

    Returns:
        ``BOX_SLACK_ULPS · spacing(max(|lo|, |hi|))``.
    """
    return BOX_SLACK_ULPS * float(np.spacing(max(abs(box[0]), abs(box[1]))))


def _require_as_of(cutoff: date, as_of: date) -> None:
    if as_of != cutoff - timedelta(days=1):
        raise ValueError(f"as_of {as_of} must be the day before cutoff {cutoff}")


def _require_in_box(name: str, value: float, box: tuple[float, float]) -> None:
    slack = box_slack(box)
    if not box[0] - slack <= value <= box[1] + slack:
        raise ValueError(
            f"{name} = {value!r} is outside [{box[0]}, {box[1]}] by more than "
            f"{BOX_SLACK_ULPS} ulp ({slack:.3g})"
        )


class DataProvenance(BaseModel):
    """The data the served fits read (PREREG-003 §1).

    Attributes:
        file: The parquet, relative to the perp store root.
        file_sha256: SHA-256 of the parquet's bytes.
        content_sha256: SHA-256 of each bar's open time and close
            (``src.research.vol1_walkforward.content_sha256``).
        n_bars: Bars in the study window.
        start: First day of the window.
        end: Exclusive end of the window.
    """

    model_config = _ARTIFACT

    file: str
    file_sha256: Sha256
    content_sha256: Sha256
    n_bars: PositiveInt
    start: date
    end: date


class HarModel(BaseModel):
    """M1's registered version and its parameters (PREREG-003 §3 M1).

    Attributes:
        name: The registered name.
        registry_version: Its version in the MLflow registry.
        cutoff: First day whose target the fit excluded.
        as_of: The last day of data the fit used, ``cutoff − 1``.
        windows: The feature windows; must be (1, 7, 30).
        beta: ``(β₀, β_d, β_w, β_m)``.
        s2: Residual variance ``s²``.
        n_obs: Training pairs.
    """

    model_config = _ARTIFACT

    name: HarModelName
    registry_version: PositiveInt
    cutoff: date
    as_of: date
    windows: tuple[int, int, int]
    beta: tuple[Finite, Finite, Finite, Finite]
    s2: PositiveFinite
    n_obs: PositiveInt

    @model_validator(mode="after")
    def require_prereg_model(self) -> Self:
        """Refuse windows other than §3's and an as-of date that is not ``cutoff − 1``.

        Raises:
            ValueError: If either check fails.
        """
        if self.windows != HAR_WINDOWS:
            raise ValueError(f"windows {self.windows} are not {HAR_WINDOWS}")
        _require_as_of(self.cutoff, self.as_of)
        return self

    def params(self) -> HarParams:
        """The parameters as the core takes them."""
        return HarParams(beta=self.beta, s2=self.s2, windows=self.windows)

    def ref(self) -> HarModelRef:
        """What a response says about this model."""
        return HarModelRef(
            name=self.name, registry_version=self.registry_version, as_of=self.as_of
        )


class GarchModel(BaseModel):
    """M2's registered version and its parameters (PREREG-003 §3 M2, Amendment A1).

    Attributes:
        name: The registered name.
        registry_version: Its version in the MLflow registry.
        cutoff: First day whose return the fit excluded.
        as_of: The last day of data the fit used, ``cutoff − 1``.
        burn_in: ``B``; must be 104.
        omega: ω̂, in decimal².
        alpha: α̂.
        beta: β̂.
        nu: ν̂.
        persistence: ``α̂ + β̂``.
        boundary: ``α̂ + β̂ ≥ 1 − 10⁻⁶``; served, as §3 keeps such fits.
        converged: At least one of the 49 starts succeeded; must be true.
        n_lik: Likelihood days.
        n_starts: Starts run (49, or 48 without arch's).
        n_starts_ok: Starts that succeeded.
        loglik: Log-likelihood at the estimate.
        loglik_spread: Best minus worst log-likelihood over the successful starts.
    """

    model_config = _ARTIFACT

    name: GarchModelName
    registry_version: PositiveInt
    cutoff: date
    as_of: date
    burn_in: PositiveInt
    omega: PositiveFinite
    alpha: Finite
    beta: Finite
    nu: Finite
    persistence: Finite
    boundary: bool
    converged: Literal[True]
    n_lik: PositiveInt
    n_starts: PositiveInt
    n_starts_ok: PositiveInt
    loglik: Finite
    loglik_spread: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def require_a_fit_research_keeps(self) -> Self:
        """Refuse parameters outside ``fit_garch_t``'s bounds beyond their slack.

        Raises:
            ValueError: If a bound, the persistence constraint, ``B``, the
                as-of date or an internal consistency check fails.
        """
        _require_as_of(self.cutoff, self.as_of)
        if self.burn_in != BURN_IN:
            raise ValueError(f"burn_in {self.burn_in} is not B = {BURN_IN}")
        _require_in_box("alpha", self.alpha, UNIT_BOX)
        _require_in_box("beta", self.beta, UNIT_BOX)
        _require_in_box("nu", self.nu, NU_BOX)
        if self.alpha + self.beta > 1.0 + PERSISTENCE_SLACK:
            raise ValueError(
                f"alpha + beta = {self.alpha + self.beta!r} exceeds 1 by more than "
                f"{PERSISTENCE_SLACK}"
            )
        if self.persistence != self.alpha + self.beta:
            raise ValueError("persistence is not alpha + beta")
        if self.boundary != (self.persistence >= 1.0 - BOUNDARY_TOL):
            raise ValueError("boundary does not match persistence")
        if self.n_starts_ok > self.n_starts:
            raise ValueError("more successful starts than starts")
        return self

    def params(self) -> GarchParams:
        """The parameters as the core takes them."""
        return GarchParams(
            omega=self.omega, alpha=self.alpha, beta=self.beta, nu=self.nu
        )

    def ref(self) -> GarchModelRef:
        """What a response says about this model."""
        return GarchModelRef(
            name=self.name, registry_version=self.registry_version, as_of=self.as_of
        )


class ServedFits(BaseModel):
    """Both models, keyed like the response's forecasts.

    Attributes:
        log_har_rv: M1.
        garch_1_1_t: M2.
    """

    model_config = _ARTIFACT

    log_har_rv: HarModel
    garch_1_1_t: GarchModel


class ServedModels(BaseModel):
    """The whole artifact: provenance and both registered fits (ADR-014).

    Attributes:
        schema_version: Layout version; must be 1.
        prereg: ``"PREREG-003"``.
        amendments: The amendments in force: ``["A1"]``.
        symbol: ``"BTCUSDT"``.
        git_sha: The commit the fit ran at.
        mlflow_run_id: The MLflow run that logged both fits.
        data: The data the fits read.
        models: Both fits.
    """

    model_config = _ARTIFACT

    schema_version: Literal[1]
    prereg: Prereg
    amendments: tuple[Literal["A1"]]
    symbol: Symbol
    git_sha: GitSha
    mlflow_run_id: RunId
    data: DataProvenance
    models: ServedFits

    @model_validator(mode="after")
    def require_one_as_of(self) -> Self:
        """Refuse two models with different as-of dates: both come from one run.

        Raises:
            ValueError: If the as-of dates differ.
        """
        if self.models.log_har_rv.as_of != self.models.garch_1_1_t.as_of:
            raise ValueError("both models must share one as_of date")
        return self

    @property
    def as_of(self) -> date:
        """The last day of data both fits used; the earliest origin served."""
        return self.models.log_har_rv.as_of

    def refs(self) -> ServedModelRefs:
        """What a response says about both models."""
        return ServedModelRefs(
            log_har_rv=self.models.log_har_rv.ref(),
            garch_1_1_t=self.models.garch_1_1_t.ref(),
        )


def models_path(explicit: Path | None = None) -> Path:
    """The artifact to load: ``explicit``, else :data:`MODELS_PATH_ENV`, else the default.

    Args:
        explicit: A path chosen by the caller (tests), or None.

    Returns:
        The path to read.
    """
    if explicit is not None:
        return explicit
    override = os.environ.get(MODELS_PATH_ENV)
    return Path(override) if override else MODELS_PATH


def load_served_models(path: Path) -> ServedModels:
    """Read and validate the served-models artifact.

    Args:
        path: The JSON file.

    Returns:
        The validated :class:`ServedModels`.

    Raises:
        ArtifactError: If the file cannot be read or does not validate.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ArtifactError(
            f"cannot read the served-models artifact {path}: {error}"
        ) from error
    try:
        return ServedModels.model_validate_json(text)
    except ValidationError as error:
        raise ArtifactError(
            f"invalid served-models artifact {path}: {error}"
        ) from error
