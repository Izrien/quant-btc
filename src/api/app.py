"""FastAPI forecasting service: both PREREG-003 models, side by side (ADR-014).

``GET /health`` is a liveness probe. ``POST /forecast`` validates its body
against :class:`~src.api.schemas.ForecastRequest`, applies the request
contract and forecasts ``RV_{t+1}`` with both models through the numpy core
(``src.vol1_core``), from the parameters in the served-models artifact
(:mod:`src.api.artifact`). Answers:

- 200 with :class:`~src.api.schemas.ForecastResponse`;
- 413 when the body exceeds 1 MiB (:mod:`src.api.limits`);
- 422 for a malformed body, or for a contract rule that fails, in one shape:
  ``{"detail": [{"loc": ..., "msg": ..., "type": ...}]}``, where a contract
  failure has ``type = "contract.<rule>"`` and a message naming the shortfall.

Start-up loads the artifact once; a missing or invalid file stops the process
before it serves anything, so the image's healthcheck never passes. It logs
both registered names and versions, the as-of date and the artifact's path on
uvicorn's own logger, so the line reaches the console.

Invariant: this package imports nothing from ``src`` but ``src.api`` and
``src.vol1_core``, and no fitting library (``arch``, ``statsmodels``,
``scipy``, ``pandas``, ``mlflow`` and the like). ``tests/test_api.py`` checks
it statically, and in a fresh interpreter for the transitive imports. The
image (``Dockerfile``) holds only ``src/api/`` and ``src/vol1_core/`` from the
repo.

Run: ``uvicorn src.api.app:app`` locally (with ``QUANT_BTC_VOL1_MODELS``
pointing at an artifact until the real one is committed), or
``docker compose up --build --wait``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api.artifact import ServedModels, load_served_models, models_path
from src.api.limits import MAX_BODY_BYTES, BodySizeLimit
from src.api.schemas import (
    HORIZON,
    ErrorDetail,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    RVForecasts,
)
from src.vol1_core.contract import ContractError, forecast_both

# Uvicorn's log config handles "uvicorn.error" (its server log: INFO and up, to
# stderr) and no logger under "src", so a line on __name__ would never show.
# Naming the logger imports nothing from uvicorn.
logger = logging.getLogger("uvicorn.error")

router = APIRouter()


async def request_validation_error(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Answer 422 as FastAPI's default handler does, minus each error's ``input``.

    The default handler echoes the offending input. For a non-finite close that
    input is ``nan`` or ``inf``, which strict JSON cannot encode, so rendering
    the 422 itself raises and the client gets 500. For a list-level error the
    echo is the whole ``closes`` list. ``loc``, ``msg`` and ``type`` already say
    what is wrong and where.

    Args:
        request: The rejected request (unused; required by the handler signature).
        exc: The validation failure.

    Returns:
        ``{"detail": [{"loc": ..., "msg": ..., "type": ...}, ...]}`` with status 422.
    """
    errors = [{k: v for k, v in e.items() if k != "input"} for e in exc.errors()]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={"detail": jsonable_encoder(errors)},
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report that the process is up and serving HTTP; nothing else is checked.

    Returns:
        ``{"status": "ok"}``.
    """
    return HealthResponse(status="ok")


@router.post(
    "/forecast",
    response_model=ForecastResponse,
    responses={
        status.HTTP_413_CONTENT_TOO_LARGE: {
            "model": ErrorDetail,
            "description": f"The body exceeds {MAX_BODY_BYTES} bytes.",
        },
    },
)
def forecast(body: ForecastRequest, request: Request) -> ForecastResponse:
    """Forecast ``RV_{t+1}`` with both PREREG-003 models, unranked (§6).

    The handler is a plain ``def``: FastAPI runs it in a worker thread, which
    is where the CPU-bound core belongs.

    Args:
        body: The validated request.
        request: The request, for the models loaded at start-up.

    Returns:
        Both forecasts at the origin ``t``, the UTC day of the last close.

    Raises:
        HTTPException: 422 when a contract rule fails.
    """
    models: ServedModels = request.app.state.models
    open_hours = np.array(
        [c.open_time.replace(tzinfo=None) for c in body.closes], dtype="datetime64[h]"
    )
    closes = np.array([c.close for c in body.closes], dtype="float64")
    try:
        result = forecast_both(
            models.models.log_har_rv.params(),
            models.models.garch_1_1_t.params(),
            open_hours,
            closes,
            earliest_origin=models.as_of,
        )
    except ContractError as error:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=[
                {
                    "loc": ["body", "closes"],
                    "msg": str(error),
                    "type": f"contract.{error.code}",
                }
            ],
        ) from error
    return ForecastResponse(
        symbol=body.symbol,
        origin=result.origin,
        target_day=result.origin + HORIZON,
        prereg=models.prereg,
        forecasts=RVForecasts(
            log_har_rv=result.log_har_rv, garch_1_1_t=result.garch_1_1_t
        ),
        models=models.refs(),
        garch_run_days=result.garch_run_days,
    )


def create_app(path: Path | None = None) -> FastAPI:
    """Build the service; it loads the served-models artifact at start-up.

    Args:
        path: The artifact to serve. None means ``QUANT_BTC_VOL1_MODELS`` if
            set, else ``src/api/artifacts/vol1_models.json``.

    Returns:
        The application. Starting it raises
        :class:`~src.api.artifact.ArtifactError` if the artifact is missing
        or invalid.
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        source = models_path(path)
        served = load_served_models(source)
        app.state.models = served
        har, garch = served.models.log_har_rv, served.models.garch_1_1_t
        logger.info(
            "serving %s v%d and %s v%d, as of %s, from %s",
            har.name,
            har.registry_version,
            garch.name,
            garch.registry_version,
            served.as_of,
            source,
        )
        yield

    app = FastAPI(title="quant-btc forecasting service", lifespan=lifespan)
    app.add_middleware(BodySizeLimit, max_bytes=MAX_BODY_BYTES)
    app.exception_handler(RequestValidationError)(request_validation_error)
    app.include_router(router)
    return app


app = create_app()
