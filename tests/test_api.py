"""Tests for the forecasting service (``src/api/``).

The app runs in-process through FastAPI's ``TestClient`` and serves the
synthetic artifact ``tests/fixtures/api/vol1_models_synthetic.json``: nothing
binds a port or touches the network, and no real data is read. Requests come
from the seeded stdlib generator CI's Docker job also posts
(``tests/api_synthetic.py``).

The import invariant is checked two ways. ``src/api/``
may import, from the repo, only ``src.api`` and the numpy core
``src.vol1_core``; the core may import only the standard library, numpy and
itself. A static check reads every import statement in both packages,
including those inside functions, which an import-time check never executes.
A fresh interpreter records what ``import src.api.app`` loads, which catches
transitive imports. The second needs its own process because this pytest
process has already imported the model code through other test modules, so
its ``sys.modules`` says nothing about what the API loads.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import json
import logging
import subprocess
import sys
from collections.abc import Iterator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from scripts.vol1_prereg003_run import EXPECTED_FILE_SHA256
from src.api.app import app, create_app
from src.api.artifact import (
    MODELS_PATH,
    MODELS_PATH_ENV,
    ArtifactError,
    load_served_models,
)
from src.api.limits import MAX_BODY_BYTES, BodySizeLimit
from src.api.schemas import (
    ForecastResponse,
    GarchModelRef,
    HarModelRef,
    RVForecasts,
    ServedModelRefs,
)
from src.vol1_core.contract import MAX_CLOSES, MAX_DAYS, forecast_both
from tests.api_synthetic import DAYS, LAST_DAY, hourly_closes, request_body

REPO_ROOT = Path(__file__).resolve().parents[1]
API_SOURCES = sorted((REPO_ROOT / "src" / "api").rglob("*.py"))
CORE_SOURCES = sorted((REPO_ROOT / "src" / "vol1_core").rglob("*.py"))
SYNTHETIC = REPO_ROOT / "tests" / "fixtures" / "api" / "vol1_models_synthetic.json"
GENERATOR = REPO_ROOT / "tests" / "api_synthetic.py"

# Third-party packages the image must not load: fitting libraries, and
# the research and registry stack the numpy core replaces.
FITTING_LIBRARIES = frozenset(
    {
        "arch",
        "statsmodels",
        "scipy",
        "sklearn",
        "hmmlearn",
        "pandas",
        "pandera",
        "pyarrow",
        "mlflow",
    }
)

# Repo packages the API may import: itself and the numpy core.
SERVED_PACKAGES = frozenset({"api", "vol1_core"})

# What the core may import besides the standard library and itself.
CORE_THIRD_PARTY = frozenset({"numpy"})

# A plausible RV_{t+1}: (2 % daily volatility)².
RV = 4e-4

Body = dict[str, Any]


def _close(open_time: str, close: float = 65_000.0) -> dict[str, object]:
    return {"open_time": open_time, "close": close}


def _body(*closes: dict[str, object], symbol: str = "BTCUSDT") -> dict[str, object]:
    return {"symbol": symbol, "closes": list(closes)}


def _imported_modules(path: Path) -> list[str]:
    """Absolute module names imported anywhere in ``path``, relative ones resolved.

    ``from a import b`` yields both ``a`` and ``a.b``, so that
    ``from src import models`` is seen as ``src.models``.
    """
    package = path.relative_to(REPO_ROOT).parent.parts
    names: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            parts = list(package[: len(package) - node.level + 1]) if node.level else []
            base = ".".join([*parts, *([node.module] if node.module else [])])
            names.append(base)
            names.extend(f"{base}.{alias.name}" for alias in node.names)
    return names


def _is_model_code(module: str) -> bool:
    parts = module.split(".")
    if parts[0] in FITTING_LIBRARIES:
        return True
    return parts[0] == "src" and len(parts) > 1 and parts[1] not in SERVED_PACKAGES


def _is_allowed_in_core(module: str) -> bool:
    parts = module.split(".")
    if parts[0] in sys.stdlib_module_names or parts[0] in CORE_THIRD_PARTY:
        return True
    return parts[0] == "src" and (len(parts) == 1 or parts[1] == "vol1_core")


def _without_bar(body: Body, open_time: str) -> Body:
    out = copy.deepcopy(body)
    out["closes"] = [c for c in out["closes"] if c["open_time"] != open_time]
    return out


def _last(body: Body, n: int) -> Body:
    out = copy.deepcopy(body)
    out["closes"] = out["closes"][-n:]
    return out


def _flat_origin_day(body: Body) -> Body:
    """The origin day's 25 closes all equal, so ``RV_t = 0``."""
    out = copy.deepcopy(body)
    level = out["closes"][-25]["close"]
    for close in out["closes"][-25:]:
        close["close"] = level
    return out


def _stamp(day: date, hour: int) -> str:
    return f"{day.isoformat()}T{hour:02d}:00:00Z"


def _response(target_day: date) -> ForecastResponse:
    return ForecastResponse(
        symbol="BTCUSDT",
        origin=date(2026, 9, 10),
        target_day=target_day,
        prereg="PREREG-003",
        forecasts=RVForecasts(log_har_rv=RV, garch_1_1_t=RV),
        models=ServedModelRefs(
            log_har_rv=HarModelRef(
                name="vol1-log-har-rv", registry_version=1, as_of=date(2026, 9, 11)
            ),
            garch_1_1_t=GarchModelRef(
                name="vol1-garch-1-1-t", registry_version=1, as_of=date(2026, 9, 11)
            ),
        ),
        garch_run_days=104,
    )


VALID_BODY: Body = request_body()

TINY_BODY = _body(
    _close("2026-09-10T23:00:00Z"),
    _close("2026-09-11T00:00:00Z", 65_100.0),
    _close("2026-09-11T01:00:00+00:00", 65_050.0),
)

CONTRACT_CASES: list[tuple[Body, str]] = [
    ({**VALID_BODY, "closes": VALID_BODY["closes"][:-1]}, "origin_not_bar_23"),
    (_without_bar(VALID_BODY, _stamp(LAST_DAY, 12)), "origin_incomplete"),
    (_flat_origin_day(VALID_BODY), "origin_rv_zero"),
    (_last(VALID_BODY, 720), "har_shortfall"),
    (
        _without_bar(VALID_BODY, _stamp(LAST_DAY - timedelta(days=50), 5)),
        "garch_shortfall",
    ),
    (request_body(last_day=date(2025, 12, 31)), "origin_before_as_of"),
]


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(create_app(SYNTHETIC)) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def api_import_closure() -> list[str]:
    """Names in ``sys.modules`` after ``import src.api.app`` in a new interpreter."""
    code = (
        "import json, sys; import src.api.app; print(json.dumps(sorted(sys.modules)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    modules: list[str] = json.loads(result.stdout)
    return modules


# --- Serving ------------------------------------------------------------------


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_forecast_returns_both_core_forecasts(client: TestClient) -> None:
    served = load_served_models(SYNTHETIC)
    pairs = hourly_closes()
    expected = forecast_both(
        served.models.log_har_rv.params(),
        served.models.garch_1_1_t.params(),
        np.array([t.replace(tzinfo=None) for t, _ in pairs], dtype="datetime64[h]"),
        np.array([c for _, c in pairs]),
    )

    response = client.post("/forecast", json=VALID_BODY)

    assert response.status_code == 200
    # The same code path on the same floats, and JSON round-trips float64.
    assert response.json()["forecasts"] == {
        "log_har_rv": expected.log_har_rv,
        "garch_1_1_t": expected.garch_1_1_t,
    }


def test_forecast_response_names_both_registered_models(client: TestClient) -> None:
    response = client.post("/forecast", json=VALID_BODY)

    body = response.json()
    assert body["origin"] == LAST_DAY.isoformat()
    assert body["target_day"] == (LAST_DAY + timedelta(days=1)).isoformat()
    assert body["prereg"] == "PREREG-003"
    assert body["garch_run_days"] == DAYS
    assert body["models"] == {
        "log_har_rv": {
            "name": "vol1-log-har-rv",
            "registry_version": 1,
            "as_of": "2026-01-01",
        },
        "garch_1_1_t": {
            "name": "vol1-garch-1-1-t",
            "registry_version": 1,
            "as_of": "2026-01-01",
        },
    }


@pytest.mark.parametrize(
    ("body", "code"),
    CONTRACT_CASES,
    ids=[
        "last-close-not-bar-23",
        "origin-day-incomplete",
        "origin-rv-zero",
        "too-short-for-har",
        "too-short-for-garch-after-a-gap",
        "origin-before-as-of",
    ],
)
def test_a_contract_rule_that_fails_returns_422_naming_it(
    client: TestClient, body: Body, code: str
) -> None:
    response = client.post("/forecast", json=body)

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["type"] == f"contract.{code}"
    assert error["loc"] == ["body", "closes"]


def test_more_than_8785_closes_returns_422(client: TestClient) -> None:
    body = request_body(n_days=MAX_DAYS)
    first = body["closes"][0]["open_time"]
    body["closes"].insert(0, _close(first.replace("T23:", "T22:")))  # one more

    response = client.post("/forecast", json=body)

    assert len(body["closes"]) == MAX_CLOSES + 1
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "too_long"


def _alternating(body: Body, low: float, high: float) -> Body:
    out = copy.deepcopy(body)
    for i, close in enumerate(out["closes"]):
        close["close"] = low if i % 2 else high
    return out


@pytest.mark.parametrize(
    ("body", "code"),
    [
        (request_body(last_day=date(9999, 12, 31)), "target_out_of_range"),
        (_alternating(VALID_BODY, 1e-200, 1e200), "forecast_undefined"),
    ],
    ids=["origin-on-the-last-representable-day", "price-ratio-overflows"],
)
def test_schema_valid_input_without_a_finite_forecast_returns_422(
    client: TestClient, body: Body, code: str
) -> None:
    # The spec bounds neither open times nor prices; these must not be a 500.
    response = client.post("/forecast", json=body)

    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["type"] == f"contract.{code}"


def test_closes_spanning_more_than_366_days_return_422(client: TestClient) -> None:
    # Few closes, wide span: valid in every other way, so only the span limit
    # stops the core from building a 400-day grid.
    body = copy.deepcopy(VALID_BODY)
    body["closes"].insert(0, _close("2025-09-01T00:00:00Z"))

    response = client.post("/forecast", json=body)

    assert len(body["closes"]) < MAX_CLOSES
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "closes"]
    assert "366 days" in error["msg"]


def test_the_longest_request_fits_under_the_cap_and_is_served(
    client: TestClient,
) -> None:
    # The roomiest plausible encoding: indent=4, "+00:00" offsets, and closes
    # with six integer digits and full float precision.
    closes = [
        {"open_time": t.isoformat(), "close": c * 1.9}
        for t, c in hourly_closes(MAX_DAYS)
    ]
    text = json.dumps({"symbol": "BTCUSDT", "closes": closes}, indent=4)

    response = client.post(
        "/forecast", content=text, headers={"content-type": "application/json"}
    )

    assert len(closes) == MAX_CLOSES
    assert len(text.encode()) <= MAX_BODY_BYTES
    assert response.status_code == 200
    assert response.json()["garch_run_days"] == MAX_DAYS


def test_a_body_over_the_cap_returns_413(client: TestClient) -> None:
    response = client.post(
        "/forecast",
        content=b" " * (MAX_BODY_BYTES + 1),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 413


def test_a_body_over_the_cap_without_a_declared_length_returns_413(
    client: TestClient,
) -> None:
    chunk = b" " * (1 << 16)
    chunks = iter([chunk] * (MAX_BODY_BYTES // len(chunk) + 1))

    response = client.post(
        "/forecast", content=chunks, headers={"content-type": "application/json"}
    )

    assert response.status_code == 413


def test_body_limit_counts_across_streamed_messages() -> None:
    # TestClient hands the app a body in one message; a server streams it.
    chunk = b" " * (1 << 16)
    messages = [
        {"type": "http.request", "body": chunk, "more_body": True}
        for _ in range(MAX_BODY_BYTES // len(chunk) + 1)
    ]
    sent: list[dict[str, Any]] = []
    reached: list[bool] = []

    async def receive() -> dict[str, Any]:
        return messages.pop(0)

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        reached.append(True)

    scope = {"type": "http", "method": "POST", "path": "/forecast", "headers": []}
    asyncio.run(BodySizeLimit(inner)(scope, receive, send))

    assert reached == []
    assert sent[0]["status"] == 413


def _drive(
    middleware_scope: dict[str, Any], messages: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[bool]]:
    """Run BodySizeLimit over ``messages``; return what it sent and whether the app ran."""
    sent: list[dict[str, Any]] = []
    reached: list[bool] = []

    async def receive() -> dict[str, Any]:
        if not messages:
            raise AssertionError("the body was read past its last message")
        return messages.pop(0)

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    async def inner(scope: Any, receive: Any, send: Any) -> None:
        reached.append(True)

    asyncio.run(BodySizeLimit(inner)(middleware_scope, receive, send))
    return sent, reached


def test_body_limit_refuses_a_declared_length_over_the_cap_unread() -> None:
    declared = str(MAX_BODY_BYTES + 1).encode()
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/forecast",
        "headers": [(b"content-length", declared)],
    }

    sent, reached = _drive(scope, [])  # any read would raise

    assert reached == []
    assert sent[0]["status"] == 413


def test_body_limit_stops_when_the_client_disconnects_mid_body() -> None:
    scope = {"type": "http", "method": "POST", "path": "/forecast", "headers": []}
    messages = [
        {"type": "http.request", "body": b"{", "more_body": True},
        {"type": "http.disconnect"},
    ]

    sent, reached = _drive(scope, messages)

    assert (sent, reached) == ([], [])


def test_a_body_at_the_cap_is_read(client: TestClient) -> None:
    response = client.post(
        "/forecast",
        content=b" " * MAX_BODY_BYTES,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422  # read and parsed, not refused by size


# --- Start-up -------------------------------------------------------------------


def test_startup_refuses_a_missing_artifact(tmp_path: Path) -> None:
    with pytest.raises(ArtifactError, match="cannot read"):
        with TestClient(create_app(tmp_path / "absent.json")):
            pass


def test_startup_refuses_an_invalid_artifact(tmp_path: Path) -> None:
    payload = json.loads(SYNTHETIC.read_text(encoding="utf-8"))
    payload["models"]["garch_1_1_t"]["converged"] = False
    path = tmp_path / "vol1_models.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ArtifactError, match="converged"):
        with TestClient(create_app(path)):
            pass


def test_startup_logs_what_it_serves_on_a_logger_uvicorn_shows(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Uvicorn's log config handles "uvicorn.error" and nothing under "src", so
    # a line on the module's own logger never reaches the console. Distinct
    # versions catch a swapped pair.
    payload = json.loads(SYNTHETIC.read_text(encoding="utf-8"))
    payload["models"]["log_har_rv"]["registry_version"] = 3
    payload["models"]["garch_1_1_t"]["registry_version"] = 7
    path = tmp_path / "vol1_models.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        with TestClient(create_app(path)):
            pass

    lines = [r.getMessage() for r in caplog.records if r.name == "uvicorn.error"]
    assert lines == [
        "serving vol1-log-har-rv v3 and vol1-garch-1-1-t v7, "
        f"as of 2026-01-01, from {path}"
    ]


def test_the_module_app_serves_the_artifact_named_by_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CI's Docker job serves the synthetic artifact this way until gate 2.
    monkeypatch.setenv(MODELS_PATH_ENV, str(SYNTHETIC))

    with TestClient(app) as test_client:
        response = test_client.post("/forecast", json=VALID_BODY)

    assert response.status_code == 200


@pytest.mark.skipif(
    not MODELS_PATH.exists(), reason="the served-models artifact is absent"
)
def test_committed_artifact_is_valid() -> None:
    served = load_served_models(MODELS_PATH)

    assert served.data.file_sha256 == EXPECTED_FILE_SHA256
    assert served.as_of == date(2026, 9, 11)
    assert served.git_sha != "0" * 40 and served.mlflow_run_id != "0" * 32


# --- The request schema -------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            _body(_close("2026-09-11T00:00:00Z"), symbol="ETHUSDT"), id="other-symbol"
        ),
        pytest.param(_body(_close("2026-09-11T00:00:00Z", 0.0)), id="zero-close"),
        pytest.param(_body(_close("2026-09-11T00:00:00Z", -1.0)), id="negative-close"),
        pytest.param(_body(_close("2026-09-11T00:00:00")), id="naive-time"),
        pytest.param(_body(_close("2026-09-11T02:00:00+02:00")), id="non-utc-offset"),
        pytest.param(_body(_close("2026-09-11T00:30:00Z")), id="off-the-hour"),
        pytest.param(
            _body(_close("2026-09-11T01:00:00Z"), _close("2026-09-11T01:00:00Z")),
            id="duplicate-time",
        ),
        pytest.param(
            _body(_close("2026-09-11T01:00:00Z"), _close("2026-09-11T00:00:00Z")),
            id="decreasing-time",
        ),
        pytest.param({**TINY_BODY, "returns": [0.01]}, id="unknown-field"),
        pytest.param(
            _body({**_close("2026-09-11T00:00:00Z"), "volume": 1.0}),
            id="unknown-close-field",
        ),
        pytest.param({"symbol": "BTCUSDT"}, id="missing-closes"),
        pytest.param(_body(), id="no-closes"),
    ],
)
def test_malformed_forecast_request_returns_422(
    client: TestClient, body: dict[str, object]
) -> None:
    response = client.post("/forecast", json=body)

    assert response.status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_close_returns_422(client: TestClient, token: str) -> None:
    # Sent as raw text: a JSON encoder would refuse these tokens before the request.
    raw = (
        '{"symbol": "BTCUSDT", "closes": '
        f'[{{"open_time": "2026-09-11T00:00:00Z", "close": {token}}}]}}'
    )

    response = client.post(
        "/forecast", content=raw, headers={"content-type": "application/json"}
    )

    assert response.status_code == 422


def test_validation_error_body_omits_the_input(client: TestClient) -> None:
    response = client.post("/forecast", json=_body(_close("2026-09-11T00:00:00Z", 0.0)))

    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "closes", 0, "close"]
    assert "input" not in error


# --- The response schema ------------------------------------------------------


def test_forecast_response_accepts_a_one_day_horizon() -> None:
    assert _response(date(2026, 9, 11)).target_day == date(2026, 9, 11)


@pytest.mark.parametrize(
    "target_day",
    [date(2026, 9, 10), date(2026, 9, 12)],
    ids=["same-day", "two-days"],
)
def test_forecast_response_rejects_other_horizons(target_day: date) -> None:
    with pytest.raises(ValidationError, match="origin \\+ 1 day"):
        _response(target_day)


@pytest.mark.parametrize("field", ["log_har_rv", "garch_1_1_t"])
@pytest.mark.parametrize("value", [0.0, -RV, float("inf"), float("nan")])
def test_rv_forecast_must_be_positive_and_finite(field: str, value: float) -> None:
    forecasts = {"log_har_rv": RV, "garch_1_1_t": RV, field: value}

    with pytest.raises(ValidationError):
        RVForecasts.model_validate(forecasts)


# --- The import invariant -------------------------------------------------------


def test_api_and_core_sources_are_found() -> None:
    # Guards the parametrized static checks below against an empty glob.
    assert {p.name for p in API_SOURCES} >= {"__init__.py", "app.py", "schemas.py"}
    assert {p.name for p in CORE_SOURCES} >= {"__init__.py", "garch.py", "har.py"}


@pytest.mark.parametrize("path", API_SOURCES, ids=lambda p: p.name)
def test_api_source_imports_only_the_api_and_the_core(path: Path) -> None:
    offending = [m for m in _imported_modules(path) if _is_model_code(m)]

    assert offending == []


@pytest.mark.parametrize("path", CORE_SOURCES, ids=lambda p: p.name)
def test_core_source_imports_only_numpy_and_the_standard_library(path: Path) -> None:
    offending = [m for m in _imported_modules(path) if not _is_allowed_in_core(m)]

    assert offending == []


def test_synthetic_request_generator_uses_only_the_standard_library() -> None:
    # CI's Docker job runs it with the runner's bare python3.
    imported = {m.split(".")[0] for m in _imported_modules(GENERATOR)}

    assert imported <= set(sys.stdlib_module_names)


def test_api_import_loads_no_repo_module_outside_the_api_and_the_core(
    api_import_closure: list[str],
) -> None:
    repo_modules = [m for m in api_import_closure if m.split(".")[0] == "src"]

    outside = [
        m for m in repo_modules if m != "src" and m.split(".")[1] not in SERVED_PACKAGES
    ]

    assert outside == []


def test_api_import_loads_no_fitting_library(api_import_closure: list[str]) -> None:
    loaded = {m.split(".")[0] for m in api_import_closure}

    assert loaded & FITTING_LIBRARIES == set()
