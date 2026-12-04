# Development setup

CI runs Python 3.11 (`requirements.lock.pyversion`). Local development uses a
project virtual environment; nothing is installed into the global interpreter.

```bash
python -m venv .venv               # Windows: py -3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev,api,mlflow]" -c requirements-api.txt
pip install -r requirements.txt -r requirements-api.txt
pip check
pre-commit install
```

This is CI's install sequence (`docs/dependency_lock.md`). The `mlflow` extra
holds the local model registry of the served fits (ADR-014); the tests need it,
the service image does not. MLflow 3 sends usage telemetry by default, so set
`MLFLOW_DISABLE_TELEMETRY=true` and `DO_NOT_TRACK=true` in the shell that runs
it (`tests/conftest.py` and the fit script set both before importing MLflow).

`pre-commit install` also adds a local hook that runs `mypy src` once per
commit that stages a Python file under `src/`.
- **Which venv runs it.** `scripts/hooks/mypy_src.sh` finds the venv by path,
  active or not: `$VIRTUAL_ENV`, then this checkout's `.venv`, then the main
  checkout's `.venv`.
- **No venv found.** The hook fails rather than run whatever mypy is first on
  PATH, which may belong to another Python.
- **Windows.** The hook needs `sh`, and git puts it on a hook's PATH. To run
  the hooks outside a commit, use Git Bash or `git hook run pre-commit`.

CI's Python 3.11 `mypy src` stays authoritative.

The forecasting service (`src/api/`) serves
`src/api/artifacts/vol1_models.json` (ADR-014). To serve the synthetic artifact
instead, point it there:

```bash
QUANT_BTC_VOL1_MODELS=tests/fixtures/api/vol1_models_synthetic.json uvicorn src.api.app:app
docker compose -f compose.yaml -f compose.ci.yaml up --build --wait   # the same, in Docker
python -m tests.api_synthetic > request.json   # a valid synthetic request
curl -X POST -H 'content-type: application/json' --data-binary @request.json http://127.0.0.1:8000/forecast
```

The served fits' MLflow registry is a local SQLite store, outside the checkout
at gate 2 (ADR-014). `scripts/vol1_serving_fit.py` requires `--store-root`
and has no default, so the store never lands in a checkout by omission. To
browse it:
`mlflow ui --backend-store-uri sqlite:///E:/quant-btc-mlflow/mlflow.db`.

The checks CI runs:
- `ruff check .` and `ruff format --check .`;
- `mypy src`;
- `pytest tests/ -q --cov=src --cov-report=term-missing:skip-covered --cov-fail-under=90`;
- gitleaks;
- the API container: `/health` must answer 200, and `/forecast` must serve
  the synthetic request.

The test step fails if line coverage of `src/` drops below 90 % (v1 plan 2.8
asks for 80 %; the floor keeps a margin below the measured level).
`pytest-cov` comes with the `dev` extra.
