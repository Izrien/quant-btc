# Dependency lockfile — purpose and provenance

> Moved out of `requirements.lock` on 2026-09-12 (relock ruling). The lock is a
> generated file: `pip-compile` overwrites its header on every run, so the
> hand-written record lives here instead. Keep this in step with
> `.github/workflows/relock.yml`.

## What `requirements.lock` is

`requirements.lock` is the quant-btc dependency lockfile. It is
pip-consumable (pip-tools / requirements format), so any environment with plain
pip can install it.

It covers **all** `pyproject.toml` dependencies including the `dev`, `api` and
`mlflow` extras; the packages absent from `requirements.txt` (for example
`hmmlearn`, `joblib` and MLflow's closure) are pinned there.

The `mlflow` extra (ADR-014) pins `mlflow==3.18.0` exactly (3.16.1 until
2026-12-04, when the supply-chain fix moved it for its known advisories). It
serves the local model registry of `scripts/vol1_serving_fit.py` and its tests,
and never enters the image.

The `dev` extra pins `pytest-cov==7.1.0` exactly (v1 plan 2.8). CI's test step
measures line coverage of `src/` with it and fails below 90 %. Its `coverage`
dependency is pinned beside it, `coverage==7.16.2`, so every pin is at least
14 days old. Both are pinned in the lock.

`requirements.txt` is the hand-maintained runtime subset and must remain a
consistent subset of the lock (see its own header).

`requirements-api.txt` is the exact dependency closure of the forecasting
service image, the `api` extra and its transitives. The image installs it with
`--no-deps` and then runs `pip check`, so the file must list the whole closure.
The relock passes it as a constraint file (`-c`), so the lock pins those
packages at exactly these versions. A version bump for any of them starts in
`requirements-api.txt`.

## Resolution interpreter and platform

The lock is resolved on **Python 3.11 / Linux** by the manually dispatched
workflow `.github/workflows/relock.yml` (“Relock (Python 3.11)”):

```
pip-compile --all-extras -c requirements-api.txt [--upgrade-package name==version ...] --output-file=requirements.lock pyproject.toml
python --version > requirements.lock.pyversion
```

CI runs Python 3.11 (ruff `target-version = py311`), so 3.11 is the
authoritative resolution. Environment-marker
differences between 3.11 and the 3.13 developer interpreter are expected and
show up as different pins (for example `numpy`, `scipy`) and different
platform-conditional packages (Windows: `colorama`, `pywinpty`, `winloop`;
Linux: `pexpect`, `ptyprocess`, `uvloop`). `requirements.lock.pyversion`
records the interpreter that produced the committed lock.

## How to relock

1. Push the branch, dispatch “Relock (Python 3.11)” on it. pip-compile keeps
   every existing pin unless the optional `upgrade` input names it:
   space-separated `name==version` tokens, one `--upgrade-package` each. A
   token of any other shape fails the job before anything resolves.
2. Download the `requirements-lock-py311` artifact; commit both files.
3. In the commit body, classify every change: (a) the intended dependency
   change and its transitives, (b) interpreter-driven pin moves,
   (c) platform-driven package swaps. Anything outside those three classes
   needs an explanation before merge.

## What installs from what

| Consumer | Installs from | Source |
|---|---|---|
| CI | `pip install -e ".[dev,api,mlflow]" -c requirements-api.txt`, then `pip install -r requirements.txt -r requirements-api.txt`, then `pip check` — **not** the lock | `.github/workflows/ci.yml` |
| Developer | the CI sequence (`docs/dev_setup.md`) | `docs/dev_setup.md` |
| API image | `pip install --no-deps -r requirements-api.txt`, then `pip check` | `Dockerfile` |
| Served fit | the CI sequence with `-c requirements.lock` added to the first install, so MLflow's closure sits at the relocked pins | ADR-014 |

The first CI install resolves under `-c requirements-api.txt`, as the relock
does, so the second install cannot silently move a pin the first one chose:
`opentelemetry-sdk` pins `opentelemetry-api` exactly, and pip only warns when a
later install breaks that. `pip check` turns any such warning into a failure.

No consumer installs from `requirements.lock` automatically today. It is the
reproducibility record: `pip install` from the lockfile reproduces the
environment.
