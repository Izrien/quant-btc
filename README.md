# quant-btc

A pre-registered comparison of two next-day volatility forecasts for the
BTCUSDT perpetual, log-HAR-RV and GARCH(1,1)-t, and a small service that
serves both. The comparison was registered before it was run
([PREREG-003](docs/prereg/003_vol1_volatility.md)), run once, and scored with
QLIKE loss and a Diebold–Mariano test with Newey–West standard errors.

## Results

Over 731 scored days (2024-09-11 to 2026-09-11), log-HAR-RV forecasts
next-day realized variance with lower QLIKE loss than GARCH(1,1)-t: mean loss
differential −0.07686, DM = −5.64, p = 1.65e-08. One series supports no claim
about other assets or periods. The service serves both forecasts side by side,
unranked.

- [Run report](reports/vol1_prereg003_2026-10-22.md), with its
  [JSON record](reports/vol1_prereg003_2026-10-22.json) and the
  [daily](reports/vol1_prereg003_2026-10-22_daily.csv) and
  [block](reports/vol1_prereg003_2026-10-22_blocks.csv) tables.
- [Pre-registration](docs/prereg/003_vol1_volatility.md) and its deferred
  panel extension ([003b](docs/prereg/003b_vol_panel_deferred.md)).
- Background: [return characteristics](reports/crypto_return_characteristics_v1.md)
  and [statistical characterization](reports/statistical_characterization_v1.md)
  of BTC, ETH and BNB.
- The [research rules](docs/research_rules.md) the study follows.

## Run the tests

Python 3.11 (CI's version).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,api,mlflow]" -c requirements-api.txt
pip install -r requirements.txt -r requirements-api.txt
pip check

ruff check . && ruff format --check .
mypy src
pytest tests/ -q --cov=src --cov-report=term-missing:skip-covered --cov-fail-under=90
```

Tests that call Binance's public API or its data archive are marked `network`
and deselected by default (`pytest -m network` runs them). No API key is
needed. Setup details: [docs/dev_setup.md](docs/dev_setup.md).

## Run the API

The image holds the fits in `src/api/artifacts/vol1_models.json` and a
numpy-only forecast core. It needs no credentials and no data volume.

```bash
docker compose up --build --wait                # API on 127.0.0.1:8000
curl http://127.0.0.1:8000/health               # {"status":"ok"}
python -m tests.api_synthetic > request.json    # a seeded synthetic request
curl -X POST -H 'content-type: application/json' \
     --data-binary @request.json http://127.0.0.1:8000/forecast
docker compose down
```

A request carries hourly closes (at least 2,497, ending at bar 23 of a day);
the answer holds both forecasts of the next day's realized variance and the
fit behind each. The contract is in [ADR-014](docs/adr/014-serving-vol1.md).

On a local [kind](https://kind.sigs.k8s.io/) cluster, the same image runs as
two replicas behind a ClusterIP Service:

```bash
docker build -t quant-btc-api:local .
kind create cluster
kind load docker-image quant-btc-api:local
kubectl apply -k k8s/overlays/kind
kubectl port-forward service/quant-btc-api 8000:8000   # then the calls above
```

## Pipeline

- **CI** (`.github/workflows/ci.yml`): ruff, mypy, tests with at least 90 %
  line coverage of `src/`, a gitleaks scan, the image built and checked under
  compose (`/health`, `/forecast`, non-root), the image deployed to a kind
  cluster and checked again, and the Terraform checks.
- **Release** (`.github/workflows/release.yml`): a `v*` tag builds the image
  once, scans it with Trivy, runs the kind checks and only then pushes it to
  GitHub's container registry. Its EKS deploy job is disabled.
- **Kubernetes** (`k8s/`): a Kustomize base and two overlays, `kind` (tested
  in CI) and `eks`.
- **Terraform** (`infra/terraform/`): a reference design of an EKS target (a
  registry, a VPC, the cluster and a GitHub OIDC role). CI validates and lints
  it; it is not deployed.

Design records: [ADR-014](docs/adr/014-serving-vol1.md) (serving) and
[ADR-016](docs/adr/016-deployment-pipeline.md) (deployment pipeline).

## License and data

The code and documentation are MIT-licensed ([LICENSE](LICENSE)). The Binance
market data samples in `tests/fixtures/perp/` and the results computed from
Binance market data carry their own terms; see [NOTICE](NOTICE).

This is research, not financial advice.
