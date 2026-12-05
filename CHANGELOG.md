# Changelog

## [Unreleased]

### Changed

- CI actions moved to their Node.js 24 releases, pinned by SHA: actions/checkout
  v7.0.1, actions/setup-python v7.1.0 and actions/upload-artifact v7.0.2.

### Removed

- python-dotenv as a direct dependency, since nothing imports it. It stays in
  requirements.lock as a dependency of mlflow-skinny (the `mlflow` extra) and
  was never in the image.

## [1.0.0] - 2026-12-04

First public release.

- PREREG-003: log-HAR-RV against GARCH(1,1)-t on BTCUSDT, run once and scored
  with QLIKE and a Diebold–Mariano test; the report and its tables are in
  `reports/`.
- A FastAPI forecasting service that serves both models side by side from a
  numpy-only core and a committed artifact (ADR-014).
- A container image and a compose stack: non-root, read-only, loopback only.
- CI with lint, types, tests at 90 % coverage or more, a secret scan, image and
  kind checks, and a release workflow that scans with Trivy before pushing.
- Kubernetes manifests and a Terraform EKS reference design, validated and not
  deployed (ADR-016).
