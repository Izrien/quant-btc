"""Repository-wide pytest configuration."""

from __future__ import annotations

import os

# MLflow 3 sends usage telemetry by default. Set before any test module
# imports mlflow, so the registry tests make no network call.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
