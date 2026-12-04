"""Centralized configuration: paths and project constants.

This module is the single source of truth for all filesystem paths. Every
other module imports paths from here rather than constructing them
independently.

Why centralize paths?
    If the project moves, or if data lives in a different location on
    a different machine, you change ONE file — this one. Every notebook
    and module that does `from src.utils.config import PATHS` keeps working.

Why pathlib?
    Path objects are composable (BASE / "data" / "raw"), carry methods
    (.exists(), .mkdir()), and work cross-platform. String concatenation
    for paths is a class of bugs waiting to happen.

Usage:
    from src.utils.config import PATHS

    data_file = PATHS.raw_data / "btc_hourly.parquet"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Project root, computed from this file's location (src/utils/config.py).
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProjectPaths:
    """Immutable container for all project paths.

    frozen=True means these can't be accidentally reassigned at runtime.
    All paths are resolved (absolute) to avoid relative path confusion.

    Attributes:
        root: Project root directory.
        src: Source code directory.
        raw_data: Raw data files (gitignored).
        processed_data: Processed/cleaned data (gitignored).
        perp_data: USDⓈ-M perpetual klines + funding, one folder per symbol
            (gitignored; SA-0, PREREG-000 §2 — the path encodes the market).
        reports: Generated reports and analysis documents.
    """

    root: Path = field(default_factory=lambda: _PROJECT_ROOT)
    src: Path = field(default_factory=lambda: _PROJECT_ROOT / "src")
    raw_data: Path = field(default_factory=lambda: _PROJECT_ROOT / "data" / "raw")
    processed_data: Path = field(
        default_factory=lambda: _PROJECT_ROOT / "data" / "processed"
    )
    perp_data: Path = field(
        default_factory=lambda: _PROJECT_ROOT / "data" / "perp" / "um"
    )
    reports: Path = field(default_factory=lambda: _PROJECT_ROOT / "reports")

    def ensure_dirs(self) -> None:
        """Create all directories if they don't exist.

        Call this once at project setup or in scripts that generate output.
        Code that only reads data does not need to call it.
        """
        for path_field in [
            self.raw_data,
            self.processed_data,
            self.perp_data,
            self.reports,
        ]:
            path_field.mkdir(parents=True, exist_ok=True)


# Singleton instance — import this, not the class.
PATHS = ProjectPaths()
