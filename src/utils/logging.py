"""Logging configuration for the quant-btc project.

Why logging instead of print()?
    1. Log levels: DEBUG for development noise, INFO for normal flow,
       WARNING for recoverable issues, ERROR for failures. print() is
       all-or-nothing.
    2. Structured output: timestamps, module names, levels — all automatic.
    3. Redirectable: file, console, or both. print() only goes to stdout.
    4. In a long-running service, proper logging is the difference between
       diagnosing a 3 AM failure and being blind.

Usage:
    from src.utils.logging import get_logger

    logger = get_logger(__name__)
    logger.info("Fetched %d candles for %s", len(df), symbol)
    logger.warning("ADF test p-value %.4f — borderline stationarity", p_val)
"""

from __future__ import annotations

import logging
import sys


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create a configured logger for a module.

    Each module gets its own named logger. The name should be __name__
    so log output shows which module produced it.

    Args:
        name: Logger name — use __name__ from the calling module.
        level: Minimum log level. Default INFO for normal use.

    Returns:
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers if get_logger is called multiple times
    if not logger.handlers:
        logger.setLevel(level)

        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger
