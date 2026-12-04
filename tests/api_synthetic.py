"""A seeded synthetic ``POST /forecast`` request, standard library only.

``tests/test_api.py`` posts it in-process, and CI's Docker job posts it to the
container with the runner's bare ``python3 -m tests.api_synthetic``, so this
module imports nothing outside the standard library
(``tests/test_api.py`` checks that).

The window ends at bar 23 of :data:`LAST_DAY`, 2026-10-20. That is on or after
the as-of date of both the real artifact (2026-09-11) and the synthetic one
(2026-01-01), so the same request is served against either.
"""

from __future__ import annotations

import json
import math
import random
import sys
from datetime import UTC, date, datetime, timedelta

SEED = 20261021
"""``tests.vol1_synthetic.SEED``; restated, not imported, to stay stdlib-only."""

LAST_DAY = date(2026, 10, 20)
"""The origin ``t`` of the default request."""

DAYS = 120
"""Complete days in the default request: more than ``B = 104``."""

HOURS_PER_DAY = 24

START_PRICE = 65_000.0
"""First close, in USDT."""

DAILY_VOL = 0.02
"""Daily volatility of the log price; each hour gets ``DAILY_VOL / √24``."""


def hourly_closes(
    n_days: int = DAYS, last_day: date = LAST_DAY, seed: int = SEED
) -> list[tuple[datetime, float]]:
    """``24·n_days + 1`` consecutive hourly closes ending at bar 23 of ``last_day``.

    The first close is bar 23 of the day before the window, so all ``n_days``
    days are complete. Log returns are i.i.d. Gaussian, hence never zero.

    Args:
        n_days: Complete days in the window.
        last_day: The window's last day, the origin ``t``.
        seed: Seed of the random generator.

    Returns:
        ``(open_time, close)`` pairs, open times in UTC on the hour.
    """
    rng = random.Random(seed)
    end = datetime(last_day.year, last_day.month, last_day.day, 23, tzinfo=UTC)
    first = end - timedelta(hours=HOURS_PER_DAY * n_days)
    hourly_sd = DAILY_VOL / math.sqrt(HOURS_PER_DAY)
    price = START_PRICE
    closes = []
    for i in range(HOURS_PER_DAY * n_days + 1):
        closes.append((first + timedelta(hours=i), price))
        price *= math.exp(rng.gauss(0.0, hourly_sd))
    return closes


def request_body(
    n_days: int = DAYS, last_day: date = LAST_DAY, seed: int = SEED
) -> dict[str, object]:
    """The JSON body of a valid request built from :func:`hourly_closes`.

    Args:
        n_days: Complete days in the window.
        last_day: The window's last day, the origin ``t``.
        seed: Seed of the random generator.

    Returns:
        ``{"symbol": "BTCUSDT", "closes": [{"open_time": ..., "close": ...}, ...]}``.
    """
    return {
        "symbol": "BTCUSDT",
        "closes": [
            {"open_time": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "close": c}
            for t, c in hourly_closes(n_days, last_day, seed)
        ],
    }


def main() -> int:
    """Write the default request to stdout as JSON.

    Returns:
        0.
    """
    json.dump(request_body(), sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
