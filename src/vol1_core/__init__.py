"""numpy-only forecast core of PREREG-003, served by ``src/api`` (ADR-014).

The service computes both PREREG-003 forecasts with this package and nothing
else from ``src``. It holds the transform from hourly closes to daily ``RV``,
``r`` and completeness (§1–2), the log-HAR forecast (§3 M1), the GARCH(1,1)
filter and one-step forecast (§3 M2, VOL-PRE-06), and the request contract
(ADR-014). It fits nothing.

Invariant: modules here import only the standard library, ``numpy`` and
``src.vol1_core`` itself, so the image needs no pandas, scipy, arch or
statsmodels. ``tests/test_api.py`` checks it statically.

The research functions (``src.stats.realized.daily_realized``,
``src.models.har.forecast_har``, ``src.models.garch_t.forecast_garch_t``)
produced the recorded PREREG-003 result and stay as reviewed. This core is a
second implementation of the same equations; ``tests/test_vol1_core.py``
proves parity with them at rtol 1e-12.
"""
