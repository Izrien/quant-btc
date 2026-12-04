"""Tests for the SA-0 perpetual-futures data layer.

Pre-registered in ``docs/prereg/000_sa0_perp_data.md`` §7.  Tier-1 gates are
exact; Tier-2 gates are statistical investigation triggers.  Tests that hit
the network are marked ``network`` and deselected in CI; their raw outputs
are pasted into the PR body as evidence.

| Test                                   | Tier | Network |
|----------------------------------------|------|---------|
| test_schema_rejects_spot_frame         | T1-d | no      |
| test_perp_klines_match_archive         | T1-a | yes     |
| test_perp_klines_differ_from_spot      | T1-b | yes     |
| test_cross_venue_gap_distribution      | T2-a | yes     |
| TestGetPerpKlines / TestGetFundingRates| unit | no      |
| TestPerpClientRetry                    | unit | no      |
| test_funding_rows_complete             | T1-c (A3) | no (fixtures 8h + 4h) |
| test_funding_rows_complete_universe    | T1-c (A3) | yes     |
| test_basis_predicts_funding            | T2-b (A3) | no (fixture) |
| test_basis_predicts_funding_universe   | T2-b (A3) | yes     |
| TestPerpLoader / TestFundingLoader     | unit | no      |
"""

from __future__ import annotations

import inspect
import json
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.errors
import pytest
import requests
from binance.exceptions import BinanceAPIException

import src.data.binance_client as bc
import src.data.funding_loader as fl
import src.data.perp_loader as pl
import src.data.schemas as sc
from src.data.schemas import (
    PERP_MARKET,
    PerpKlineSchema,
    validate_funding_frame,
    validate_perp_frame,
)
from tests import perp_network_helpers as net

# ---------------------------------------------------------------------------
# Frame builders (real DataFrames, no mocks)
# ---------------------------------------------------------------------------


def _kline_frame(n: int = 24, *, market: str | None = PERP_MARKET) -> pd.DataFrame:
    """Build a well-formed hourly kline frame; ``market=None`` omits the column.

    A frame without the ``market`` column is exactly what the spot loader
    returns: the seven kept columns on a UTC ``open_time`` index.
    """
    rng = np.random.default_rng(0)
    idx = pd.date_range("2026-09-01", periods=n, freq="h", tz="UTC", name="open_time")
    close = 60_000.0 + np.cumsum(rng.normal(0.0, 50.0, size=n))
    df = pd.DataFrame(
        {
            "open": close - 10.0,
            "high": close + 25.0,
            "low": close - 25.0,
            "close": close,
            "volume": rng.uniform(100.0, 500.0, size=n),
            "quote_volume": rng.uniform(6e6, 3e7, size=n),
            "trades": rng.integers(1_000, 50_000, size=n).astype("int64"),
        },
        index=idx,
    )
    if market is not None:
        df["market"] = market
    return df


# ---------------------------------------------------------------------------
# T1-d — schema
# ---------------------------------------------------------------------------


class TestPerpKlineSchema:
    """T1-d: ``PerpKlineSchema.validate`` raises on a spot frame, passes on perp."""

    def test_perp_frame_passes(self) -> None:
        df = _kline_frame()
        out = validate_perp_frame(df)
        assert out is df or out.equals(df)

    def test_schema_rejects_spot_frame(self) -> None:
        """A spot frame has no ``market`` column and must fail on that column."""
        spot = _kline_frame(market=None)
        assert "market" not in spot.columns
        with pytest.raises(pandera.errors.SchemaError, match="market"):
            validate_perp_frame(spot)

    def test_schema_rejects_wrong_market_value(self) -> None:
        """A frame labelled anything other than ``um_perp`` is not a perp frame."""
        mislabelled = _kline_frame(market="spot")
        with pytest.raises(pandera.errors.SchemaError, match="market"):
            validate_perp_frame(mislabelled)

    def test_schema_rejects_partially_labelled_frame(self) -> None:
        """Every row must carry the constant; one stray row fails the frame."""
        df = _kline_frame()
        df.loc[df.index[5], "market"] = "spot"
        with pytest.raises(pandera.errors.SchemaError, match="market"):
            validate_perp_frame(df)

    def test_schema_rejects_naive_index(self) -> None:
        df = _kline_frame()
        df.index = df.index.tz_localize(None)
        with pytest.raises(pandera.errors.SchemaError):
            validate_perp_frame(df)

    def test_schema_rejects_duplicate_index(self) -> None:
        df = _kline_frame()
        df = pd.concat([df, df.iloc[[3]]]).sort_index()
        with pytest.raises(pandera.errors.SchemaError):
            validate_perp_frame(df)

    def test_schema_rejects_non_positive_price(self) -> None:
        df = _kline_frame()
        df.loc[df.index[0], "close"] = 0.0
        with pytest.raises(pandera.errors.SchemaError, match="close"):
            validate_perp_frame(df)

    def test_schema_tolerates_extra_columns(self) -> None:
        """Derived fields may travel with the frame; only required ones are policed."""
        df = _kline_frame()
        df["log_ret"] = np.log(df["close"]).diff()
        validate_perp_frame(df)

    def test_model_class_is_the_public_contract(self) -> None:
        assert PerpKlineSchema.to_schema().columns["market"].checks


# ---------------------------------------------------------------------------
# Client functions — unit tests with a real stub client (no network)
# ---------------------------------------------------------------------------


class _StubFuturesClient:
    """Minimal real stand-in for ``binance.client.Client`` (no mocks).

    ``pages`` is the sequence of responses ``futures_klines`` returns in
    order; ``funding`` likewise for ``futures_funding_rate``;
    ``funding_info`` is the ``fundingInfo`` endpoint body. Every call is
    recorded so tests can assert pagination arguments.
    """

    def __init__(
        self,
        pages: list[list] | None = None,
        funding: list[list] | None = None,
        funding_info: list[dict] | None = None,
    ) -> None:
        self._pages = list(pages or [])
        self._funding = list(funding or [])
        self._funding_info = list(funding_info or [])
        self.kline_calls: list[dict] = []
        self.funding_calls: list[dict] = []
        self.info_calls = 0

    def futures_klines(self, **params: object) -> list:
        self.kline_calls.append(dict(params))
        return self._pages.pop(0) if self._pages else []

    def futures_funding_rate(self, **params: object) -> list:
        self.funding_calls.append(dict(params))
        return self._funding.pop(0) if self._funding else []

    def _request_futures_api(self, method: str, path: str, **_: object) -> list:
        assert (method, path) == ("get", "fundingInfo")
        self.info_calls += 1
        return list(self._funding_info)


def _raw_kline(open_ms: int, close: float = 60_000.0) -> list:
    """One raw 12-field kline row in the string form the API uses."""
    return [
        open_ms,
        f"{close - 10:.2f}",
        f"{close + 25:.2f}",
        f"{close - 25:.2f}",
        f"{close:.2f}",
        "123.456",
        open_ms + 3_599_999,
        "7400000.12",
        4242,
        "60.0",
        "3600000.0",
        "0",
    ]


_H = 3_600_000
_T0 = 1_756_684_800_000  # 2025-09-01 00:00:00 UTC


class TestGetPerpKlines:
    def test_attaches_market_column_and_validates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubFuturesClient(pages=[[_raw_kline(_T0 + i * _H) for i in range(24)]])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_perp_klines("BTCUSDT", "1h", "2025-09-01", "2025-09-01 23:59:59")
        assert len(df) == 24
        assert (df["market"] == PERP_MARKET).all()
        assert df.index.tz is not None and str(df.index.tz) == "UTC"
        assert df.index[0] == pd.Timestamp(_T0, unit="ms", tz="UTC")
        validate_perp_frame(df)  # idempotent

    def test_uses_futures_endpoint_with_1500_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubFuturesClient(pages=[[_raw_kline(_T0)]])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        bc.get_perp_klines("BTCUSDT", "1h", "2025-09-01")
        assert stub.kline_calls[0]["limit"] == 1500
        assert stub.kline_calls[0]["symbol"] == "BTCUSDT"
        assert stub.kline_calls[0]["startTime"] == _T0

    def test_paginates_until_short_page(self, monkeypatch: pytest.MonkeyPatch) -> None:
        full = [_raw_kline(_T0 + i * _H) for i in range(1500)]
        tail = [_raw_kline(_T0 + (1500 + i) * _H) for i in range(7)]
        stub = _StubFuturesClient(pages=[full, tail])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        monkeypatch.setattr(bc.time, "sleep", lambda _s: None)
        df = bc.get_perp_klines("ETHUSDT", "1h", "2025-09-01")
        assert len(df) == 1507
        assert len(stub.kline_calls) == 2
        assert stub.kline_calls[1]["startTime"] == _T0 + 1499 * _H + 1

    def test_empty_response_returns_empty_validated_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubFuturesClient(pages=[[]])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_perp_klines("NOPEUSDT", "1h", "2025-09-01")
        assert df.empty
        assert "market" in df.columns

    def test_spot_get_klines_signature_untouched(self) -> None:
        """PREREG-000 §2: get_klines is not flagged; no `futures` parameter exists."""
        params = inspect.signature(bc.get_klines).parameters
        assert list(params) == ["symbol", "interval", "start", "end", "use_cache"]


_BTC_INFO = {
    "symbol": "BTCUSDT",
    "adjustedFundingRateCap": "0.00300",
    "adjustedFundingRateFloor": "-0.00300",
    "fundingIntervalHours": 8,
}
_ENA_INFO = {
    "symbol": "ENAUSDT",
    "adjustedFundingRateCap": "0.02000000",
    "adjustedFundingRateFloor": "-0.02000000",
    "fundingIntervalHours": 4,
}


class TestGetFundingRates:
    """A3: 1h snapping, derived interval_hours, per-symbol cap/floor."""

    @staticmethod
    def _rec(ms: int, rate: str, sym: str = "BTCUSDT", mark: str = "60000.0") -> dict:
        return {
            "symbol": sym,
            "fundingTime": ms,
            "fundingRate": rate,
            "markPrice": mark,
            "rateType": "Regular",
        }

    def test_8h_symbol_snaps_jitter_and_derives_interval(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eight_h = 8 * _H
        recs = [self._rec(_T0 + i * eight_h + (i % 3), "0.0001") for i in range(21)]
        stub = _StubFuturesClient(funding=[recs], funding_info=[_BTC_INFO, _ENA_INFO])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_funding_rates("BTCUSDT", "2025-09-01", "2025-09-07 23:59:59")
        assert len(df) == 21
        stamps_ms = sc.epoch_ms(df.index)
        assert (stamps_ms % _H == 0).all()
        assert (df["funding_time_raw"] - stamps_ms).abs().max() <= 2
        assert (df["interval_hours"] == 8).all()
        assert (df["funding_cap"] == 0.003).all() and (
            df["funding_floor"] == -0.003
        ).all()
        assert (df["market"] == PERP_MARKET).all()
        assert stub.info_calls == 1
        assert list(df.columns) == bc.FUNDING_COLUMNS

    def test_4h_symbol_loads_with_interval_4(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        four_h = 4 * _H
        recs = [
            self._rec(_T0 + i * four_h + 1, "0.00005", sym="ENAUSDT") for i in range(12)
        ]
        stub = _StubFuturesClient(funding=[recs], funding_info=[_BTC_INFO, _ENA_INFO])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_funding_rates("ENAUSDT", "2025-09-01", "2025-09-02 23:59:59")
        assert len(df) == 12
        assert (df["interval_hours"] == 4).all()
        assert (df["funding_cap"] == 0.02).all()

    def test_interval_change_is_derived_per_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """8h → 4h migration inside the window: rows carry the interval in force."""
        stamps = [_T0 + k * 8 * _H for k in range(3)]  # 0, 8, 16
        t = stamps[-1]
        stamps += [t + k * 4 * _H for k in range(1, 5)]  # 20, 24, 28, 32
        recs = [self._rec(ms, "0.0001") for ms in stamps]
        stub = _StubFuturesClient(funding=[recs], funding_info=[_BTC_INFO])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_funding_rates("BTCUSDT", "2025-09-01")
        assert df["interval_hours"].tolist() == [8, 8, 4, 4, 4, 4, 4]

    def test_refuses_stamps_off_the_hour(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recs = [self._rec(_T0 + 30 * 60 * 1000, "0.0001")]  # 30 min off any hour
        stub = _StubFuturesClient(funding=[recs], funding_info=[_BTC_INFO])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        with pytest.raises(ValueError, match="1h boundary"):
            bc.get_funding_rates("BTCUSDT", "2025-09-01")

    def test_unlisted_symbol_gets_default_interval_and_nan_limits(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recs = [self._rec(_T0 + i * 8 * _H, "0.0001", sym="OLDUSDT") for i in range(4)]
        stub = _StubFuturesClient(funding=[recs], funding_info=[_BTC_INFO])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_funding_rates("OLDUSDT", "2025-09-01")
        assert df["funding_cap"].isna().all() and df["funding_floor"].isna().all()
        assert (df["interval_hours"] == 8).all()

    def test_paginates_on_returned_page_size(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        eight_h = 8 * _H
        page1 = [self._rec(_T0 + i * eight_h, "0.0001") for i in range(500)]
        page2 = [self._rec(_T0 + (500 + i) * eight_h, "0.0002") for i in range(10)]
        stub = _StubFuturesClient(funding=[page1, page2, []], funding_info=[_BTC_INFO])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        monkeypatch.setattr(bc.time, "sleep", lambda _s: None)
        df = bc.get_funding_rates("BTCUSDT", "2025-09-01")
        assert len(df) == 510
        assert stub.funding_calls[1]["startTime"] == _T0 + 499 * eight_h + 1
        assert stub.funding_calls[0]["limit"] == 1000

    def test_empty_history_returns_typed_empty_frame(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stub = _StubFuturesClient(funding=[[]], funding_info=[])
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        df = bc.get_funding_rates("NOPEUSDT", "2025-09-01")
        assert df.empty
        assert list(df.columns) == bc.FUNDING_COLUMNS
        assert df.index.name == "funding_time"

    def test_derive_interval_hours_single_row_uses_default(self) -> None:
        one = pd.Series(
            [_T0], index=pd.DatetimeIndex([pd.Timestamp(_T0, unit="ms", tz="UTC")])
        )
        assert bc.derive_interval_hours(one).tolist() == [8]


# ---------------------------------------------------------------------------
# Network gates (PREREG-000 §3) — deselected in CI, run locally for the PR

# ---------------------------------------------------------------------------
# Bounded retry in the perp client (no network; stub raises then succeeds)
# ---------------------------------------------------------------------------


def _api_error(
    status: int, headers: dict | None = None, msg: str = ""
) -> BinanceAPIException:
    """A real ``BinanceAPIException`` built on a real ``requests.Response``."""
    resp = requests.Response()
    resp.status_code = status
    resp._content = json.dumps({"code": -1003, "msg": msg}).encode()
    resp.headers.update(headers or {})
    return BinanceAPIException(resp, status, resp.text)


class _FlakyFuturesClient(_StubFuturesClient):
    """Stub that raises the queued exceptions first, then serves the pages."""

    def __init__(
        self,
        pages: list[list] | None = None,
        funding: list[list] | None = None,
        funding_info: list[dict] | None = None,
        *,
        kline_errors: list[Exception] | None = None,
    ) -> None:
        super().__init__(pages=pages, funding=funding, funding_info=funding_info)
        self.kline_errors = list(kline_errors or [])
        self.funding_errors: list[Exception] = []
        self.info_errors: list[Exception] = []

    def futures_klines(self, **params: object) -> list:
        self.kline_calls.append(dict(params))
        if self.kline_errors:
            raise self.kline_errors.pop(0)
        return self._pages.pop(0) if self._pages else []

    def futures_funding_rate(self, **params: object) -> list:
        self.funding_calls.append(dict(params))
        if self.funding_errors:
            raise self.funding_errors.pop(0)
        return self._funding.pop(0) if self._funding else []

    def _request_futures_api(self, method: str, path: str, **_: object) -> list:
        assert (method, path) == ("get", "fundingInfo")
        self.info_calls += 1
        if self.info_errors:
            raise self.info_errors.pop(0)
        return list(self._funding_info)


class TestPerpClientRetry:
    """Bounded retry: reset / timeout / 5xx / 429 retry; 418 and other 4xx do not."""

    @staticmethod
    def _sleep_recorder(monkeypatch: pytest.MonkeyPatch) -> list[float]:
        slept: list[float] = []
        monkeypatch.setattr(bc.time, "sleep", lambda s: slept.append(float(s)))
        return slept

    def test_connection_reset_then_success_returns_after_one_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slept = self._sleep_recorder(monkeypatch)
        page = [_raw_kline(_T0 + i * _H) for i in range(24)]
        stub = _FlakyFuturesClient(
            pages=[page],
            kline_errors=[requests.exceptions.ConnectionError("Connection aborted.")],
        )
        df = bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert len(df) == 24
        assert len(stub.kline_calls) == 2
        assert len(slept) == 1 and 1.0 <= slept[0] < 2.0  # 1s·2^0 + jitter < 1s

    def test_read_timeout_then_success(self, monkeypatch: pytest.MonkeyPatch) -> None:
        slept = self._sleep_recorder(monkeypatch)
        stub = _FlakyFuturesClient(
            pages=[[_raw_kline(_T0)]],
            kline_errors=[requests.exceptions.ReadTimeout("read timed out")],
        )
        df = bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert len(df) == 1 and len(stub.kline_calls) == 2 and len(slept) == 1

    def test_429_sleeps_retry_after_header_then_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slept = self._sleep_recorder(monkeypatch)
        stub = _FlakyFuturesClient(
            pages=[[_raw_kline(_T0)]],
            kline_errors=[_api_error(429, {"Retry-After": "7"}, "Too many requests")],
        )
        df = bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert len(df) == 1 and len(stub.kline_calls) == 2
        assert slept == [7.0]

    def test_429_without_retry_after_uses_backoff(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slept = self._sleep_recorder(monkeypatch)
        stub = _FlakyFuturesClient(
            pages=[[_raw_kline(_T0)]],
            kline_errors=[_api_error(429), _api_error(429)],
        )
        bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert len(slept) == 2
        assert 1.0 <= slept[0] < 2.0 and 2.0 <= slept[1] < 3.0

    def test_418_raises_on_first_attempt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        slept = self._sleep_recorder(monkeypatch)
        stub = _FlakyFuturesClient(
            pages=[[_raw_kline(_T0)]],
            kline_errors=[_api_error(418, {"Retry-After": "600"}, "IP banned until 0")],
        )
        with pytest.raises(BinanceAPIException) as info:
            bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert info.value.status_code == 418
        assert len(stub.kline_calls) == 1
        assert slept == []

    def test_other_4xx_raises_immediately(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slept = self._sleep_recorder(monkeypatch)
        stub = _FlakyFuturesClient(
            kline_errors=[_api_error(400, msg="Invalid symbol")],
        )
        with pytest.raises(BinanceAPIException) as info:
            bc._fetch_all_futures_klines(stub, "NOPEUSDT", "1h", _T0)
        assert info.value.status_code == 400
        assert len(stub.kline_calls) == 1 and slept == []

    def test_5xx_retries_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        slept = self._sleep_recorder(monkeypatch)
        stub = _FlakyFuturesClient(
            pages=[[_raw_kline(_T0)]],
            kline_errors=[_api_error(503, msg="Service unavailable")],
        )
        df = bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert len(df) == 1 and len(stub.kline_calls) == 2 and len(slept) == 1

    def test_five_consecutive_resets_raise_the_original_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slept = self._sleep_recorder(monkeypatch)
        errors = [requests.exceptions.ConnectionError(f"reset {k}") for k in range(5)]
        stub = _FlakyFuturesClient(pages=[[_raw_kline(_T0)]], kline_errors=list(errors))
        with pytest.raises(requests.exceptions.ConnectionError) as info:
            bc._fetch_all_futures_klines(stub, "BTCUSDT", "1h", _T0)
        assert info.value is errors[-1]
        assert len(stub.kline_calls) == 5
        assert len(slept) == 4  # no sleep after the final attempt
        assert [int(s) for s in slept] == [1, 2, 4, 8]  # 1s·2^k, jitter < 1s

    def test_backoff_is_capped_at_30s(self) -> None:
        assert 30.0 <= bc._backoff_s(10) < 31.0

    def test_funding_rate_and_funding_info_paths_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        slept = self._sleep_recorder(monkeypatch)
        recs = [
            {
                "symbol": "BTCUSDT",
                "fundingTime": _T0 + i * 8 * _H,
                "fundingRate": "0.0001",
            }
            for i in range(3)
        ]
        stub = _FlakyFuturesClient(funding=[recs], funding_info=[_BTC_INFO])
        stub.info_errors = [requests.exceptions.ConnectionError("reset")]
        stub.funding_errors = [_api_error(502, msg="Bad gateway")]
        monkeypatch.setattr(bc, "_create_client", lambda: stub)
        # end == last stamp so the loop stops on this page (no empty-page call)
        df = bc.get_funding_rates("BTCUSDT", "2025-09-01", "2025-09-01 16:00:00")
        assert len(df) == 3
        assert stub.info_calls == 2 and len(stub.funding_calls) == 2
        assert len(slept) == 2

    def test_client_construction_ping_retries(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Run-4 abort site: ``Client.__init__`` pings the API before any call."""
        slept = self._sleep_recorder(monkeypatch)
        attempts: list[int] = []

        class _PingOnceFails:
            def __init__(self) -> None:
                attempts.append(1)
                if len(attempts) == 1:
                    raise requests.exceptions.ConnectionError("reset in ping")

        monkeypatch.setattr(bc, "Client", _PingOnceFails)
        bc._create_client()
        assert len(attempts) == 2 and len(slept) == 1

    def test_client_is_built_without_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Public endpoints need no key, so the client is built with no arguments."""
        calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        class _Stub:
            def __init__(self, *args: object, **kwargs: object) -> None:
                calls.append((args, kwargs))

        monkeypatch.setattr(bc, "Client", _Stub)
        bc._create_client()
        assert calls == [((), {})]


# ---------------------------------------------------------------------------

SEED = 20260911
N_SYMBOLS = 10
N_DAYS = 30


def _iso(ms: int) -> str:
    return str(pd.Timestamp(ms, unit="ms", tz="UTC").isoformat())


_NO_SPOT_LISTING = -1121  # Binance "Invalid symbol": the perp has no spot twin


def _spot_closes(sym: str, start: str, end: str) -> pd.Series | None:
    """Spot closes via the existing ``get_klines``; ``None`` if spot has no such symbol.

    Perp-only listings (e.g. HYPEUSDT) cannot serve as their own negative
    control; they are reported as "no spot listing" and excluded from the
    T1-b / T2-b fractions rather than crashing the run.
    """
    try:
        return bc.get_klines(sym, "1h", start, end, use_cache=False)["close"]
    except BinanceAPIException as exc:
        if exc.code == _NO_SPOT_LISTING:
            return None
        raise


@pytest.fixture(scope="module")
def evidence() -> dict:
    """Shared symbol set and sampled days for T1-a / T1-b / T2-a.

    Module-scoped so the ADV ranking (one API call per listed symbol) runs
    once. The symbol table, seed and days are printed so they land in the
    evidence log.
    """
    pinned = os.environ.get("SA0_EVIDENCE_SYMBOLS")
    days = net.sample_utc_days(SEED, n_days=N_DAYS)
    if pinned:
        symbols = pinned.split(",")
        print(f"\n=== EVIDENCE: symbol set PINNED from SA0_EVIDENCE_SYMBOLS: {symbols}")
        print(
            f"=== EVIDENCE: seed={SEED}  n_days={N_DAYS}  "
            f"days={[d.isoformat() for d in days]}"
        )
        return {"symbols": symbols, "days": days}
    top = net.top_adv_symbols(N_SYMBOLS, days=30)
    print("\n=== EVIDENCE: symbol set (30-day ADV, USDT quote volume) ===")
    for r in top:
        print(f"  {r.symbol:<14} ADV={r.adv_usdt:,.0f} USDT  ({r.n_days} days)")
    print(
        f"=== EVIDENCE: seed={SEED}  n_days={N_DAYS}  "
        f"days={[d.isoformat() for d in days]}"
    )
    return {"symbols": [r.symbol for r in top], "days": days}


@pytest.mark.network
def test_perp_klines_match_archive(evidence: dict) -> None:
    """T1-a: zero mismatches vs data.binance.vision, all 1h bars, 30 days x 10 symbols."""
    total = 0
    print("\n=== EVIDENCE T1-a: archive vs get_perp_klines (exact) ===")
    for sym in evidence["symbols"]:
        sym_total = 0
        bars = 0
        for day in evidence["days"]:
            s, e = net.day_bounds_ms(day)
            api = bc.get_perp_klines(sym, "1h", _iso(s), _iso(e))
            arc = net.archive_daily_klines(sym, "1h", day)
            rep = net.compare_exact(arc, net.api_frame_to_comparable(api))
            sym_total += rep.total
            bars += rep.n_bars_archive
            if rep.total:
                print(f"  MISMATCH {sym} {day}: {rep}")
        print(f"  {sym:<14} bars={bars:<5} mismatches={sym_total}")
        total += sym_total
    print(f"  TOTAL mismatches = {total}")
    assert total == 0


@pytest.mark.network
def test_perp_klines_differ_from_spot(evidence: dict) -> None:
    """T1-b negative control: fraction of bars with close_perp != close_spot > 0.95."""
    n_diff = 0
    n_bars = 0
    print(
        "\n=== EVIDENCE T1-b: perp close != spot close (get_perp_klines vs get_klines) ==="
    )
    for sym in evidence["symbols"]:
        sym_diff = 0
        sym_bars = 0
        for day in evidence["days"]:
            s, e = net.day_bounds_ms(day)
            perp = bc.get_perp_klines(sym, "1h", _iso(s), _iso(e))["close"]
            spot = _spot_closes(sym, _iso(s), _iso(e))
            if spot is None:
                break  # no spot twin: reported below, excluded from the fraction
            joined = pd.concat(
                [perp.rename("p"), spot.rename("s")], axis=1, join="inner"
            )
            sym_diff += int((joined["p"] != joined["s"]).sum())
            sym_bars += len(joined)
        if sym_bars == 0:
            print(f"  {sym:<14} NO SPOT LISTING - excluded from T1-b")
            continue
        frac = sym_diff / sym_bars
        print(
            f"  {sym:<14} bars={sym_bars:<5} differing={sym_diff:<5} fraction={frac:.4f}"
        )
        n_diff += sym_diff
        n_bars += sym_bars
    frac_all = n_diff / n_bars
    print(f"  OVERALL disagreement fraction = {frac_all:.4f} ({n_diff}/{n_bars})")
    assert frac_all > 0.95


@pytest.mark.network
def test_cross_venue_gap_distribution(evidence: dict) -> None:
    """T2-a: per symbol, median(d_t) < 5 bps and p99(d_t) < 30 bps vs a second venue."""
    venue = "bybit"
    fetch = net.bybit_hourly_closes
    try:
        fetch("BTCUSDT", evidence["days"][0])
    except (requests.RequestException, net.VenueUnavailableError) as exc:
        print(f"  bybit unavailable ({exc!r}); falling back to OKX")
        venue, fetch = "okx", net.okx_hourly_closes
    print(f"\n=== EVIDENCE T2-a: cross-venue gap distribution, venue={venue} ===")
    failures: list[str] = []
    for sym in evidence["symbols"]:
        gaps: list[pd.Series] = []
        missing = 0
        for day in evidence["days"]:
            s, e = net.day_bounds_ms(day)
            perp = bc.get_perp_klines(sym, "1h", _iso(s), _iso(e))["close"]
            perp.index = sc.epoch_ms(perp.index)
            try:
                other = fetch(sym, day)
            except net.VenueUnavailableError as exc:
                missing += 1
                print(
                    f"  {sym:<14} {day.isoformat()}: {venue} returned no rows ({exc})"
                )
                continue
            gaps.append(net.gap_bps(perp, other))
        if not gaps:
            print(f"  {sym:<14} NOT LISTED on {venue} - skipped")
            continue
        d = pd.concat(gaps)
        med, p99 = float(d.median()), float(np.percentile(d, 99))
        ok = med < 5.0 and p99 < 30.0
        verdict = "PASS" if ok else "FAIL"
        print(
            f"  {sym:<14} n={len(d):<5} median={med:.3f} bps  p99={p99:.3f} bps  "
            f"days_missing={missing}  {verdict}"
        )
        if not ok:
            failures.append(sym)
    assert not failures, f"T2-a investigation trigger for: {failures}"


def _funding_over_days(sym: str, days: list) -> pd.DataFrame:
    """Concatenate one funding frame per sampled day."""
    frames = []
    for day in days:
        s, e = net.day_bounds_ms(day)
        frames.append(bc.get_funding_rates(sym, _iso(s), _iso(e)))
    return pd.concat(frames)


@pytest.mark.network
def test_funding_rows_complete_universe(evidence: dict) -> None:
    """T1-c (A3) per symbol, per sampled UTC day: boundaries, no dups, allowed
    intervals, no flip-backs, final interval == fundingInfo's current one."""
    print(
        "\n=== EVIDENCE T1-c (A3): funding completeness per symbol over the sampled days ==="
    )
    client = bc._create_client()
    failures: list[str] = []
    for sym in evidence["symbols"]:
        info = bc.fetch_funding_info(client, sym)
        frame = _funding_over_days(sym, evidence["days"])
        n_ok = 0
        intervals: set[int] = set()
        bad: list[str] = []
        for day in evidence["days"]:
            d = day.isoformat()
            rep = fl.check_funding_complete(frame, d, d, info.interval_hours)
            intervals.update(seg.interval_hours for seg in rep.segments)
            if rep.complete:
                n_ok += 1
            else:
                bad.append(
                    f"{d}:{rep.n_rows}/{rep.n_expected} diffs={rep.n_bad_diffs} flips={rep.n_flipbacks}"
                )
        verdict = "PASS" if n_ok == len(evidence["days"]) else "FAIL"
        print(
            f"  {sym:<14} current={info.interval_hours}h  rows={len(frame):<4} days_complete={n_ok}/{len(evidence['days'])}  "
            f"intervals_seen={sorted(intervals)}  {verdict}"
            + (f"  bad={bad[:3]}" if bad else "")
        )
        if verdict == "FAIL":
            failures.append(sym)
    assert not failures, f"T1-c failures: {failures}"


@pytest.mark.network
def test_basis_predicts_funding_universe(evidence: dict) -> None:
    """T2-b (A3) per symbol: |F_pred − mean F_obs| < 1.0 bp with the interval in force.

    F_pred = clip(P_hat + clamp(I_h − P_hat, −5, +5), floor, cap), H0 clamp fixed.
    Reports the regime and whether the symbol discriminates H0 from H1
    (|I_h − P_hat| > 5·(h/8)); H1 is reported, never used to pass a symbol.
    """
    print(
        "\n=== EVIDENCE T2-b (A3): basis-predicted funding vs observed, per symbol ==="
    )
    breaches: list[str] = []
    for sym in evidence["symbols"]:
        bases: list[pd.Series] = []
        spot_missing = False
        for day in evidence["days"]:
            s, e = net.day_bounds_ms(day)
            perp = bc.get_perp_klines(sym, "1h", _iso(s), _iso(e))["close"]
            spot = _spot_closes(sym, _iso(s), _iso(e))
            if spot is None:
                spot_missing = True
                break
            bases.append(net.basis_bps(perp, spot))
        if spot_missing:
            print(f"  {sym:<14} NO SPOT LISTING - P_hat undefined, excluded from T2-b")
            continue
        funding = _funding_over_days(sym, evidence["days"])
        hours = sorted(funding["interval_hours"].unique().tolist())
        if len(hours) != 1:
            print(
                f"  {sym:<14} INTERVAL NOT CONSTANT over window {hours} - excluded from T2-b"
            )
            continue
        h = int(hours[0])
        cap = float(funding["funding_cap"].iloc[0]) * 1e4
        floor = float(funding["funding_floor"].iloc[0]) * 1e4
        p_hat = float(pd.concat(bases).median())
        f_obs = float(funding["funding_rate"].mean() * 1e4)
        f_h0 = net.predicted_funding_bps(p_hat, h, cap, floor)
        f_h1 = net.predicted_funding_bps(p_hat, h, cap, floor, scale_clamp=True)
        diff = abs(f_h0 - f_obs)
        regime = net.funding_regime(p_hat, h)
        disc = net.h0_h1_discriminating(p_hat, h)
        verdict = "PASS" if diff < 1.0 else "BREACH (investigation item)"
        print(
            f"  {sym:<14} h={h}  P_hat={p_hat:+8.3f}  F_pred(H0)={f_h0:+7.3f}  F_pred(H1)={f_h1:+7.3f}  "
            f"mean F_obs={f_obs:+7.3f}  |diff|={diff:6.3f} bp  regime={regime:<10} "
            f"H0/H1 discriminating={'yes' if disc else 'no'}  {verdict}"
        )
        if diff >= 1.0:
            breaches.append(sym)
    assert not breaches, f"T2-b (A3) investigation trigger for: {breaches}"


# ---------------------------------------------------------------------------
# PREREG-000 Amendment A4 — funding completeness at interval migrations
# ---------------------------------------------------------------------------


def _records_from_fixture(name: str) -> list[dict]:
    """Raw /fapi/v1/fundingRate records committed verbatim (symbol, fundingTime, fundingRate, markPrice)."""
    df = pd.read_csv(FIXTURES / name, dtype={"fundingTime": "int64"})
    return [
        {
            "symbol": r.symbol,
            "fundingTime": int(r.fundingTime),
            "fundingRate": str(r.fundingRate),
            "markPrice": str(r.markPrice),
        }
        for r in df.itertuples()
    ]


def _stamps(*runs: tuple[str, int, int]) -> list[int]:
    """Concatenate grids: each run is (first stamp ISO, interval hours, count)."""
    out: list[int] = []
    for first, h, n in runs:
        t0 = int(pd.Timestamp(first, tz="UTC").value // 10**6)
        out.extend(t0 + i * h * _H for i in range(n))
    return out


def _frame_from_stamps(stamps_ms: list[int]) -> pd.DataFrame:
    recs = [
        {
            "symbol": "SYNUSDT",
            "fundingTime": ms,
            "fundingRate": "0.0001",
            "markPrice": "1.0",
        }
        for ms in stamps_ms
    ]
    info = bc.FundingInfo(interval_hours=8, cap=0.02, floor=-0.02, listed=True)
    return bc._funding_records_to_df(recs, info)


class TestFundingAmendmentA4:
    """A4: a transition stamp is the first boundary of the new grid, not a
    missing settlement; flip-backs are data, not defects."""

    def test_0gusdt_migration_validates_and_is_complete(self) -> None:
        """Real 0GUSDT stamps 2026-02-13..16: 1h grid to 02-15 02:00, 4h grid from 04:00."""
        info = bc.FundingInfo(interval_hours=4, cap=0.02, floor=-0.02, listed=True)
        df = bc._funding_records_to_df(
            _records_from_fixture("0GUSDT_funding_records_2026-02-13_2026-02-17.csv"),
            info,
        )
        validate_funding_frame(df)  # A3 raised here: transition diff 2h ∉ {1, 4, 8}
        transition = pd.Timestamp("2026-02-15 02:00", tz="UTC")
        # A5 admits 2h, so the 02:00 → 04:00 difference reads as a one-difference
        # 2h segment between the 1h and 4h grids (reported as data, A5).
        assert int(df.loc[transition, "interval_hours"]) == 2
        assert (
            int(df.loc[pd.Timestamp("2026-02-15 04:00", tz="UTC"), "interval_hours"])
            == 4
        )
        rep = fl.check_funding_complete(df, "2026-02-13", "2026-02-16", 4)
        assert rep.complete, rep
        assert [seg.interval_hours for seg in rep.segments] == [1, 2, 4]
        assert rep.n_single_diff_segments == 1
        assert rep.n_bad_diffs == 0 and rep.n_rows == 62

    def test_flip_back_is_complete(self) -> None:
        """1h → 4h → 1h over four days: every segment internally regular."""
        df = _frame_from_stamps(
            _stamps(
                ("2026-03-01 00:00", 1, 24),
                ("2026-03-02 00:00", 4, 6),
                ("2026-03-03 00:00", 1, 24),
            )
        )
        validate_funding_frame(df)
        rep = fl.check_funding_complete(df, "2026-03-01", "2026-03-03")
        assert rep.complete, rep
        assert [seg.interval_hours for seg in rep.segments] == [1, 4, 1]
        assert rep.n_flipbacks == 1  # reported as data, no longer a failure

    def test_transition_larger_than_both_intervals_is_a_bad_diff(self) -> None:
        """8h grid, then a 16h hole, then 4h grid: a missing settlement, not a transition."""
        df = _frame_from_stamps(
            _stamps(
                ("2026-03-01 00:00", 8, 3), ("2026-03-02 08:00", 4, 6)
            )  # 03-01 16:00 → 03-02 08:00 = 16h
        )
        rep = fl.check_funding_complete(df, "2026-03-01", "2026-03-03")
        assert rep.n_bad_diffs == 1 and not rep.complete

    def test_new_stamp_off_the_new_grid_is_a_bad_diff(self) -> None:
        """1h grid to 02:00, then stamps at 05:00, 09:00, …: 4h spacing but not on the 4h grid."""
        df = _frame_from_stamps(
            _stamps(
                ("2026-03-01 00:00", 1, 3), ("2026-03-01 05:00", 4, 5)
            )  # 02:00 → 05:00 = 3h ≤ 4, but 05:00 % 4h ≠ 0
        )
        rep = fl.check_funding_complete(df, "2026-03-01", "2026-03-02")
        assert rep.n_bad_diffs == 1 and not rep.complete

    def test_single_missing_settlement_on_a_coarser_boundary_shows_as_segments(
        self,
    ) -> None:
        """A4 limitation, recorded: one missing 4h stamp that lands on an 8h boundary is
        indistinguishable from a one-diff 8h segment (A3 did not catch it either). The
        observable is the segment pattern 4/8/4 and a flip-back count of 1, reported as
        data — which is why A4 reports segment counts. Ruling pending on a minimum
        segment length."""
        stamps = _stamps(("2026-03-01 00:00", 4, 12))
        del stamps[5]  # 20:00 missing: 16:00 → 00:00 is an 8h diff on an 8h boundary
        rep = fl.check_funding_complete(
            _frame_from_stamps(stamps), "2026-03-01", "2026-03-02"
        )
        assert [seg.interval_hours for seg in rep.segments] == [4, 8, 4]
        assert rep.n_flipbacks == 1
        assert rep.n_bad_diffs == 0

    def test_stamps_between_consecutive_transitions_are_bad_diffs(self) -> None:
        """A grid outside the allowed set (3h; A5 admitted 2h): every 3h difference
        is a transition edge, so the stamps between two edges belong to no
        segment. They must count as bad diffs, not vanish from the accounting
        (n_rows > n_expected alone hides the reason)."""
        stamps = _stamps(
            ("2026-03-01 00:00", 4, 6),
            ("2026-03-01 23:00", 3, 4),
            ("2026-03-02 12:00", 4, 4),
        )
        rep = fl.check_funding_complete(
            _frame_from_stamps(stamps), "2026-03-01", "2026-03-02"
        )
        assert not rep.complete
        assert rep.n_bad_diffs >= 1
        assert rep.n_rows > rep.n_expected

    def test_a5_aergo_2h_grid_validates_and_is_complete(self) -> None:
        """A5: AERGOUSDT ran a 2h grid 2025-04-16..25 between two 4h segments (real records)."""
        info = bc.FundingInfo(interval_hours=4, cap=0.02, floor=-0.02, listed=True)
        df = bc._funding_records_to_df(
            _records_from_fixture(
                "AERGOUSDT_funding_records_2025-04-14_2025-04-27.csv"
            ),
            info,
        )
        validate_funding_frame(df)  # A4 raised here: 2 ∉ {1, 4, 8}
        rep = fl.check_funding_complete(df, "2025-04-14", "2025-04-27", 4)
        assert rep.complete, rep
        assert [seg.interval_hours for seg in rep.segments] == [4, 2, 4]
        assert rep.n_bad_diffs == 0 and rep.n_rows == 137
        assert (
            int(df.loc[pd.Timestamp("2025-04-17 00:00", tz="UTC"), "interval_hours"])
            == 2
        )

    def test_a5_single_diff_segments_are_counted_as_data(self) -> None:
        """One missing 4h stamp on an 8h boundary → segments 4/8/4, one single-diff segment."""
        stamps = _stamps(("2026-03-01 00:00", 4, 12))
        del stamps[5]
        rep = fl.check_funding_complete(
            _frame_from_stamps(stamps), "2026-03-01", "2026-03-02"
        )
        assert rep.n_single_diff_segments == 1
        assert [seg.interval_hours for seg in rep.segments] == [4, 8, 4]
        clean = fl.check_funding_complete(
            _frame_from_stamps(_stamps(("2026-03-01 00:00", 4, 12))),
            "2026-03-01",
            "2026-03-02",
        )
        assert clean.n_single_diff_segments == 0

    def test_missing_settlement_off_any_boundary_is_a_bad_diff(self) -> None:
        """Two consecutive 4h stamps missing → 12h hole, not on any allowed grid → bad diff."""
        stamps = _stamps(("2026-03-01 00:00", 4, 12))
        del stamps[5:7]
        rep = fl.check_funding_complete(
            _frame_from_stamps(stamps), "2026-03-01", "2026-03-02"
        )
        assert rep.n_bad_diffs == 1 and not rep.complete


# ---------------------------------------------------------------------------
# Loaders and committed fixtures (no network)
# ---------------------------------------------------------------------------

FIXTURES = Path(__file__).parent / "fixtures" / "perp"
FIXTURE_START, FIXTURE_END = "2026-09-03", "2026-09-09"  # 7 complete UTC days


def _read_fixture(name: str, index_col: str) -> pd.DataFrame:
    df = pd.read_csv(FIXTURES / name, index_col=index_col, parse_dates=[index_col])
    df.index = pd.DatetimeIndex(df.index).tz_convert("UTC")
    return df


@pytest.fixture(scope="module")
def perp_fixture() -> pd.DataFrame:
    return _read_fixture("BTCUSDT_1h_perp_2026-09-03_2026-09-09.csv", "open_time")


@pytest.fixture(scope="module")
def spot_fixture() -> pd.DataFrame:
    return _read_fixture("BTCUSDT_1h_spot_2026-09-03_2026-09-09.csv", "open_time")


@pytest.fixture(scope="module")
def funding_fixture() -> pd.DataFrame:
    """BTCUSDT, 8h interval, 21 rows."""
    return _read_fixture("BTCUSDT_funding_2026-09-03_2026-09-09.csv", "funding_time")


@pytest.fixture(scope="module")
def funding_fixture_4h() -> pd.DataFrame:
    """ENAUSDT, 4h interval, 42 rows (A3)."""
    return _read_fixture("ENAUSDT_funding_2026-09-03_2026-09-09.csv", "funding_time")


class TestFundingRowsComplete:
    """T1-c (A3) on the committed 7-day fixtures: BTCUSDT (8h) and ENAUSDT (4h)."""

    def test_funding_rows_complete(
        self, funding_fixture: pd.DataFrame, funding_fixture_4h: pd.DataFrame
    ) -> None:
        for frame, hours, n in ((funding_fixture, 8, 21), (funding_fixture_4h, 4, 42)):
            rep = fl.check_funding_complete(frame, FIXTURE_START, FIXTURE_END, hours)
            assert rep.n_rows == n and rep.n_expected == n, rep
            assert rep.n_off_boundary == 0 and rep.n_duplicates == 0
            assert rep.n_bad_diffs == 0 and rep.n_flipbacks == 0
            assert len(rep.segments) == 1 and rep.segments[0].interval_hours == hours
            assert rep.final_interval_matches_current is True
            assert rep.complete
            assert (frame["interval_hours"] == hours).all()

    def test_fixture_stamps_are_hour_boundaries(
        self, funding_fixture: pd.DataFrame, funding_fixture_4h: pd.DataFrame
    ) -> None:
        for frame in (funding_fixture, funding_fixture_4h):
            assert (sc.epoch_ms(frame.index) % 3_600_000 == 0).all()

    def test_fixtures_validate_against_funding_schema(
        self, funding_fixture: pd.DataFrame, funding_fixture_4h: pd.DataFrame
    ) -> None:
        for frame in (funding_fixture, funding_fixture_4h):
            validate_funding_frame(frame)

    def test_check_detects_missing_stamp_as_bad_diff(
        self, funding_fixture: pd.DataFrame
    ) -> None:
        broken = funding_fixture.drop(funding_fixture.index[4])  # 16h hole
        rep = fl.check_funding_complete(broken, FIXTURE_START, FIXTURE_END, 8)
        assert rep.n_bad_diffs == 1 and not rep.complete

    def test_check_detects_duplicate_and_off_boundary(
        self, funding_fixture: pd.DataFrame
    ) -> None:
        dup = pd.concat([funding_fixture, funding_fixture.iloc[[2]]]).sort_index()
        assert (
            fl.check_funding_complete(dup, FIXTURE_START, FIXTURE_END, 8).n_duplicates
            == 1
        )
        shifted = funding_fixture.copy()
        idx = shifted.index.to_list()
        idx[3] = idx[3] + pd.Timedelta(minutes=5)
        shifted.index = pd.DatetimeIndex(idx, name="funding_time")
        rep = fl.check_funding_complete(shifted, FIXTURE_START, FIXTURE_END, 8)
        assert rep.n_off_boundary == 1 and not rep.complete

    def test_check_accepts_migration_and_reports_flipback(self) -> None:
        """A3 rejected flip-backs; A4 (2026-09-12) retracted that: reported as data, window complete."""
        t0 = pd.Timestamp("2026-09-03", tz="UTC")
        stamps = [t0 + pd.Timedelta(hours=8 * k) for k in range(4)]  # 0..24h @8h
        stamps += [
            stamps[-1] + pd.Timedelta(hours=4 * k) for k in range(1, 7)
        ]  # then 4h
        frame = pd.DataFrame(
            {"funding_rate": 1e-4}, index=pd.DatetimeIndex(stamps, name="funding_time")
        )
        rep = fl.check_funding_complete(frame, "2026-09-03", "2026-09-05", 4)
        assert [seg.interval_hours for seg in rep.segments] == [8, 4]
        assert rep.n_flipbacks == 0 and rep.complete and rep.n_expected == len(frame)
        flip = stamps + [stamps[-1] + pd.Timedelta(hours=8 * k) for k in range(1, 3)]
        frame2 = pd.DataFrame(
            {"funding_rate": 1e-4}, index=pd.DatetimeIndex(flip, name="funding_time")
        )
        rep2 = fl.check_funding_complete(frame2, "2026-09-03", "2026-09-05", 8)
        assert rep2.n_flipbacks == 1 and rep2.complete  # A4: flip-back is data
        assert [seg.interval_hours for seg in rep2.segments] == [8, 4, 8]

    def test_check_flags_wrong_current_interval(
        self, funding_fixture_4h: pd.DataFrame
    ) -> None:
        rep = fl.check_funding_complete(
            funding_fixture_4h, FIXTURE_START, FIXTURE_END, 8
        )
        assert rep.final_interval_matches_current is False and not rep.complete


class TestPerpFixtureIsPerp:
    """The committed perp fixture passes the contract; the spot one does not."""

    def test_perp_fixture_validates(self, perp_fixture: pd.DataFrame) -> None:
        assert len(perp_fixture) == 7 * 24
        validate_perp_frame(perp_fixture)

    def test_spot_fixture_is_rejected(self, spot_fixture: pd.DataFrame) -> None:
        with pytest.raises(pandera.errors.SchemaError, match="market"):
            validate_perp_frame(spot_fixture)


def test_basis_predicts_funding(
    perp_fixture: pd.DataFrame,
    funding_fixture: pd.DataFrame,
    spot_fixture: pd.DataFrame,
) -> None:
    """T2-b as amended (A1 tolerance, A3 formula), on the committed BTCUSDT fixtures.

    F_pred = clip(P_hat + clamp(I_h − P_hat, −5, +5), floor, cap) with h = 8,
    cap/floor = ±30 bp. Gate: |F_pred − mean F_obs| < 1.0 bp. Tier 2.
    """
    basis = net.basis_bps(perp_fixture["close"], spot_fixture["close"])
    p_hat = float(basis.median())
    assert (funding_fixture["interval_hours"] == 8).all()
    cap = float(funding_fixture["funding_cap"].iloc[0]) * 1e4
    floor = float(funding_fixture["funding_floor"].iloc[0]) * 1e4
    f_obs = float(funding_fixture["funding_rate"].mean() * 1e4)
    f_pred = net.predicted_funding_bps(p_hat, 8, cap, floor)
    diff = abs(f_pred - f_obs)
    print(
        f"\n=== EVIDENCE T2-b (A3): window {FIXTURE_START}..{FIXTURE_END}  h=8  "
        f"P_hat={p_hat:+.3f} bps  regime={net.funding_regime(p_hat, 8)}  "
        f"F_pred={f_pred:+.3f} bps  mean F_obs={f_obs:+.3f} bps  |diff|={diff:.3f} bp"
    )
    assert p_hat != 0.0
    assert diff < 1.0, f"|F_pred - F_obs| = {diff:.3f} bp >= 1.0 bp"


class TestFundingFormulaHelpers:
    """The amended gate's arithmetic (A3), pinned at the clamp boundaries."""

    @pytest.mark.parametrize(
        ("p_hat", "h", "expected", "regime"),
        [
            (
                -4.62,
                8,
                0.38,
                "clamp low",
            ),  # the BTC fixture case (A1 numbers reproduce)
            (-10.0, 8, -5.0, "clamp low"),
            (-4.0, 8, 1.0, "interior"),  # boundary
            (0.0, 8, 1.0, "interior"),
            (6.0, 8, 1.0, "interior"),  # boundary
            (10.0, 8, 5.0, "clamp high"),
            (0.0, 4, 0.5, "interior"),  # I_4h = 0.5 bp
            (-6.0, 4, -1.0, "clamp low"),  # 0.5 − (−6) = 6.5 > 5 → P + 5
        ],
    )
    def test_predicted_funding_h0(
        self, p_hat: float, h: int, expected: float, regime: str
    ) -> None:
        assert net.predicted_funding_bps(p_hat, h) == pytest.approx(expected)
        assert net.funding_regime(p_hat, h) == regime

    def test_h1_scales_clamp_and_discrimination(self) -> None:
        # 4h, P̂ = −4: H0 gap 4.5 ≤ 5 → interior (F = 0.5); H1 clamp 2.5 → F = −4 + 2.5 = −1.5
        assert net.predicted_funding_bps(-4.0, 4) == pytest.approx(0.5)
        assert net.predicted_funding_bps(-4.0, 4, scale_clamp=True) == pytest.approx(
            -1.5
        )
        assert net.h0_h1_discriminating(-4.0, 4) is True
        assert net.h0_h1_discriminating(-1.0, 4) is False  # |0.5 − (−1)| = 1.5 ≤ 2.5
        assert net.h0_h1_discriminating(-10.0, 8) is False  # 8h never discriminates

    def test_cap_and_floor_clip(self) -> None:
        assert net.predicted_funding_bps(
            50.0, 8, cap_bps=30.0, floor_bps=-30.0
        ) == pytest.approx(30.0)
        assert net.predicted_funding_bps(
            -50.0, 8, cap_bps=30.0, floor_bps=-30.0
        ) == pytest.approx(-30.0)


class TestPerpLoader:
    """Orchestration with an injected real fetch function (no mocks, no network)."""

    @staticmethod
    def _fetch_from(
        frame: pd.DataFrame,
    ) -> Callable[[str, str, str, str | None], pd.DataFrame]:
        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            lo = pd.Timestamp(start, tz="UTC")
            hi = pd.Timestamp(end, tz="UTC") if end else frame.index.max()
            return frame.loc[(frame.index >= lo) & (frame.index <= hi)].copy()

        return fetch

    def test_backfill_writes_validated_parquet_under_market_path(
        self, perp_fixture: pd.DataFrame, tmp_path: Path
    ) -> None:
        paths = pl.backfill_perp_klines(
            ["BTCUSDT"],
            "1h",
            FIXTURE_START,
            FIXTURE_END + " 23:59:59",
            root=tmp_path,
            fetch=self._fetch_from(perp_fixture),
        )
        assert paths["BTCUSDT"] == tmp_path / "BTCUSDT" / "1h.parquet"
        stored = pl.load_perp_klines("BTCUSDT", "1h", root=tmp_path)
        assert len(stored) == 168
        assert (stored["market"] == PERP_MARKET).all()

    def test_backfill_is_incremental_and_idempotent(
        self, perp_fixture: pd.DataFrame, tmp_path: Path
    ) -> None:
        fetch = self._fetch_from(perp_fixture)
        calls: list[tuple[str, str | None]] = []

        def recording_fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            calls.append((start, end))
            return fetch(symbol, interval, start, end)

        pl.backfill_perp_klines(
            ["BTCUSDT"],
            "1h",
            FIXTURE_START,
            "2026-09-05 23:59:59",
            root=tmp_path,
            fetch=recording_fetch,
        )
        pl.backfill_perp_klines(
            ["BTCUSDT"],
            "1h",
            FIXTURE_START,
            FIXTURE_END + " 23:59:59",
            root=tmp_path,
            fetch=recording_fetch,
        )
        stored = pl.load_perp_klines("BTCUSDT", "1h", root=tmp_path)
        assert len(stored) == 168 and stored.index.is_unique
        assert pd.Timestamp(calls[1][0]) > pd.Timestamp("2026-09-05 23:00:00+00:00")

    def test_load_refuses_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            pl.load_perp_klines("BTCUSDT", "1h", root=tmp_path)

    def test_backfill_rejects_spot_frame_from_fetch(
        self, spot_fixture: pd.DataFrame, tmp_path: Path
    ) -> None:
        with pytest.raises(pandera.errors.SchemaError, match="market"):
            pl.backfill_perp_klines(
                ["BTCUSDT"],
                "1h",
                FIXTURE_START,
                root=tmp_path,
                fetch=self._fetch_from(spot_fixture),
            )


class TestArchiveFallback:
    """A4 §0 source: on Binance -1121 (settled symbol) the loader reads the archive."""

    def test_backfill_uses_archive_fetch_on_invalid_symbol(
        self, tmp_path: Path
    ) -> None:
        frame = _kline_frame(24)
        archive_calls: list[tuple[str, str, str, str | None]] = []

        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            raise _invalid_symbol()

        def archive_fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            archive_calls.append((symbol, interval, start, end))
            return frame

        written = pl.backfill_perp_klines(
            ["SRMUSDT"],
            "1h",
            "2026-09-01",
            "2026-09-01 23:00:00",
            root=tmp_path,
            fetch=fetch,
            archive_fetch=archive_fetch,
        )
        assert archive_calls == [("SRMUSDT", "1h", "2026-09-01", "2026-09-01 23:00:00")]
        assert len(pl.load_perp_klines("SRMUSDT", "1h", root=tmp_path)) == 24
        assert written["SRMUSDT"] == tmp_path / "SRMUSDT" / "1h.parquet"

    def test_other_api_errors_still_raise(self, tmp_path: Path) -> None:
        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            raise _api_error(400, msg="Some other error")

        def archive_fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            raise AssertionError("archive must not be consulted")

        with pytest.raises(BinanceAPIException):
            pl.backfill_perp_klines(
                ["XUSDT"],
                "1h",
                "2026-09-01",
                root=tmp_path,
                fetch=fetch,
                archive_fetch=archive_fetch,
            )


def _invalid_symbol() -> BinanceAPIException:
    resp = requests.Response()
    resp.status_code = 400
    resp._content = json.dumps({"code": -1121, "msg": "Invalid symbol."}).encode()
    return BinanceAPIException(resp, 400, resp.text)


class TestIncrementalBackfillPastEnd:
    """Resume bug: a stored frame whose last bar is
    already at the requested ``end`` must not trigger a fetch starting after
    ``end`` — Binance rejects it with -1023 "Start time is greater than end
    time" and the symbol fails."""

    def test_perp_backfill_skips_fetch_when_store_reaches_end(
        self, tmp_path: Path
    ) -> None:
        frame = _kline_frame(48)  # 2026-09-01 00:00 .. 2026-09-02 23:00
        calls: list[tuple[str, str, str, str | None]] = []

        def fetch(
            symbol: str, interval: str, start: str, end: str | None
        ) -> pd.DataFrame:
            calls.append((symbol, interval, start, end))
            return frame

        pl.backfill_perp_klines(
            ["BTCUSDT"], "1h", "2026-09-01", root=tmp_path, fetch=fetch
        )
        pl.backfill_perp_klines(
            ["BTCUSDT"],
            "1h",
            "2026-09-01",
            "2026-09-02 23:00:00",
            root=tmp_path,
            fetch=fetch,
        )
        assert len(calls) == 1, "second run must not fetch: store already reaches end"
        assert len(pl.load_perp_klines("BTCUSDT", "1h", root=tmp_path)) == 48


class TestFundingLoader:
    def test_backfill_funding_writes_and_merges(
        self, funding_fixture: pd.DataFrame, tmp_path: Path
    ) -> None:
        def fetch(symbol: str, start: str, end: str | None) -> pd.DataFrame:
            lo = pd.Timestamp(start, tz="UTC")
            hi = pd.Timestamp(end, tz="UTC") if end else funding_fixture.index.max()
            return funding_fixture.loc[
                (funding_fixture.index >= lo) & (funding_fixture.index <= hi)
            ].copy()

        fl.backfill_funding(
            ["BTCUSDT"],
            FIXTURE_START,
            "2026-09-05 23:59:59",
            root=tmp_path,
            fetch=fetch,
        )
        fl.backfill_funding(
            ["BTCUSDT"],
            FIXTURE_START,
            FIXTURE_END + " 23:59:59",
            root=tmp_path,
            fetch=fetch,
        )
        stored = fl.load_funding("BTCUSDT", root=tmp_path)
        assert len(stored) == 21 and stored.index.is_unique
        assert fl.check_funding_complete(stored, FIXTURE_START, FIXTURE_END, 8).complete
        assert (tmp_path / "BTCUSDT" / "funding.parquet").exists()


# ---------------------------------------------------------------------------
# Datetime-resolution safety (pandas 3 keeps unit="ms" indexes at ms resolution)
# ---------------------------------------------------------------------------


class TestDatetimeResolutionSafety:
    """CI (pandas 3.0.1) failed with interval_hours == 0: ``asi8 // 10**6`` assumes
    nanosecond resolution, which pandas 3 does not guarantee for ``unit="ms"``
    indexes. These tests build millisecond-resolution indexes explicitly."""

    @staticmethod
    def _ms_index(n: int, step_h: int) -> pd.DatetimeIndex:
        base = 1_788_393_600_000  # 2026-09-03 00:00 UTC
        idx = pd.to_datetime(
            [base + i * step_h * 3_600_000 for i in range(n)], unit="ms", utc=True
        )
        return idx.as_unit("ms")

    def test_derive_interval_hours_on_ms_resolution_index(self) -> None:
        idx = self._ms_index(4, 8)
        assert idx.unit == "ms"
        stamps = pd.Series(sc.epoch_ms(idx), index=idx)
        assert bc.derive_interval_hours(stamps).tolist() == [8, 8, 8, 8]

    def test_funding_records_to_df_on_ms_resolution(self) -> None:
        recs = [
            {
                "symbol": "BTCUSDT",
                "fundingTime": 1_788_393_600_000 + i * 8 * 3_600_000,
                "fundingRate": "0.0001",
            }
            for i in range(4)
        ]
        info = bc.FundingInfo(interval_hours=8, cap=0.003, floor=-0.003, listed=True)
        df = bc._funding_records_to_df(recs, info)
        assert df["interval_hours"].tolist() == [8, 8, 8, 8]

    def test_check_funding_complete_on_ms_resolution(
        self, funding_fixture: pd.DataFrame
    ) -> None:
        frame = funding_fixture.copy()
        frame.index = pd.DatetimeIndex(frame.index).as_unit("ms")
        rep = fl.check_funding_complete(frame, FIXTURE_START, FIXTURE_END, 8)
        assert rep.n_off_boundary == 0 and rep.complete

    def test_funding_schema_on_ms_resolution(
        self, funding_fixture: pd.DataFrame
    ) -> None:
        frame = funding_fixture.copy()
        frame.index = pd.DatetimeIndex(frame.index).as_unit("ms")
        validate_funding_frame(frame)

    def test_api_frame_to_comparable_on_ms_resolution(self) -> None:
        idx = self._ms_index(3, 1)
        df = pd.DataFrame(
            {"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": 10.0},
            index=idx,
        )
        out = net.api_frame_to_comparable(df)
        assert out["open_time_ms"].tolist() == [
            1_788_393_600_000 + i * 3_600_000 for i in range(3)
        ]

    def test_empty_funding_frame_market_dtype_matches_non_empty(self) -> None:
        """CI (pandas 3) rejected the empty frame: 'market' was object, pandera
        expects the platform string dtype. Invariant: empty and non-empty
        frames must produce the same 'market' dtype in the same environment
        (pandas 3 strings emulated via future.infer_string on pandas 2)."""
        info = bc.FundingInfo(8, float("nan"), float("nan"), False)
        recs = [
            {
                "symbol": "BTCUSDT",
                "fundingTime": 1_788_393_600_000 + i * 8 * 3_600_000,
                "fundingRate": "0.0001",
                "markPrice": "1",
            }
            for i in range(3)
        ]
        with pd.option_context("future.infer_string", True):
            empty = bc._funding_records_to_df([], info)
            full = bc._funding_records_to_df(recs, info)
            assert empty["market"].dtype == full["market"].dtype, (
                empty["market"].dtype,
                full["market"].dtype,
            )
            validate_funding_frame(empty)
