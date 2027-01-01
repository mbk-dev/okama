"""Offline transport lifetime and scoped metadata regressions."""

import json
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest
import requests
from joblib import Parallel
from pytest_mock import MockerFixture

import okama as ok
from okama.api.api_methods import API
from okama.api.data_queries import QueryData
from okama.common.error import ShortPeriodLengthError


@pytest.fixture()
def transport(monkeypatch, mocker):
    calls = []
    factory = mocker.spy(requests, "session")
    close = mocker.spy(requests.Session, "close")
    monkeypatch.setattr("okama.api.namespaces.get_assets_namespaces", lambda: ["US", "FX"])

    def get(session, url, params, verify, timeout):
        calls.append(
            {
                "session": session,
                "thread": threading.get_ident(),
                "url": url,
                "params": params.copy(),
                "verify": verify,
                "timeout": timeout,
            }
        )
        symbol = url.rsplit("/", 1)[-1]
        response = requests.Response()
        response.status_code, response.url = 200, url
        if "/api/symbol/" in url:
            body = json.dumps(
                {
                    "code": symbol.split(".")[0],
                    "name": symbol,
                    "country": "US",
                    "exchange": "X",
                    "currency": "USD",
                    "type": "ETF",
                    "isin": "test",
                }
            )
        else:
            body = pd.Series(0.001, index=pd.date_range("2010-01-01", periods=36, freq="MS"), name=symbol).to_csv()
        response._content = body.encode()
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    return calls, factory, close


def test_asset_constructor_reuses_one_session(transport) -> None:
    calls, factory, close = transport
    asset = ok.Asset("A.US")
    assert len(asset.ror) == 36
    assert len(calls) == 2
    assert factory.call_count == 1
    assert close.call_count == 1


@pytest.fixture
def fx_lookup(transport: tuple, monkeypatch: pytest.MonkeyPatch) -> dict[str, int | Exception]:
    monkeypatch.setattr("okama.api.namespaces.get_assets_namespaces", lambda: ["INDX", "FX"])
    get = requests.Session.get
    failures: dict[str, int | Exception] = {}

    def get_with_fx(session: requests.Session, url: str, **kwargs: object) -> requests.Response:
        response = get(session, url, **kwargs)
        if "/api/symbol/" in url:
            symbol = url.rsplit("/", 1)[-1]
            failure = failures.get(symbol)
            if isinstance(failure, Exception):
                raise failure
            if failure is not None:
                response.status_code = failure
            else:
                metadata = response.json()
                metadata["currency"] = "KZT" if symbol in {"KASE.INDX", "KZT.FX"} else "RUB"
                response._content = json.dumps(metadata).encode()
        return response

    monkeypatch.setattr(requests.Session, "get", get_with_fx)
    return failures


@pytest.mark.parametrize("constructor", [ok.AssetList, ok.Portfolio, ok.EfficientFrontier])
def test_missing_exchange_rate_identifies_asset_and_target(
    fx_lookup: dict[str, int | Exception], constructor: Callable[..., object]
) -> None:
    fx_lookup["KZTRUB.FX"] = 404

    with pytest.raises(ok.SymbolNotFoundError) as caught:
        constructor(["KASE.INDX", "IMOEX.INDX"], ccy="RUB", inflation=False)

    error = caught.value
    assert error.symbol == "KZTRUB.FX"
    assert error.asset_symbol == "KASE.INDX"
    assert error.target_currency == "RUB"
    assert isinstance(error.__cause__, requests.HTTPError)
    assert error.__cause__.response.status_code == 404


@pytest.mark.parametrize(
    "load",
    [ok.Asset, lambda symbol: ok.AssetList([symbol], ccy="RUB", inflation=False)],
    ids=["asset", "asset-list"],
)
def test_explicit_missing_exchange_rate_has_no_conversion_context(
    fx_lookup: dict[str, int | Exception], load: Callable[[str], object]
) -> None:
    fx_lookup["KZTRUB.FX"] = 404

    with pytest.raises(ok.SymbolNotFoundError) as caught:
        load("KZTRUB.FX")

    error = caught.value
    assert error.symbol == "KZTRUB.FX"
    assert error.asset_symbol is None
    assert error.target_currency is None


@pytest.mark.parametrize("failure", [500, requests.ConnectionError("Test connection failure")])
def test_exchange_rate_transport_failure_is_distinct_from_missing_symbol(
    fx_lookup: dict[str, int | Exception], failure: int | Exception
) -> None:
    fx_lookup["KZTRUB.FX"] = failure

    with pytest.raises(requests.RequestException) as caught:
        ok.AssetList(["KASE.INDX"], ccy="RUB", inflation=False)

    expected_type = requests.HTTPError if failure == 500 else requests.ConnectionError
    assert type(caught.value) is expected_type


def test_exchange_rate_is_applied_to_asset_returns(fx_lookup: dict[str, int | Exception]) -> None:
    assets = ok.AssetList(["KASE.INDX"], ccy="RUB", inflation=False)

    assert assets.assets_ror["KASE.INDX"].iloc[0] == pytest.approx(0.002001)


def test_native_currency_asset_loads_without_exchange_rate(fx_lookup: dict[str, int | Exception]) -> None:
    fx_lookup["KZTRUB.FX"] = 404
    assets = ok.AssetList(["KASE.INDX"], ccy="KZT", inflation=False)

    assert assets.assets_ror["KASE.INDX"].iloc[0] == pytest.approx(0.001)


def test_scoped_metadata_is_decoded_fresh_and_expires(transport) -> None:
    calls, factory, close = transport
    with ok.data_request_scope():
        first = QueryData.get_symbol_info("A.US")
        first["name"] = "mutated"
        second = QueryData.get_symbol_info("A.US")
        assert second["name"] == "A.US"
        assert len(calls) == 1
        assert close.call_count == 0
    assert close.call_count == 1
    with ok.data_request_scope():
        QueryData.get_symbol_info("A.US")
    assert len(calls) == factory.call_count == close.call_count == 2


def test_nested_scope_preserves_outer_session_until_exit(transport) -> None:
    calls, factory, close = transport
    with ok.data_request_scope():
        QueryData.get_symbol_info("A.US")
        with ok.data_request_scope():
            QueryData.get_symbol_info("B.US")
        assert close.call_count == 0
        QueryData.get_symbol_info("C.US")
    assert len(calls) == 3
    assert factory.call_count == close.call_count == 1


def test_timeseries_ranges_are_not_cached(transport) -> None:
    calls, _, _ = transport
    with ok.data_request_scope():
        API.get_ror("USD.FX", first_date="2005-01", last_date="2025-12")
        API.get_ror("USD.FX", first_date="1913-01-01", last_date="2100-01-01")
        API.get_ror("USD.FX", first_date="2005-01", last_date="2025-12")
    assert len(calls) == 3
    assert calls[0]["params"] != calls[1]["params"]


def test_scope_closes_sessions_when_body_raises(transport) -> None:
    _, factory, close = transport
    with pytest.raises(RuntimeError, match="stop"):
        with ok.data_request_scope():
            QueryData.get_symbol_info("A.US")
            raise RuntimeError("stop")
    assert factory.call_count == close.call_count == 1


def test_listmaker_workers_borrow_scope_with_separate_sessions(transport) -> None:
    calls, factory, close = transport
    with ok.data_request_scope():
        assets = ok.AssetList(["A.US", "B.US", "C.US"], inflation=False)
        assert len(assets.assets_ror) == 36
        assert close.call_count == 0
        before = len(calls)
        QueryData.get_symbol_info("A.US")
        assert len(calls) == before
    sessions_by_thread = {}
    for call in calls:
        sessions_by_thread.setdefault(call["thread"], set()).add(id(call["session"]))
    assert all(len(sessions) == 1 for sessions in sessions_by_thread.values())
    assert len({id(call["session"]) for call in calls}) == len(sessions_by_thread)
    assert factory.call_count == close.call_count == len(sessions_by_thread)


def test_independent_thread_scopes_do_not_share_sessions_or_metadata(transport) -> None:
    calls, factory, close = transport
    barrier = threading.Barrier(2)

    def worker() -> str:
        with ok.data_request_scope():
            barrier.wait(timeout=5)
            QueryData.get_symbol_info("A.US")
            return QueryData.get_symbol_info("A.US")["name"]

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert list(executor.map(lambda _: worker(), range(2))) == ["A.US", "A.US"]
    assert len(calls) == factory.call_count == close.call_count == 2
    assert len({id(c["session"]) for c in calls}) == 2


def test_cache_separates_api_class_and_url(transport, monkeypatch) -> None:
    calls, _, _ = transport

    class OtherAPI(API):
        pass

    with ok.data_request_scope():
        API.get_symbol_info("A.US")
        OtherAPI.get_symbol_info("A.US")
        monkeypatch.setattr(API, "api_url", "https://other.example")
        API.get_symbol_info("A.US")
    assert len(calls) == 3


@pytest.mark.parametrize("status", [400, 404, 500])
def test_failed_metadata_is_not_cached(transport, monkeypatch, status: int) -> None:
    calls, factory, close = transport
    get = requests.Session.get
    attempts = 0

    def fail_once(session, url, **kwargs):
        nonlocal attempts
        response = get(session, url, **kwargs)
        attempts += 1
        if attempts == 1:
            response.status_code = status
            response.reason = "test error"
        return response

    monkeypatch.setattr(requests.Session, "get", fail_once)
    with ok.data_request_scope():
        with pytest.raises(requests.HTTPError):
            API.get_symbol_info("A.US")
        assert QueryData.get_symbol_info("A.US")["name"] == "A.US"
    assert len(calls) == 2
    assert factory.call_count == close.call_count == 1


def test_malformed_json_is_not_cached(transport, monkeypatch) -> None:
    calls, _, _ = transport
    get = requests.Session.get
    attempts = 0

    def malformed_once(session, url, **kwargs):
        nonlocal attempts
        response = get(session, url, **kwargs)
        attempts += 1
        if attempts == 1:
            response._content = b"not JSON"
        return response

    monkeypatch.setattr(requests.Session, "get", malformed_once)
    with ok.data_request_scope():
        with pytest.raises(ValueError):
            QueryData.get_symbol_info("A.US")
        assert QueryData.get_symbol_info("A.US")["name"] == "A.US"
    assert len(calls) == 2


@pytest.mark.parametrize("limit", ["entries", "bytes"])
def test_metadata_limit_falls_back_to_fresh_requests(transport, monkeypatch, limit: str) -> None:
    from okama.api.request_scope import _RequestScope

    calls, _, _ = transport
    monkeypatch.setattr(_RequestScope, "_MAX_METADATA_ENTRIES" if limit == "entries" else "_MAX_METADATA_BYTES", 1)
    with ok.data_request_scope():
        for name in ("A.US", "B.US", "B.US", "A.US"):
            QueryData.get_symbol_info(name)
    assert len(calls) == (3 if limit == "entries" else 4)


def test_unscoped_calls_remain_fresh(transport) -> None:
    calls, factory, close = transport
    API.get_symbol_info("A.US")
    API.get_symbol_info("A.US")
    assert len(calls) == factory.call_count == close.call_count == 2


def test_transport_keeps_timeouts_tls_retries_and_timestamp_parameters(transport) -> None:
    calls, _, _ = transport
    API.get_ror("A.US", first_date=pd.Timestamp("2010-01-01"), last_date=pd.Timestamp("2012-12-01"))
    call = calls[0]
    assert call["params"] == {"first_date": "2010-01-01", "last_date": "2012-12-01", "period": "m"}
    assert call["verify"] is True
    assert call["timeout"] == API.default_timeout
    retries = call["session"].adapters["https://"].max_retries
    assert retries.total == 3
    assert retries.backoff_factor == 0.1
    assert retries.status_forcelist == [429, 500, 502, 503, 504]


def test_metadata_cache_key_preserves_complete_request_parameters(transport) -> None:
    calls, _, _ = transport
    with ok.data_request_scope():
        API.connect(endpoint=API.endpoint_symbol, symbol="A.US", first_date="2010-01-01", period="m")
        API.connect(endpoint=API.endpoint_symbol, symbol="A.US", first_date="2011-01-01", period="m")
        API.connect(endpoint=API.endpoint_symbol, symbol="A.US", first_date="2011-01-01", period="d")
        API.connect(endpoint=API.endpoint_symbol, symbol="A.US", first_date=pd.Timestamp("2010-01-01"), period="m")
    assert len(calls) == 3


monthly_calculations = pytest.mark.parametrize(
    ("constructor", "attribute"),
    [
        (ok.AssetList, "assets_close_monthly"),
        (ok.AssetList, "dividends_annual"),
        (ok.AssetList, "dividend_yield"),
        (ok.Portfolio, "dividends"),
    ],
)


@monthly_calculations
def test_monthly_conversion_requests_only_one_close_per_fx_pair(
    transport: tuple, monkeypatch: pytest.MonkeyPatch, constructor: type, attribute: str
) -> None:
    calls, _, _ = transport
    monkeypatch.setattr("okama.api.namespaces.no_dividends_namespaces", lambda: [])
    basket = constructor(["A.US", "B.US", "C.US", "D.US"], inflation=False)
    for item, currency in zip(basket, ["EUR", "EUR", "GBP", "USD"], strict=True):
        item.currency = currency
    calls.clear()
    result = getattr(basket, attribute)
    assert not result.empty
    fx = [call["url"] for call in calls if call["url"].endswith(".FX")]
    assert sorted(fx) == [API.api_url + API.endpoint_close + pair for pair in ("EURUSD.FX", "GBPUSD.FX")]
    if attribute == "assets_close_monthly":
        assert result.iloc[0].tolist() == pytest.approx([1e-6, 1e-6, 1e-6, 0.001])
        calls.clear()
        pd.testing.assert_frame_equal(basket.assets_close_monthly, result)
        assert len([call for call in calls if call["url"].endswith(".FX")]) == 2


@monthly_calculations
def test_monthly_data_shares_one_session_per_calculation(
    transport: tuple, monkeypatch: pytest.MonkeyPatch, constructor: type, attribute: str
) -> None:
    calls, _, close = transport
    monkeypatch.setattr("okama.api.namespaces.no_dividends_namespaces", lambda: [])
    basket = constructor(["A.US", "B.US"], inflation=False)
    calls.clear()
    close.reset_mock()
    assert not getattr(basket, attribute).empty
    assert len(calls) >= 2
    assert len({call["session"] for call in calls}) == 1
    assert close.call_count == 1


@pytest.mark.parametrize("symbols", [["C.US", "A.US", "B.US"], [f"A{i}.US" for i in range(33)]])
def test_symbol_list_batches_returns_without_extra_requests(
    transport: tuple, mocker: MockerFixture, symbols: list[str]
) -> None:
    calls, factory, close = transport
    reader = mocker.spy(pd, "read_csv")
    assets = ok.AssetList(symbols, first_date="2010-01", last_date="2012-12", inflation=False)
    assert list(assets.asset_obj_dict) == symbols
    assert factory.call_count == close.call_count
    returns = [call for call in calls if "/ts/ror/" in call["url"]]
    assert sorted(call["url"].split("/")[-1] for call in returns) == [*sorted(symbols), "USD.FX"]
    assert len(calls) == 2 * len(returns)
    for call in returns:
        assert call["params"] == {"first_date": "2010-01", "last_date": "2012-12", "period": "M"}
    assert reader.call_count < 1 + len(symbols)  # Currency plus the member histories.
    for item in assets:
        pd.testing.assert_series_equal(item.ror, ok.Asset(item.symbol).ror, check_exact=True)


@pytest.mark.parametrize(
    "history",
    [
        "Date,B.US\n2010-01-01,0.1111111111111111\n2010-02-01,-1.11e-17\n2010-04-01,0.02",
        'Date,B.US\n2010-01-01,"0.01"\n2010-02-01,-0.01\n2010-03-01,0.02\n',
        "Date,B.US\n2010-01-01,999999999999999999\n2010-02-01,-0\n2010-03-01,0.02\n",
        "Date,B.US\n",
        "",
        'Date,B.US\n2010-01-01,"0.01\n',
        "Date,B.US\n2010-02-31,0.01\n2010-03-01,0.03\n2010-04-01,0.04\n",
    ],
)
def test_symbol_list_matches_independent_histories(
    transport: tuple, monkeypatch: pytest.MonkeyPatch, history: str
) -> None:
    original = API.get_ror

    def get(symbol: str, **kwargs: object) -> str:
        return history if symbol == "B.US" else original(symbol=symbol, **kwargs)

    monkeypatch.setattr(API, "get_ror", staticmethod(get))
    symbols = ["C.US", "B.US", "A.US"]
    try:
        expected = [ok.Asset(symbol).ror for symbol in symbols]
    except (ValueError, AttributeError, ShortPeriodLengthError) as error:
        with pytest.raises(type(error)) as caught:
            ok.AssetList(symbols, inflation=False)
        assert caught.value.args == error.args
    else:
        assets = ok.AssetList(symbols, inflation=False)
        for item, series in zip(assets, expected, strict=True):
            pd.testing.assert_series_equal(item.ror, series, check_exact=True)


def test_later_malformed_history_does_not_mask_empty_asset(transport: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    original = API.get_ror

    def get(symbol: str, **kwargs: object) -> str:
        if symbol == "A.US":
            return "Date,A.US\n"
        if symbol == "B.US":
            return 'Date,B.US\n2010-01-01,"0.01\n'
        return original(symbol=symbol, **kwargs)

    monkeypatch.setattr(API, "get_ror", staticmethod(get))
    with pytest.raises(ShortPeriodLengthError, match=r"No monthly returns for A\.US"):
        ok.AssetList(["A.US", "B.US"], inflation=False)


def test_later_http_failure_does_not_mask_empty_history(transport: tuple, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOKY_MAX_CPU_COUNT", "1")
    original = API.get_ror

    def get(symbol: str, **kwargs: object) -> str:
        if symbol == "A.US":
            return "Date,A.US\n"
        if symbol == "B.US":
            raise requests.HTTPError("B.US", 500)
        return original(symbol=symbol, **kwargs)

    monkeypatch.setattr(API, "get_ror", staticmethod(get))
    with pytest.raises(ShortPeriodLengthError, match=r"No monthly returns for A\.US"):
        ok.AssetList(["A.US", "B.US"], inflation=False)


def test_short_history_releases_pool_before_traceback(
    transport: tuple, monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> None:
    original = API.get_ror

    def get(symbol: str, **kwargs: object) -> str:
        if symbol == "A.US":
            return "Date,A.US\n2010-01-01,0.01\n2010-02-01,0.03\n"
        return original(symbol=symbol, **kwargs)

    monkeypatch.setattr(API, "get_ror", staticmethod(get))
    close = mocker.spy(Parallel, "__exit__")
    with pytest.raises(ShortPeriodLengthError, match=r"A\.US period length is 2") as caught:
        ok.AssetList(["A.US", "B.US"], inflation=False)
    assert caught.traceback
    assert close.call_count == 1


def test_symbol_list_propagates_fetch_error_after_valid_history(
    transport: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = API.get_ror
    failure = requests.HTTPError("B.US", 500)

    def get(symbol: str, **kwargs: object) -> str:
        if symbol == "B.US":
            raise failure
        return original(symbol=symbol, **kwargs)

    monkeypatch.setattr(API, "get_ror", staticmethod(get))
    with pytest.raises(requests.HTTPError) as caught:
        ok.AssetList(["A.US", "B.US"], inflation=False)
    assert caught.value is failure
