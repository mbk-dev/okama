"""Offline portfolio history and cash-flow contracts for switching inflation."""

import warnings

import pandas as pd
import pytest
from pytest_mock import MockerFixture

import okama as ok
from okama.api.data_queries import QueryData
from okama.common.error import ShortPeriodLengthError


@pytest.fixture
def histories(monkeypatch: pytest.MonkeyPatch) -> dict[str, pd.Series]:
    months = pd.period_range("2020-01", "2021-12", freq="M")
    data = {
        symbol: pd.Series(rate, index=months, name=symbol)
        for symbol, rate in {
            "A.US": 0.01,
            "B.US": -0.01,
            "C.US": 0.02,
            "EURUSD.FX": 0.03,
            "USD.FX": 0.0,
            "USDGBP.FX": 0.01,
            "GBP.FX": 0.0,
        }.items()
    }
    data["USD.INFL"] = pd.Series(0.005, index=months[2:-3], name="USD.INFL")
    data["GBP.INFL"] = pd.Series(0.002, index=months[:-1], name="GBP.INFL")

    def info(symbol: str) -> dict[str, str]:
        ccy = {"C.US": "EUR", "GBP.FX": "GBP", "GBP.INFL": "GBP"}.get(symbol, "USD")
        return {
            "code": symbol.split(".")[0],
            "name": symbol,
            "country": "US",
            "exchange": "X",
            "isin": "test",
            "type": "ETF",
            "currency": ccy,
        }

    def series(
        symbol: str, first_date: str | None = None, last_date: str | None = None, period: str = "M"
    ) -> pd.Series:
        return data[symbol].loc[first_date:last_date].copy()

    def csv_history(symbol: str, **kwargs: object) -> str:
        return QueryData.get_ror(symbol, **kwargs).to_timestamp().to_csv()

    monkeypatch.setattr("okama.api.api_methods.API.get_ror", staticmethod(csv_history))
    monkeypatch.setattr("okama.api.namespaces.get_assets_namespaces", lambda: ["US", "FX"])
    monkeypatch.setattr(QueryData, "get_symbol_info", staticmethod(info))
    monkeypatch.setattr(QueryData, "get_ror", staticmethod(series))
    monkeypatch.setattr(QueryData, "get_macro_ts", staticmethod(series))
    return data


@pytest.fixture(params=[("B.US", "month"), ("C.US", "year"), ("C.US", "none")])
def portfolio_pair(histories: dict, request: pytest.FixtureRequest) -> dict[bool, ok.Portfolio]:
    second, period = request.param
    return {
        enabled: ok.Portfolio(
            ["A.US", second],
            weights=[0.3, 0.7],
            symbol="test.PF",
            rebalancing_strategy=ok.Rebalance(period=period),
            inflation=enabled,
        )
        for enabled in (False, True)
    }


@pytest.mark.parametrize("enabled", [True, False])
def test_switch_matches_fresh_history(portfolio_pair: dict[bool, ok.Portfolio], enabled: bool) -> None:
    fresh = portfolio_pair[enabled]
    result = portfolio_pair[not enabled].with_inflation(enabled)
    assert result.symbol == fresh.symbol
    assert len(result.ror) == (19 if enabled else 24)
    assert (result.first_date, result.last_date, result.pl) == (fresh.first_date, fresh.last_date, fresh.pl)
    pd.testing.assert_frame_equal(result.assets_ror, fresh.assets_ror)
    pd.testing.assert_series_equal(result.ror, fresh.ror)
    pd.testing.assert_frame_equal(result.wealth_index, fresh.wealth_index)
    assert ("USD.INFL" in result.wealth_index) == enabled


@pytest.mark.parametrize("enabled", [True, False])
def test_switch_leaves_source_unchanged(portfolio_pair: dict[bool, ok.Portfolio], enabled: bool) -> None:
    source = portfolio_pair[not enabled]
    original = source.wealth_index.copy()
    result = source.with_inflation(enabled)
    assert result is not source
    assert hasattr(source, "inflation") != enabled
    pd.testing.assert_frame_equal(source.wealth_index, original)


@pytest.mark.parametrize("enabled", [True, False])
def test_same_mode_returns_existing_portfolio(portfolio_pair: dict[bool, ok.Portfolio], enabled: bool) -> None:
    result = portfolio_pair[not enabled].with_inflation(enabled)
    assert hasattr(result, "inflation") == enabled
    assert result.with_inflation(enabled) is result


@pytest.mark.parametrize("enabled", [True, False])
def test_switch_downloads_only_missing_inflation(
    portfolio_pair: dict[bool, ok.Portfolio], mocker: MockerFixture, enabled: bool
) -> None:
    ror = mocker.spy(QueryData, "get_ror")
    macro = mocker.spy(QueryData, "get_macro_ts")
    result = portfolio_pair[not enabled].with_inflation(enabled)
    assert hasattr(result, "inflation") == enabled
    ror.assert_not_called()
    if enabled:
        macro.assert_called_once_with("USD.INFL", None, None, period="M")
    else:
        macro.assert_not_called()


def test_discontinued_fund(histories: dict) -> None:
    histories["B.US"] = histories["B.US"].loc[:"2021-06"]
    inflation = pd.Series(0.005, index=histories["A.US"].index, name="USD.INFL")
    inflation.loc["2021-07":] = 0.1
    histories["USD.INFL"] = inflation
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        source = ok.Portfolio(["A.US", "B.US"], last_date="2021-12", inflation=False)
        result = source.with_inflation(True)
        restored = result.with_inflation(False)
    assert result.last_date == restored.last_date == pd.Timestamp("2021-06-01")
    assert result.wealth_index.index[-1] == pd.Period("2021-06", freq="M")
    assert result.inflation_ts.index.equals(source.ror.index)
    assert result.dcf.cashflow_parameters.indexation == pytest.approx(1.005**12 - 1)
    pd.testing.assert_series_equal(restored.ror, source.ror)


def test_requested_window_survives_switch_and_reload(histories: dict, mocker: MockerFixture) -> None:
    source = ok.Portfolio(["A.US", "B.US"], first_date="2020-02", last_date="2021-11", inflation=False)
    _ = source.assets_first_dates
    ror = mocker.spy(QueryData, "get_ror")
    with pytest.warns(UserWarning, match="2021-11.*USD.INFL.*2021-09"):
        result = source.with_inflation(True)
    restored = result.with_inflation(False)
    ror.assert_not_called()
    pd.testing.assert_series_equal(restored.ror, source.ror)
    assert "USD.INFL" not in source.assets_first_dates
    assert result.assets_last_dates["USD.INFL"] == pd.Timestamp("2021-09")
    restored.first_date = "2020-06"
    restored.currency = "GBP"
    switched = restored.with_inflation(True)
    assert switched.inflation == "GBP.INFL"
    assert (switched.first_date, switched.last_date) == (pd.Timestamp("2020-06"), pd.Timestamp("2021-11"))
    assert switched.assets_ror["A.US"].iloc[0] == pytest.approx(0.0201)


@pytest.mark.parametrize("count", [0, 12])
def test_missing_inflation_overlap_matches_constructor(histories: dict, count: int) -> None:
    histories["USD.INFL"] = pd.Series(0.003, index=pd.period_range("2018-01", periods=count, freq="M"), name="USD.INFL")
    source = ok.Portfolio(["A.US"], inflation=False)
    original = source.ror.copy()
    with pytest.raises(IndexError):
        ok.Portfolio(["A.US"], inflation=True)
    with pytest.raises(IndexError):
        source.with_inflation(True)
    pd.testing.assert_series_equal(source.ror, original)
    assert not hasattr(source, "inflation")


def test_switch_keeps_nested_member(histories: dict, mocker: MockerFixture) -> None:
    member = ok.Portfolio(["A.US"], inflation=False)
    source = ok.Portfolio([member, "B.US"], inflation=False)
    ror = mocker.spy(QueryData, "get_ror")
    result = source.with_inflation(True)
    assert result.inflation == "USD.INFL"
    assert result[0] is member
    ror.assert_not_called()


def test_switch_recalculates_automatic_rates(histories: dict) -> None:
    source = ok.Portfolio(["A.US"], inflation=False)
    source.dcf.cashflow_parameters.frequency = "month"
    source.dcf.cashflow_parameters.amount = 100
    original = source.dcf.cash_flow_ts(discounting="fv").copy()
    result = source.with_inflation(True)
    strategy = result.dcf.cashflow_parameters
    assert strategy.parent is strategy.portfolio is result
    assert result.dcf.discount_rate == pytest.approx(1.005**12 - 1)
    assert result.dcf.cash_flow_ts(discounting="fv").iloc[12] == pytest.approx(100 * 1.005**12)
    pd.testing.assert_series_equal(result.with_inflation(False).dcf.cash_flow_ts(discounting="fv"), original)
    assert source.dcf.cashflow_parameters.parent is source


@pytest.mark.parametrize("indexation", [None, "inflation"])
def test_currency_reload_updates_inflation_rates(histories: dict, indexation: str | None) -> None:
    result = ok.Portfolio(["A.US"], inflation=False).with_inflation(True)
    result.dcf.cashflow_parameters.indexation = indexation
    result.currency = "GBP"
    assert result.dcf.discount_rate == pytest.approx(1.002**12 - 1)
    assert result.dcf.cashflow_parameters.indexation == pytest.approx(1.002**12 - 1)


def test_date_reload_updates_inflation_rates(histories: dict) -> None:
    histories["USD.INFL"].loc["2020-10":] = 0.01
    result = ok.Portfolio(["A.US"], inflation=False).with_inflation(True)
    result.first_date = "2020-10"
    assert result.dcf.discount_rate == pytest.approx(1.01**12 - 1)
    assert result.dcf.cashflow_parameters.indexation == pytest.approx(1.01**12 - 1)


def test_switch_preserves_explicit_settings_independently(histories: dict) -> None:
    source = ok.Portfolio(["A.US", "B.US"], inflation=False)
    source.dcf.discount_rate = 0.07
    source.dcf.cashflow_parameters.indexation = 0.03
    source.dcf.cashflow_parameters.extra_cashflow_ts = {"2020-05": 150}
    source.dcf.set_mc_parameters(distribution="lognorm", period=3, mc_number=5, seed=42)
    result = source.with_inflation(True)
    assert result.dcf.discount_rate == 0.07
    assert result.dcf.cashflow_parameters.indexation == 0.03
    assert result.dcf.cashflow_parameters.extra_cashflow_ts == {"2020-05": 150}
    mc = result.dcf.mc
    assert (mc.distribution, mc.period, mc.mc_number, mc.seed) == ("lognorm", 3, 5, 42)
    pd.testing.assert_series_equal(mc.ror, result.ror)
    result.currency = "GBP"
    assert result.dcf.discount_rate == 0.07
    assert result.dcf.cashflow_parameters.indexation == 0.03
    result.dcf.cashflow_parameters.extra_cashflow_ts.clear()
    result.rebalancing_strategy.period = "year"
    assert source.dcf.cashflow_parameters.extra_cashflow_ts == {"2020-05": 150}
    assert source.rebalancing_strategy.period == "month"


def test_explicit_inflation_indexation_keeps_resolved_rate_when_disabled(histories: dict) -> None:
    source = ok.Portfolio(["A.US"])
    source.dcf.cashflow_parameters.indexation = "inflation"
    nominal = source.with_inflation(False)
    assert nominal.dcf.cashflow_parameters.indexation == pytest.approx(1.005**12 - 1)
    histories["USD.INFL"] *= 2
    assert nominal.with_inflation(True).dcf.cashflow_parameters.indexation == pytest.approx(1.01**12 - 1)


def test_disabled_cashflows_stay_disabled(histories: dict) -> None:
    source = ok.Portfolio(["A.US"])
    source.dcf.cashflow_parameters = None
    result = source.with_inflation(False)
    assert not hasattr(result, "inflation")
    assert result.dcf.cashflow_parameters is None


def test_custom_asset_switch_requires_three_common_months(histories: dict) -> None:
    asset = ok.CustomAsset("LOCAL", "USD", ror=histories["A.US"].iloc[:4])
    source = ok.Portfolio([asset], inflation=False)
    original = source.ror.copy()
    with pytest.raises(ShortPeriodLengthError):
        ok.Portfolio([asset], inflation=True)
    with pytest.raises(ShortPeriodLengthError):
        source.with_inflation(True)
    pd.testing.assert_series_equal(source.ror, original)
    assert not hasattr(source, "inflation")


def test_custom_asset_switch_accepts_exactly_three_common_months(histories: dict) -> None:
    asset = ok.CustomAsset("LOCAL", "USD", ror=histories["A.US"].iloc[:5])
    source = ok.Portfolio([asset], symbol="local.PF", inflation=False)
    original = source.wealth_index.copy()
    result = source.with_inflation(True)
    fresh = ok.Portfolio([asset], symbol="local.PF", inflation=True)
    assert result.ror.index.equals(pd.period_range("2020-03", "2020-05", freq="M"))
    pd.testing.assert_frame_equal(result.assets_ror, fresh.assets_ror)
    pd.testing.assert_series_equal(result.ror, fresh.ror)
    pd.testing.assert_frame_equal(result.wealth_index, fresh.wealth_index)
    pd.testing.assert_frame_equal(source.wealth_index, original)
    assert len(source.ror) == 5
    assert not hasattr(source, "inflation")


def test_custom_asset_switch_rejects_reserved_inflation_symbol(histories: dict) -> None:
    asset = ok.CustomAsset("USD.INFL", "USD", ror=histories["A.US"])
    source = ok.Portfolio([asset], inflation=False)
    with pytest.raises(ValueError, match="USD.INFL"):
        source.with_inflation(True)
    assert not hasattr(source, "inflation")


@pytest.mark.parametrize("edit", ["dictionary", "series"])
def test_switch_preserves_in_place_schedule_edits(histories: dict, edit: str) -> None:
    source = ok.Portfolio(["A.US"], inflation=False)
    strategy = ok.TimeSeriesStrategy(
        source, initial_investment=1000, time_series_dic={"2020-06": 100.0}, time_series_discounted_values=False
    )
    source.dcf.cashflow_parameters = strategy
    assert source.dcf.cash_flow_ts("fv").loc["2020-06"] == 100
    if edit == "dictionary":
        strategy.time_series_dic["2020-06"] = -50
    else:
        strategy.time_series.iloc[0] = -50
    result = source.with_inflation(True)
    assert result.dcf.cash_flow_ts("fv").loc["2020-06"] == -50
    result.dcf.cashflow_parameters.time_series.iloc[0] = 20
    assert source.dcf.cash_flow_ts("fv").loc["2020-06"] == -50
