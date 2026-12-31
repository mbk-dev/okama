import pickle
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal
from pytest import approx

import okama as ok
from okama.common.error import ShortPeriodLengthError
from okama.portfolios import mc as mc_module
from tests.helpers.factories import FakeCurrencyAsset


@pytest.fixture
def member(equity_portfolio: ok.Portfolio) -> ok.Portfolio:
    return equity_portfolio


def _outer(member: ok.Portfolio, *, inflation: bool = False, first_date: str | None = None) -> ok.Portfolio:
    return ok.Portfolio([member, "EQ3.US"], ccy="USD", first_date=first_date, inflation=inflation, symbol="outer.PF")


def _assert_history(outer: ok.Portfolio, fresh: ok.Portfolio) -> None:
    assert_series_equal(outer.ror, fresh.ror)
    assert_frame_equal(outer.assets_ror, fresh.assets_ror)
    assert_frame_equal(outer.assets_close_monthly, fresh.assets_close_monthly)
    assert_frame_equal(outer.number_of_securities, fresh.number_of_securities)


def _make_plan(portfolio: ok.Portfolio, discount_rate: float | None = None) -> ok.FinPlan:
    strategy = ok.TimeSeriesStrategy(portfolio, time_series_dic={}, time_series_discounted_values=True)
    stage = ok.FinPlanStage(portfolio, period=1, cashflow_parameters=strategy, name="goals")
    return ok.FinPlan([stage], mc_number=3, seed=42, discount_rate=discount_rate)


@pytest.fixture
def offline_fx(monkeypatch: pytest.MonkeyPatch, _finplan_offline_assets: dict[str, pd.PeriodIndex]) -> None:
    """Stub currency returns and monthly closes with deterministic non-zero FX rates."""
    index = _finplan_offline_assets["index"]
    fx_rates = {"USDEUR.FX": 0.01, "EURUSD.FX": -0.005}

    def fake_currency(symbol: str, first_date: str | None = None, last_date: str | None = None) -> FakeCurrencyAsset:
        fx = FakeCurrencyAsset(symbol, first_date, last_date)
        if symbol in fx_rates:
            fx.ror[:] = fx_rates[symbol]
        return fx

    def fake_get_close(symbol: str, period: str = "M") -> pd.Series:
        rate = fx_rates.get(symbol, 0.0)
        return pd.Series(1.1 * (1.0 + rate) ** np.arange(1, len(index) + 1), index=index, name=symbol)

    monkeypatch.setattr("okama.common.make_asset_list.asset.Asset", fake_currency)
    monkeypatch.setattr("okama.asset.Asset", fake_currency)
    monkeypatch.setattr("okama.common.make_asset_list.QueryData.get_close", staticmethod(fake_get_close))


@pytest.fixture
def inflation_requests(
    monkeypatch: pytest.MonkeyPatch, _finplan_offline_assets: dict[str, pd.PeriodIndex]
) -> list[str]:
    """Stub macro.Inflation offline with regime-changing rates so reloads alter inflation CAGR."""
    index = _finplan_offline_assets["index"]
    rates = np.where(index >= pd.Period("2010-01", freq="M"), 0.005, 0.002)
    full_infl = pd.Series(rates, index=index, name="USD.INFL")

    requests: list[str] = []

    class FakeInflation:
        def __init__(self, symbol: str, first_date: str | None = None, last_date: str | None = None) -> None:
            requests.append(symbol)
            s = full_infl
            if first_date is not None:
                s = s.loc[pd.to_datetime(first_date).to_period("M") :]
            if last_date is not None:
                s = s.loc[: pd.to_datetime(last_date).to_period("M")]
            self.symbol = symbol
            self.values_monthly = s
            self.first_date = s.index[0].to_timestamp(how="start")
            self.last_date = s.index[-1].to_timestamp(how="start")

    monkeypatch.setattr("okama.common.make_asset_list.macro.Inflation", FakeInflation)
    return requests


def test_start_change_realigns_history_once(member: ok.Portfolio, monkeypatch: pytest.MonkeyPatch) -> None:
    outer = _outer(member)

    assert len(outer.ror) == 432
    assert outer.number_of_securities.isna().sum().to_dict() == {member.symbol: 1, "EQ3.US": 1}

    member.first_date = "2010-01"
    fresh = _outer(member)

    assert len(outer.ror) == 192
    assert outer._history_revision == 1
    assert outer.first_date == pd.Timestamp("2010-01-01")
    assert outer.last_date == fresh.last_date
    assert outer.pl == fresh.pl
    assert outer.period_length == fresh.period_length
    assert outer.number_of_securities.isna().sum().to_dict() == {member.symbol: 1, "EQ3.US": 1}
    _assert_history(outer, fresh)
    assert_series_equal(outer.dcf.mc.ror, outer.ror)

    def forbid_reload(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Already-synced portfolio must not reload again")

    monkeypatch.setattr(outer, "_reload_history", forbid_reload)
    assert_series_equal(outer.ror, fresh.ror)
    assert_frame_equal(outer.number_of_securities, fresh.number_of_securities)
    assert outer._history_revision == 1


def test_end_change_and_restoration(
    member: ok.Portfolio,
) -> None:
    outer = _outer(member)
    original_ror = outer.ror.copy()

    member.last_date = "2020-12"
    fresh_short = _outer(member)

    assert_frame_equal(outer.number_of_securities, fresh_short.number_of_securities)
    assert outer.last_date == pd.Timestamp("2020-12-01")
    assert outer.number_of_securities.isna().sum().to_dict() == {member.symbol: 1, "EQ3.US": 1}
    assert_series_equal(outer.ror, fresh_short.ror)
    assert_series_equal(outer.price_drawdowns, fresh_short.price_drawdowns)

    member.last_date = None
    assert outer.last_date == pd.Timestamp("2025-12-01")
    assert_series_equal(outer.ror, original_ror)


def test_currency_change_realigns_prices_returns_and_dividends(
    member: ok.Portfolio,
    offline_fx: None,
) -> None:
    outer = _outer(member)
    original_ror = outer.ror.copy()
    _ = outer.number_of_securities
    _ = outer.dividends

    member.currency = "EUR"
    fresh = _outer(member)

    assert_frame_equal(outer.assets_close_monthly, fresh.assets_close_monthly)
    assert outer.currency == "USD"
    assert outer.currencies[member.symbol] == "EUR"
    assert not outer.ror.equals(original_ror)
    _assert_history(outer, fresh)
    assert_series_equal(outer.dividends, fresh.dividends)


def test_nested_portfolio_with_inflation_realigns_after_member_reload(
    member: ok.Portfolio,
    inflation_requests: list[str],
) -> None:
    outer = _outer(member, inflation=True)
    outer_explicit = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="explicit.PF")
    outer_explicit.dcf.discount_rate = 0.07
    outer_explicit.dcf.cashflow_parameters.indexation = 0.04
    original_discount = outer.dcf.discount_rate
    original_indexation = outer.dcf.cashflow_parameters.indexation
    assert len(outer.inflation_ts) == 432

    member.first_date = "2010-01"
    fresh = _outer(member, inflation=True)

    assert len(outer.inflation_ts) == 192
    assert_series_equal(outer.inflation_ts, fresh.inflation_ts)
    assert_series_equal(outer.ror, fresh.ror)
    assert outer.real_mean_return == approx(fresh.real_mean_return)
    assert outer.dcf.discount_rate != approx(original_discount)
    assert outer.dcf.discount_rate == approx(fresh.dcf.discount_rate)
    assert outer.dcf.cashflow_parameters.indexation != approx(original_indexation)
    assert outer.dcf.cashflow_parameters.indexation == approx(fresh.dcf.cashflow_parameters.indexation)
    assert_frame_equal(outer.dcf.wealth_index(discounting="pv"), fresh.dcf.wealth_index(discounting="pv"))
    assert outer_explicit.dcf.discount_rate == approx(0.07)
    assert outer_explicit.dcf.cashflow_parameters.indexation == approx(0.04)


def test_deeply_nested_portfolio_propagates_inner_member_reload(member: ok.Portfolio) -> None:
    mid = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="mid.PF")
    outer = ok.Portfolio([mid, "EQ4.US"], inflation=False, symbol="outer.PF")
    _ = outer.ror
    _ = outer.number_of_securities

    member.first_date = "2010-01"
    fresh_mid = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="mid.PF")
    fresh_outer = ok.Portfolio([fresh_mid, "EQ4.US"], inflation=False, symbol="outer.PF")

    assert len(outer.ror) == 192
    assert outer.number_of_securities.isna().sum().to_dict() == {"mid.PF": 1, "EQ4.US": 1}
    assert_series_equal(outer.ror, fresh_outer.ror)
    assert_frame_equal(outer.number_of_securities, fresh_outer.number_of_securities)
    assert_series_equal(mid.ror, fresh_mid.ror)


def test_nested_portfolio_cached_dcf_and_mc_refresh_after_member_reload(member: ok.Portfolio) -> None:
    outer = _outer(member)
    outer.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)
    original_hist = outer.dcf.wealth_index(discounting="fv")
    original_mc = outer.dcf.monte_carlo_wealth(discounting="fv")

    member.first_date = "2010-01"
    fresh = _outer(member)
    fresh.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)

    assert_series_equal(outer.dcf.mc.ror, fresh.ror)
    assert not outer.dcf.wealth_index(discounting="fv").equals(original_hist)
    assert not outer.dcf.monte_carlo_wealth(discounting="fv").equals(original_mc)
    assert_frame_equal(outer.dcf.wealth_index(discounting="fv"), fresh.dcf.wealth_index(discounting="fv"))
    assert_frame_equal(
        outer.dcf.mc.monte_carlo_returns_ts,
        fresh.dcf.mc.monte_carlo_returns_ts,
    )
    assert_frame_equal(
        outer.dcf.monte_carlo_wealth(discounting="fv"),
        fresh.dcf.monte_carlo_wealth(discounting="fv"),
    )


def test_incompatible_reload_preserves_history_until_recovery(
    member: ok.Portfolio,
) -> None:
    outer = _outer(member, first_date="2020-01")
    original_ror = outer.ror.copy()
    original_holdings = outer.number_of_securities.copy()
    original_snapshot = outer._member_history_revisions

    member.last_date = "2015-12"
    assert not hasattr(outer, "inflation_ts")
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        _ = outer.ror
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        _ = outer.number_of_securities
    assert outer._history_revision == 0
    assert outer._member_history_revisions == original_snapshot
    assert_series_equal(outer._ror, original_ror)

    member.last_date = None
    assert_series_equal(outer.ror, original_ror)
    assert_frame_equal(outer.number_of_securities, original_holdings)
    assert_series_equal(outer.dcf.mc.ror, original_ror)


@pytest.mark.parametrize(
    ("field", "value", "rate", "discounting"),
    [("first_date", "2010-01", None, "fv"), ("ccy", "EUR", None, "fv"), ("first_date", "2010-01", 0.06, "pv")],
)
def test_plan_redraws_after_member_reload(
    member: ok.Portfolio, offline_fx: None, field: str, value: str, rate: float | None, discounting: str
) -> None:
    plan = _make_plan(_outer(member), discount_rate=rate)
    original = plan.monte_carlo_wealth(discounting=discounting)
    paths = plan.draw_return_paths()

    setattr(member, field, value)
    refreshed = plan.monte_carlo_wealth(discounting=discounting)
    fresh = _make_plan(_outer(member), discount_rate=rate)
    assert not refreshed.equals(original)
    assert not plan.draw_return_paths()[0].equals(paths[0])
    assert plan.history_window == fresh.history_window
    if rate is not None:
        assert plan.discount_rate == approx(rate)
    assert_frame_equal(refreshed, fresh.monte_carlo_wealth(discounting=discounting))
    assert_frame_equal(plan.draw_return_paths()[0], fresh.draw_return_paths()[0])
    assert_frame_equal(plan.wealth_index(discounting=discounting), fresh.wealth_index(discounting=discounting))


def test_plan_rejects_mismatched_end_month_and_stale_paths(member: ok.Portfolio, bond_portfolio: ok.Portfolio) -> None:
    outer = _outer(member)
    two_stage = ok.FinPlan([ok.FinPlanStage(outer, 1), ok.FinPlanStage(bond_portfolio, 1)])
    two_stage.draw_return_paths()

    single_stage = _make_plan(outer)
    old_paths = single_stage.draw_return_paths()

    member.last_date = "2024-12"
    with pytest.raises(ValueError, match="differs from plan start"):
        two_stage.draw_return_paths()
    with pytest.raises(ValueError, match="differs from plan start"):
        two_stage.monte_carlo_wealth()

    assert single_stage.t0 == pd.Timestamp("2024-12-01")
    with pytest.raises(ValueError, match="PeriodIndex 2024-12:2025-11"):
        single_stage.run_monte_carlo(return_paths=old_paths)


def test_plan_recovers_after_incompatible_reload(
    member: ok.Portfolio,
) -> None:
    outer = _outer(member, first_date="2020-01")
    plan = _make_plan(outer)
    original_wealth = plan.monte_carlo_wealth()

    member.last_date = "2015-12"
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        plan.monte_carlo_wealth()
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        plan.draw_return_paths()
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        plan.wealth_index()

    member.last_date = None
    assert_frame_equal(plan.monte_carlo_wealth(), original_wealth)


def test_unchanged_member_history_preserves_nested_portfolio_and_plan_caches(
    member: ok.Portfolio, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = _outer(member)
    plan = _make_plan(outer)

    ror_before = outer.ror.copy()
    holdings_before = outer.number_of_securities.copy()
    wealth_before = plan.monte_carlo_wealth()
    paths_before = plan.draw_return_paths()
    draw = outer.dcf.mc.monte_carlo_returns_ts

    def forbid_reload(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unchanged nested member must not trigger reload")

    def forbid_draw(**kwargs: Any) -> None:
        raise AssertionError("Unchanged nested member must not trigger FinPlan redraw")

    monkeypatch.setattr(outer, "_reload_history", forbid_reload)
    monkeypatch.setattr(mc_module, "generate_returns_ts", forbid_draw)

    assert_series_equal(outer.ror, ror_before)
    assert_frame_equal(outer.number_of_securities, holdings_before)
    assert outer.currencies[member.symbol] == "USD"
    assert_frame_equal(plan.monte_carlo_wealth(), wealth_before)
    assert_frame_equal(plan.draw_return_paths()[0], paths_before[0])
    assert outer._history_revision == 0
    assert outer.dcf.mc.monte_carlo_returns_ts is draw


def test_shared_diamond_nested_graph_uses_flat_distinct_member_signature(member: ok.Portfolio) -> None:
    pair = (
        ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="l0a.PF"),
        ok.Portfolio([member, "EQ4.US"], inflation=False, symbol="l0b.PF"),
    )
    for level in range(1, 20):
        pair = (
            ok.Portfolio([pair[0], pair[1]], inflation=False, symbol=f"l{level}a.PF"),
            ok.Portfolio([pair[0], pair[1]], inflation=False, symbol=f"l{level}b.PF"),
        )
    top = ok.Portfolio([pair[0], pair[1]], inflation=False, symbol="top.PF")
    # 20 levels x 2 + 1 inner leaf = 41 distinct nested portfolios (2^20 paths, flat signature).
    assert len(top._member_history_revisions) == 41

    member.first_date = "2010-01"
    assert len(top.ror) == 192
    assert top._history_revision == 1
    assert member._history_revision == 1


def _indexed_plan(portfolio: ok.Portfolio, strategy: ok.IndexationStrategy, rate: float | None = None) -> ok.FinPlan:
    stage = ok.FinPlanStage(portfolio, 1, cashflow_parameters=strategy)
    return ok.FinPlan([stage], initial_investment=10_000.0, discount_rate=rate, mc_number=3, seed=7)


def test_stage_and_plan_rates_follow_inflation_unless_explicit(
    member: ok.Portfolio,
    inflation_requests: list[str],
) -> None:
    outer = _outer(member, inflation=True)

    stage_ind = ok.IndexationStrategy(outer, frequency="month", amount=-100.0, indexation="inflation")
    vds_strategy = ok.VanguardDynamicSpending(outer, percentage=-0.04, indexation="inflation")
    explicit_ind = ok.IndexationStrategy(outer, frequency="month", amount=-100.0, indexation=0.04)

    plan = _indexed_plan(outer, stage_ind)
    plan_explicit = _indexed_plan(outer, explicit_ind, rate=0.06)
    original_ind = stage_ind.indexation
    original_vds = vds_strategy.indexation
    original_plan_discount = plan.discount_rate

    member.first_date = "2010-01"
    fresh_outer = _outer(member, inflation=True)
    fresh_ind = ok.IndexationStrategy(fresh_outer, frequency="month", amount=-100.0, indexation="inflation")
    fresh_vds = ok.VanguardDynamicSpending(fresh_outer, percentage=-0.04, indexation="inflation")
    fresh_plan = _indexed_plan(fresh_outer, fresh_ind)

    assert stage_ind.indexation != approx(original_ind)
    assert stage_ind.indexation == approx(fresh_ind.indexation)
    assert vds_strategy.indexation != approx(original_vds)
    assert vds_strategy.indexation == approx(fresh_vds.indexation)
    assert plan.discount_rate != approx(original_plan_discount)
    assert plan.discount_rate == approx(fresh_plan.discount_rate)
    assert_frame_equal(
        plan.monte_carlo_wealth(discounting="pv"),
        fresh_plan.monte_carlo_wealth(discounting="pv"),
    )
    assert_frame_equal(
        plan.wealth_index(discounting="pv"),
        fresh_plan.wealth_index(discounting="pv"),
    )
    assert explicit_ind.indexation == approx(0.04)
    assert plan_explicit.discount_rate == approx(0.06)


def test_inferred_rates_for_short_history(
    member: ok.Portfolio,
    inflation_requests: list[str],
) -> None:
    outer = _outer(member, inflation=True)

    member.first_date = "2025-07"
    fresh = _outer(member, inflation=True)

    assert len(outer.ror) == 6
    assert outer.dcf.discount_rate == approx(fresh.dcf.discount_rate)
    assert outer.dcf.discount_rate == approx(ok.settings.DEFAULT_DISCOUNT_RATE)
    assert pd.isna(outer.dcf.cashflow_parameters.indexation)
    assert pd.isna(fresh.dcf.cashflow_parameters.indexation)


def test_finplan_draw_return_paths_preserved_when_reading_refreshed_discount_rate(
    member: ok.Portfolio,
    inflation_requests: list[str],
) -> None:
    outer = _outer(member, inflation=True)
    plan = ok.FinPlan(
        [ok.FinPlanStage(outer, 1)],
        initial_investment=10_000.0,
        mc_number=3,
        seed=None,
    )

    member.first_date = "2010-01"
    drawn = plan.draw_return_paths()
    assert plan._return_paths is not None
    fresh = _outer(member, inflation=True)
    assert plan.discount_rate == approx(ok.FinPlan([ok.FinPlanStage(fresh, 1)], mc_number=3, seed=1).discount_rate)
    assert plan._return_paths is not None
    drawn_again = plan.draw_return_paths()
    for p1, p2 in zip(drawn, drawn_again, strict=True):
        assert_frame_equal(p1, p2)


def test_legacy_nested_pickle_refreshes_before_serving_cached_returns(member: ok.Portfolio) -> None:
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False)
    assets = ok.AssetList([member, "EQ3.US"], inflation=False)
    assert len(outer.ror) == 432
    del outer._member_history_revisions, assets._member_history_revisions
    member.first_date = "2010-01"
    restored, stale = pickle.loads(pickle.dumps((outer, assets)))
    assert len(restored.ror) == 192
    assert restored.dcf.mc.ror.index.equals(restored.ror.index)
    with pytest.raises(ValueError, match="rebuild AssetList"):
        _ = stale.assets_ror


def test_cached_mc_draw_refreshes_on_first_read_after_member_reload(member: ok.Portfolio) -> None:
    outer = _outer(member)
    outer.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)
    mc = outer.dcf.mc
    original = mc.monte_carlo_returns_ts.copy()

    member.first_date = "2010-01"
    refreshed = mc.monte_carlo_returns_ts
    assert not refreshed.equals(original)
    fresh = _outer(member)
    fresh.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)
    assert_frame_equal(refreshed, fresh.dcf.mc.monte_carlo_returns_ts)
    assert mc.monte_carlo_returns_ts is refreshed


def test_switching_inflation_refreshes_nested_history_before_copy(
    member: ok.Portfolio,
    inflation_requests: list[str],
) -> None:
    outer = _outer(member)
    outer.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)
    old_draw = outer.dcf.mc.monte_carlo_returns_ts.copy()
    assert len(outer.ror) == 432

    member.first_date = "2010-01"
    adjusted = outer.with_inflation(True)
    assert inflation_requests == ["USD.INFL"]
    assert outer._history_revision == 1
    fresh = _outer(member, inflation=True)
    fresh.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)
    assert len(adjusted.ror) == 192
    assert_series_equal(adjusted.ror, fresh.ror)
    assert_series_equal(adjusted.inflation_ts, fresh.inflation_ts)
    assert adjusted.dcf.discount_rate == approx(fresh.dcf.discount_rate)
    assert adjusted.dcf.cashflow_parameters.indexation == approx(fresh.dcf.cashflow_parameters.indexation)
    draw = adjusted.dcf.mc.monte_carlo_returns_ts
    assert not draw.equals(old_draw)
    assert_frame_equal(draw, fresh.dcf.mc.monte_carlo_returns_ts)
    assert adjusted.dcf.mc.monte_carlo_returns_ts is draw
    assert not hasattr(outer, "inflation")


@pytest.mark.parametrize("change", ["first_date", "currency"])
@pytest.mark.parametrize("first_read", ["ror", "monte_carlo_returns_ts"])
def test_separate_mc_refreshes_its_own_cached_history(
    member: ok.Portfolio,
    offline_fx: None,
    change: str,
    first_read: str,
) -> None:
    outer = _outer(member)
    mc = ok.MonteCarlo(parent=outer.dcf, period=1, mc_number=3, seed=7)
    old_draw = mc.monte_carlo_returns_ts
    assert mc.monte_carlo_returns_ts is old_draw
    if change == "first_date":
        member.first_date = "2010-01"
    else:
        member.currency = "EUR"

    first = getattr(mc, first_read)
    fresh = _outer(member)
    expected = ok.MonteCarlo(parent=fresh.dcf, period=1, mc_number=3, seed=7)
    if first_read == "ror":
        assert_series_equal(first, fresh.ror)
    else:
        assert_frame_equal(first, expected.monte_carlo_returns_ts)
    assert_series_equal(mc.ror, fresh.ror)
    draw = mc.monte_carlo_returns_ts
    assert not draw.equals(old_draw)
    assert_frame_equal(draw, expected.monte_carlo_returns_ts)
    assert mc.monte_carlo_returns_ts is draw


@pytest.mark.parametrize("rate", [None, 0.06])
@pytest.mark.parametrize("rate_first", [False, True])
def test_separate_dcf_refreshes_cached_wealth_and_discount(
    rate: float | None,
    rate_first: bool,
    member: ok.Portfolio,
    inflation_requests: list[str],
) -> None:
    outer = _outer(member, inflation=True)
    dcf = ok.PortfolioDCF(parent=outer, discount_rate=rate)
    original = dcf.wealth_index(discounting="pv")
    member.first_date = "2010-01"
    fresh = _outer(member, inflation=True)
    fresh.dcf.discount_rate = rate
    if rate_first:
        assert dcf.discount_rate == approx(fresh.dcf.discount_rate)
    refreshed = dcf.wealth_index(discounting="pv")
    assert len(refreshed) < len(original)
    assert_frame_equal(refreshed, fresh.dcf.wealth_index(discounting="pv"))
    assert dcf.discount_rate == approx(fresh.dcf.discount_rate)


@pytest.mark.parametrize("indexation", [None, "inflation", 0.04])
def test_separate_dcf_reuses_reindexed_forecast(
    member: ok.Portfolio, inflation_requests: list[str], indexation: str | float | None
) -> None:
    def forecast() -> ok.PortfolioDCF:
        outer = _outer(member, inflation=True)
        dcf = ok.PortfolioDCF(parent=outer)
        dcf.cashflow_parameters = ok.IndexationStrategy(outer, frequency="month", amount=100.0, indexation=indexation)
        dcf.set_mc_parameters(period=2, mc_number=3, seed=7)
        return dcf

    dcf = forecast()
    original = dcf.monte_carlo_wealth()
    member.first_date = "2010-01"
    fresh = forecast()
    wealth = dcf.monte_carlo_wealth()
    assert not wealth.equals(original)
    assert_frame_equal(wealth, fresh.monte_carlo_wealth())
    cached = dcf._monte_carlo_wealth_fv
    assert_frame_equal(dcf.monte_carlo_cash_flow("fv"), fresh.monte_carlo_cash_flow("fv"))
    assert dcf._monte_carlo_wealth_fv is cached
