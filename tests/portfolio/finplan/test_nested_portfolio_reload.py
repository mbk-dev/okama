import pickle
import re
from typing import Any

import numpy as np
import pandas as pd
import pytest

import okama as ok
from okama.common.error import ShortPeriodLengthError
from okama.portfolios import mc as mc_module
from tests.helpers.factories import FakeCurrencyAsset


def _make_plan(portfolio: ok.Portfolio, **kwargs: Any) -> ok.FinPlan:
    strategy = ok.TimeSeriesStrategy(portfolio, time_series_dic={}, time_series_discounted_values=True)
    stage = ok.FinPlanStage(portfolio, period=1, cashflow_parameters=strategy, name="goals")
    return ok.FinPlan([stage], mc_number=3, seed=42, **kwargs)


def _install_offline_fx(monkeypatch: pytest.MonkeyPatch, index: pd.PeriodIndex) -> None:
    """Stub currency returns and monthly closes with deterministic non-zero FX rates."""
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


def _install_offline_inflation(monkeypatch: pytest.MonkeyPatch, index: pd.PeriodIndex) -> None:
    """Stub macro.Inflation offline with regime-changing rates so reloads alter inflation CAGR."""
    rates = np.where(index >= pd.Period("2010-01", freq="M"), 0.005, 0.002)
    full_infl = pd.Series(rates, index=index, name="USD.INFL")

    class FakeInflation:
        def __init__(self, symbol: str, first_date: str | None = None, last_date: str | None = None) -> None:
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


def test_nested_portfolio_aligns_returns_prices_and_holdings_after_member_first_date_change(
    equity_portfolio: ok.Portfolio, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")

    assert len(outer.ror) == 432
    assert outer.number_of_securities.isna().sum().to_dict() == {member.symbol: 1, "EQ3.US": 1}

    member.first_date = "2010-01"
    fresh = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")

    assert len(outer.ror) == 192
    assert outer._history_revision == 1
    assert outer.first_date == pd.Timestamp("2010-01-01")
    assert outer.last_date == fresh.last_date
    assert outer.pl == fresh.pl
    assert outer.period_length == fresh.period_length
    assert outer.number_of_securities.isna().sum().to_dict() == {member.symbol: 1, "EQ3.US": 1}
    pd.testing.assert_series_equal(outer.ror, fresh.ror)
    pd.testing.assert_frame_equal(outer.assets_ror, fresh.assets_ror)
    pd.testing.assert_frame_equal(outer.assets_close_monthly, fresh.assets_close_monthly)
    pd.testing.assert_frame_equal(outer.number_of_securities, fresh.number_of_securities)
    pd.testing.assert_series_equal(outer.dcf.mc.ror, outer.ror)

    # Subsequent reads after syncing must reuse the refreshed snapshot without reloading again.
    def forbid_reload(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Already-synced portfolio must not reload again")

    monkeypatch.setattr(outer, "_reload_history", forbid_reload)
    pd.testing.assert_series_equal(outer.ror, fresh.ror)
    pd.testing.assert_frame_equal(outer.number_of_securities, fresh.number_of_securities)
    assert outer._history_revision == 1


def test_nested_portfolio_aligns_after_member_last_date_change_and_restores_bound(
    equity_portfolio: ok.Portfolio,
) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
    original_ror = outer.ror.copy()

    member.last_date = "2020-12"
    fresh_short = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")

    assert outer.last_date == pd.Timestamp("2020-12-01")
    assert outer.number_of_securities.isna().sum().to_dict() == {member.symbol: 1, "EQ3.US": 1}
    pd.testing.assert_series_equal(outer.ror, fresh_short.ror)
    pd.testing.assert_frame_equal(outer.number_of_securities, fresh_short.number_of_securities)
    pd.testing.assert_series_equal(outer.price_drawdowns, fresh_short.price_drawdowns)

    member.last_date = None
    assert outer.last_date == pd.Timestamp("2025-12-01")
    pd.testing.assert_series_equal(outer.ror, original_ror)


def test_nested_portfolio_aligns_returns_prices_and_holdings_after_member_currency_change(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_fx(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=False, symbol="outer.PF")
    original_ror = outer.ror.copy()
    _ = outer.number_of_securities
    _ = outer.dividends

    member.currency = "EUR"
    fresh = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=False, symbol="outer.PF")

    assert outer.currency == "USD"
    assert outer.currencies[member.symbol] == "EUR"
    assert not outer.ror.equals(original_ror)
    pd.testing.assert_series_equal(outer.ror, fresh.ror)
    pd.testing.assert_frame_equal(outer.assets_ror, fresh.assets_ror)
    pd.testing.assert_frame_equal(outer.assets_close_monthly, fresh.assets_close_monthly)
    pd.testing.assert_frame_equal(outer.number_of_securities, fresh.number_of_securities)
    pd.testing.assert_series_equal(outer.dividends, fresh.dividends)


def test_nested_portfolio_with_inflation_realigns_after_member_reload(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_inflation(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")
    outer_explicit = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="explicit.PF")
    outer_explicit.dcf.discount_rate = 0.07
    outer_explicit.dcf.cashflow_parameters.indexation = 0.04
    original_discount = outer.dcf.discount_rate
    original_indexation = outer.dcf.cashflow_parameters.indexation
    assert len(outer.inflation_ts) == 432

    member.first_date = "2010-01"
    fresh = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")

    assert len(outer.inflation_ts) == 192
    pd.testing.assert_series_equal(outer.inflation_ts, fresh.inflation_ts)
    pd.testing.assert_series_equal(outer.ror, fresh.ror)
    assert outer.real_mean_return == pytest.approx(fresh.real_mean_return)
    assert outer.dcf.discount_rate != pytest.approx(original_discount)
    assert outer.dcf.discount_rate == pytest.approx(fresh.dcf.discount_rate)
    assert outer.dcf.cashflow_parameters.indexation != pytest.approx(original_indexation)
    assert outer.dcf.cashflow_parameters.indexation == pytest.approx(fresh.dcf.cashflow_parameters.indexation)
    pd.testing.assert_frame_equal(outer.dcf.wealth_index(discounting="pv"), fresh.dcf.wealth_index(discounting="pv"))
    assert outer_explicit.dcf.discount_rate == pytest.approx(0.07)
    assert outer_explicit.dcf.cashflow_parameters.indexation == pytest.approx(0.04)


def test_deeply_nested_portfolio_propagates_inner_member_reload(equity_portfolio: ok.Portfolio) -> None:
    inner = equity_portfolio
    mid = ok.Portfolio([inner, "EQ3.US"], inflation=False, symbol="mid.PF")
    outer = ok.Portfolio([mid, "EQ4.US"], inflation=False, symbol="outer.PF")
    _ = outer.ror
    _ = outer.number_of_securities

    inner.first_date = "2010-01"
    fresh_mid = ok.Portfolio([inner, "EQ3.US"], inflation=False, symbol="mid.PF")
    fresh_outer = ok.Portfolio([fresh_mid, "EQ4.US"], inflation=False, symbol="outer.PF")

    assert len(outer.ror) == 192
    assert outer.number_of_securities.isna().sum().to_dict() == {"mid.PF": 1, "EQ4.US": 1}
    pd.testing.assert_series_equal(outer.ror, fresh_outer.ror)
    pd.testing.assert_frame_equal(outer.number_of_securities, fresh_outer.number_of_securities)
    pd.testing.assert_series_equal(mid.ror, fresh_mid.ror)


def test_nested_portfolio_cached_dcf_and_mc_refresh_after_member_reload(equity_portfolio: ok.Portfolio) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
    outer.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)
    original_hist = outer.dcf.wealth_index(discounting="fv")
    original_mc = outer.dcf.monte_carlo_wealth(discounting="fv")

    member.first_date = "2010-01"
    fresh = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
    fresh.dcf.set_mc_parameters(period=1, mc_number=3, seed=7)

    assert not outer.dcf.wealth_index(discounting="fv").equals(original_hist)
    assert not outer.dcf.monte_carlo_wealth(discounting="fv").equals(original_mc)
    pd.testing.assert_frame_equal(outer.dcf.wealth_index(discounting="fv"), fresh.dcf.wealth_index(discounting="fv"))
    pd.testing.assert_frame_equal(
        outer.dcf.mc.monte_carlo_returns_ts,
        fresh.dcf.mc.monte_carlo_returns_ts,
    )
    pd.testing.assert_frame_equal(
        outer.dcf.monte_carlo_wealth(discounting="fv"),
        fresh.dcf.monte_carlo_wealth(discounting="fv"),
    )


def test_nested_portfolio_rejects_incompatible_member_reload_preserves_state_and_recovers(
    equity_portfolio: ok.Portfolio,
) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], first_date="2020-01", inflation=False, symbol="outer.PF")
    original_ror = outer.ror.copy()
    original_holdings = outer.number_of_securities.copy()
    original_snapshot = outer._member_history_revisions

    member.last_date = "2015-12"
    # hasattr(outer, "inflation_ts") must stay False without masking the missing attribute with a sync error.
    assert not hasattr(outer, "inflation_ts")
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        _ = outer.ror
    with pytest.raises((ValueError, ShortPeriodLengthError)):
        _ = outer.number_of_securities
    assert outer._history_revision == 0
    assert outer._member_history_revisions == original_snapshot
    pd.testing.assert_series_equal(outer._ror, original_ror)

    member.last_date = None
    pd.testing.assert_series_equal(outer.ror, original_ror)
    pd.testing.assert_frame_equal(outer.number_of_securities, original_holdings)
    pd.testing.assert_series_equal(outer.dcf.mc.ror, original_ror)


def test_dependent_finplan_redraws_after_nested_member_first_date_reload(equity_portfolio: ok.Portfolio) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=False, symbol="outer.PF")
    plan = _make_plan(outer)
    original_wealth = plan.monte_carlo_wealth()

    member.first_date = "2010-01"
    fresh_outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=False, symbol="outer.PF")
    fresh_plan = _make_plan(fresh_outer)

    assert not plan.monte_carlo_wealth().equals(original_wealth)
    pd.testing.assert_frame_equal(plan.monte_carlo_wealth(), fresh_plan.monte_carlo_wealth())
    pd.testing.assert_frame_equal(plan.draw_return_paths()[0], fresh_plan.draw_return_paths()[0])
    assert plan.history_window == fresh_plan.history_window
    pd.testing.assert_frame_equal(plan.wealth_index(), fresh_plan.wealth_index())


def test_dependent_finplan_redraws_after_nested_member_currency_reload(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_fx(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=False, symbol="outer.PF")
    plan = _make_plan(outer)
    original_wealth = plan.monte_carlo_wealth()
    original_paths = plan.draw_return_paths()

    member.currency = "EUR"
    fresh_outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=False, symbol="outer.PF")
    fresh_plan = _make_plan(fresh_outer)

    assert not plan.monte_carlo_wealth().equals(original_wealth)
    assert not plan.draw_return_paths()[0].equals(original_paths[0])
    assert plan.history_window == fresh_plan.history_window
    pd.testing.assert_frame_equal(plan.monte_carlo_wealth(), fresh_plan.monte_carlo_wealth())
    pd.testing.assert_frame_equal(plan.draw_return_paths()[0], fresh_plan.draw_return_paths()[0])
    pd.testing.assert_frame_equal(plan.wealth_index(), fresh_plan.wealth_index())


def test_dependent_finplan_rejects_nested_member_end_month_mismatch_and_stale_paths(
    equity_portfolio: ok.Portfolio, bond_portfolio: ok.Portfolio
) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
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


def test_dependent_finplan_rejects_incompatible_nested_member_reload_and_recovers(
    equity_portfolio: ok.Portfolio,
) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], first_date="2020-01", inflation=False, symbol="outer.PF")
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
    pd.testing.assert_frame_equal(plan.monte_carlo_wealth(), original_wealth)


def test_unchanged_member_history_preserves_nested_portfolio_and_plan_caches(
    equity_portfolio: ok.Portfolio, monkeypatch: pytest.MonkeyPatch
) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
    plan = _make_plan(outer)

    ror_before = outer.ror.copy()
    holdings_before = outer.number_of_securities.copy()
    wealth_before = plan.monte_carlo_wealth()
    paths_before = plan.draw_return_paths()
    snapshot_before = outer._member_history_revisions

    def forbid_reload(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Unchanged nested member must not trigger reload")

    def forbid_draw(**kwargs: Any) -> None:
        raise AssertionError("Unchanged nested member must not trigger FinPlan redraw")

    monkeypatch.setattr(outer, "_reload_history", forbid_reload)
    monkeypatch.setattr(mc_module, "generate_returns_ts", forbid_draw)

    pd.testing.assert_series_equal(outer.ror, ror_before)
    pd.testing.assert_frame_equal(outer.number_of_securities, holdings_before)
    assert outer.currencies[member.symbol] == "USD"
    pd.testing.assert_frame_equal(plan.monte_carlo_wealth(), wealth_before)
    pd.testing.assert_frame_equal(plan.draw_return_paths()[0], paths_before[0])
    assert outer._history_revision == 0
    assert outer._member_history_revisions == snapshot_before


def test_asset_list_rejects_stale_calculations_after_date_currency_and_deep_member_reload(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_fx(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    al_date = ok.AssetList([member, "EQ3.US"], inflation=False)
    mid = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="mid.PF")
    al_deep = ok.AssetList([mid, "EQ4.US"], inflation=False)

    assert len(al_date.assets_ror) == 432
    assert len(al_date.assets_close_monthly) == 432

    member.first_date = "2010-01"
    pattern_member = rf"Nested portfolio history changed for {re.escape(member.symbol)}; rebuild AssetList"
    for attr in ("assets_ror", "assets_close_monthly", "price_drawdowns", "currencies"):
        with pytest.raises(ValueError, match=pattern_member):
            _ = getattr(al_date, attr)

    pattern_mid = r"Nested portfolio history changed for mid\.PF; rebuild AssetList"
    with pytest.raises(ValueError, match=pattern_mid):
        _ = al_deep.assets_ror

    # Currency-only reload on a fresh AssetList must also raise explicitly.
    al_ccy = ok.AssetList([member, "EQ3.US"], inflation=False)
    assert len(al_ccy.assets_close_monthly) == 192
    member.currency = "EUR"
    with pytest.raises(ValueError, match=pattern_member):
        _ = al_ccy.assets_close_monthly


def test_efficient_frontiers_reject_stale_cached_points_after_nested_portfolio_reload(
    equity_portfolio: ok.Portfolio,
) -> None:
    member = equity_portfolio
    efs = ok.EfficientFrontierSingle([member, "EQ3.US"], inflation=False, n_points=3)
    ef = ok.EfficientFrontier([member, "EQ3.US"], inflation=False, n_points=3)

    assert not efs.ef_points.empty
    assert not ef.ef_points.empty

    member.first_date = "2010-01"
    with pytest.raises(
        ValueError,
        match=rf"Nested portfolio history changed for {re.escape(member.symbol)}; rebuild EfficientFrontierSingle",
    ):
        _ = efs.ef_points
    with pytest.raises(
        ValueError,
        match=rf"Nested portfolio history changed for {re.escape(member.symbol)}; rebuild EfficientFrontier",
    ):
        _ = ef.ef_points


def test_pickled_nested_frontier_and_portfolio_preserve_revision_snapshot(equity_portfolio: ok.Portfolio) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
    ef = ok.EfficientFrontier([member, "EQ3.US"], inflation=False, n_points=3)

    restored_outer = pickle.loads(pickle.dumps(outer))
    restored_ef = pickle.loads(pickle.dumps(ef))

    pd.testing.assert_series_equal(restored_outer.ror, outer.ror)
    assert restored_outer._history_revision == 0
    assert not restored_ef.ef_points.empty
    pd.testing.assert_frame_equal(restored_ef.assets_ror, ef.assets_ror)


def test_shared_diamond_nested_graph_uses_flat_distinct_member_signature(equity_portfolio: ok.Portfolio) -> None:
    pair = (
        ok.Portfolio([equity_portfolio, "EQ3.US"], inflation=False, symbol="l0a.PF"),
        ok.Portfolio([equity_portfolio, "EQ4.US"], inflation=False, symbol="l0b.PF"),
    )
    for level in range(1, 20):
        pair = (
            ok.Portfolio([pair[0], pair[1]], inflation=False, symbol=f"l{level}a.PF"),
            ok.Portfolio([pair[0], pair[1]], inflation=False, symbol=f"l{level}b.PF"),
        )
    top = ok.Portfolio([pair[0], pair[1]], inflation=False, symbol="top.PF")
    # 20 levels x 2 + 1 inner leaf = 41 distinct nested portfolios (2^20 paths, flat signature).
    assert len(top._member_history_revisions) == 41
    assert top._current_member_revisions() == top._member_history_revisions

    equity_portfolio.first_date = "2010-01"
    assert top._current_member_revisions() != top._member_history_revisions
    assert len(top.ror) == 192


def test_independent_stage_strategies_and_finplan_inferred_rates_refresh_after_member_reload(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_inflation(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")

    stage_ind = ok.IndexationStrategy(outer, frequency="month", amount=-100.0, indexation="inflation")
    vds_strategy = ok.VanguardDynamicSpending(outer, percentage=-0.04, indexation="inflation")
    explicit_ind = ok.IndexationStrategy(outer, frequency="month", amount=-100.0, indexation=0.04)

    plan = ok.FinPlan(
        [ok.FinPlanStage(outer, 1, cashflow_parameters=stage_ind)],
        initial_investment=10_000.0,
        mc_number=3,
        seed=7,
    )
    plan_explicit = ok.FinPlan(
        [ok.FinPlanStage(outer, 1, cashflow_parameters=explicit_ind)],
        initial_investment=10_000.0,
        discount_rate=0.06,
        mc_number=3,
        seed=7,
    )
    original_ind = stage_ind.indexation
    original_vds = vds_strategy.indexation
    original_plan_discount = plan.discount_rate

    member.first_date = "2010-01"
    fresh_outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")
    fresh_ind = ok.IndexationStrategy(fresh_outer, frequency="month", amount=-100.0, indexation="inflation")
    fresh_vds = ok.VanguardDynamicSpending(fresh_outer, percentage=-0.04, indexation="inflation")
    fresh_plan = ok.FinPlan(
        [ok.FinPlanStage(fresh_outer, 1, cashflow_parameters=fresh_ind)],
        initial_investment=10_000.0,
        mc_number=3,
        seed=7,
    )

    assert stage_ind.indexation != pytest.approx(original_ind)
    assert stage_ind.indexation == pytest.approx(fresh_ind.indexation)
    assert vds_strategy.indexation != pytest.approx(original_vds)
    assert vds_strategy.indexation == pytest.approx(fresh_vds.indexation)
    assert plan.discount_rate != pytest.approx(original_plan_discount)
    assert plan.discount_rate == pytest.approx(fresh_plan.discount_rate)
    pd.testing.assert_frame_equal(
        plan.monte_carlo_wealth(discounting="pv"),
        fresh_plan.monte_carlo_wealth(discounting="pv"),
    )
    pd.testing.assert_frame_equal(
        plan.wealth_index(discounting="pv"),
        fresh_plan.wealth_index(discounting="pv"),
    )
    assert explicit_ind.indexation == pytest.approx(0.04)
    assert plan_explicit.discount_rate == pytest.approx(0.06)


def test_inferred_rates_match_fresh_portfolio_when_reload_shortens_window_below_12_months(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_inflation(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")

    member.first_date = "2025-07"
    fresh = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")

    assert len(outer.ror) == 6
    assert outer.dcf.discount_rate == pytest.approx(fresh.dcf.discount_rate)
    assert outer.dcf.discount_rate == pytest.approx(ok.settings.DEFAULT_DISCOUNT_RATE)
    assert pd.isna(outer.dcf.cashflow_parameters.indexation)
    assert pd.isna(fresh.dcf.cashflow_parameters.indexation)


def test_legacy_pre_pr_pickles_migrate_renamed_property_backing_attributes(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_inflation(monkeypatch, _finplan_offline_assets["index"])
    al_infl = ok.AssetList(["EQ1.US", "EQ2.US"], ccy="USD", inflation=True)
    al_no_infl = ok.AssetList(["EQ1.US", "EQ2.US"], ccy="USD", inflation=False)
    pf = ok.Portfolio([equity_portfolio, "EQ3.US"], ccy="USD", inflation=True, symbol="legacy.PF")
    mc = pf.dcf.mc

    def _simulate_legacy_unpickle(obj: Any, renames: tuple[tuple[str, str], ...], drop_keys: tuple[str, ...] = ()) -> Any:
        legacy_state = dict(obj.__dict__)
        for old_name, new_name in renames:
            if new_name in legacy_state:
                legacy_state[old_name] = legacy_state.pop(new_name)
        for key in drop_keys:
            legacy_state.pop(key, None)
        restored = type(obj).__new__(type(obj))
        restored.__setstate__(legacy_state)
        return restored

    list_renames = (
        ("currencies", "_currencies"),
        ("pl", "_pl"),
        ("period_length", "_period_length"),
        ("inflation_ts", "_inflation_ts"),
    )
    restored_al_infl = _simulate_legacy_unpickle(al_infl, list_renames, drop_keys=("_member_history_revisions",))
    assert restored_al_infl.currencies == al_infl.currencies
    assert restored_al_infl.pl == al_infl.pl
    assert restored_al_infl.period_length == al_infl.period_length
    pd.testing.assert_series_equal(restored_al_infl.inflation_ts, al_infl.inflation_ts)

    restored_al_no_infl = _simulate_legacy_unpickle(al_no_infl, list_renames, drop_keys=("_member_history_revisions",))
    assert restored_al_no_infl.currencies == al_no_infl.currencies
    assert restored_al_no_infl.pl == al_no_infl.pl
    assert restored_al_no_infl.period_length == al_no_infl.period_length
    with pytest.raises(AttributeError, match="inflation_ts"):
        _ = restored_al_no_infl.inflation_ts

    restored_mc = _simulate_legacy_unpickle(mc, (("ror", "_ror"),))
    pd.testing.assert_series_equal(restored_mc.ror, mc.ror)
    assert "_inflation_ts" in restored_al_infl.__dict__
    assert "inflation_ts" not in restored_al_infl.__dict__
    # Re-pickling migrated instances round-trips cleanly.
    roundtripped = pickle.loads(pickle.dumps(restored_al_no_infl))
    assert roundtripped.currencies == al_no_infl.currencies
    assert roundtripped.pl == al_no_infl.pl
    assert roundtripped.period_length == al_no_infl.period_length

    # Legacy nested AssetList missing _member_history_revisions must reject stale reads.
    nested_al = ok.AssetList([equity_portfolio, "EQ3.US"], ccy="USD", inflation=False)
    restored_nested_al = _simulate_legacy_unpickle(nested_al, list_renames, drop_keys=("_member_history_revisions",))
    with pytest.raises(ValueError, match="Nested portfolio history changed"):
        _ = restored_nested_al.currencies

    # Legacy nested Portfolio missing _member_history_revisions reloads and tracks future mutations.
    restored_pf = _simulate_legacy_unpickle(pf, list_renames, drop_keys=("_member_history_revisions",))
    equity_portfolio.first_date = "2010-01"
    fresh_pf = ok.Portfolio([equity_portfolio, "EQ3.US"], ccy="USD", inflation=True, symbol="legacy.PF")
    pd.testing.assert_series_equal(restored_pf.ror, fresh_pf.ror)
    assert restored_pf._member_history_revisions == restored_pf._current_member_revisions()


def test_finplan_draw_return_paths_preserved_when_reading_refreshed_discount_rate(
    equity_portfolio: ok.Portfolio,
    _finplan_offline_assets: dict[str, pd.PeriodIndex],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_offline_inflation(monkeypatch, _finplan_offline_assets["index"])
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")
    plan = ok.FinPlan(
        [ok.FinPlanStage(outer, 1)],
        initial_investment=10_000.0,
        mc_number=3,
        seed=None,
    )

    member.first_date = "2010-01"
    drawn = plan.draw_return_paths()
    assert plan._return_paths is not None
    # Reading discount_rate after draw_return_paths must not discard retained paths.
    fresh = ok.Portfolio([member, "EQ3.US"], ccy="USD", inflation=True, symbol="outer.PF")
    assert plan.discount_rate == pytest.approx(ok.FinPlan([ok.FinPlanStage(fresh, 1)], mc_number=3, seed=1).discount_rate)
    assert plan._return_paths is not None
    drawn_again = plan.draw_return_paths()
    for p1, p2 in zip(drawn, drawn_again, strict=True):
        pd.testing.assert_frame_equal(p1, p2)
