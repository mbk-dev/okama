"""Standalone DCF ownership, draw reuse and result freshness."""

from collections.abc import Callable
from operator import attrgetter, methodcaller

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from pytest_mock import MockerFixture
from scipy import stats

import okama as ok
from okama.portfolios import dcf_calculations as calc


@pytest.fixture
def flat_mc() -> ok.MonteCarlo:
    return ok.MonteCarlo(distribution_parameters=(0.0, 0.0), period=1, start="2027-01", mc_number=2)


def _monthly(mc: ok.MonteCarlo, amount: float) -> ok.PortfolioDCF:
    dcf = ok.PortfolioDCF(mc=mc, discount_rate=0)
    dcf.cashflow_parameters = ok.IndexationStrategy(
        initial_investment=1_000, amount=amount, frequency="month", indexation=0
    )
    return dcf


def test_dcf_source_selection(flat_mc: ok.MonteCarlo, synthetic_env: dict) -> None:
    pf = ok.Portfolio(["A.US"], inflation=False)
    with pytest.raises(ValueError, match="mc"):
        ok.PortfolioDCF()
    with pytest.raises(ValueError, match="mc"):
        ok.PortfolioDCF(pf, mc=flat_mc)
    with pytest.raises(TypeError, match="Portfolio"):
        ok.PortfolioDCF(flat_mc)
    with pytest.raises(TypeError, match="MonteCarlo"):
        ok.PortfolioDCF(mc=object())
    with pytest.raises(ValueError, match="standalone"):
        ok.PortfolioDCF(mc=pf.dcf.mc)


def test_standalone_dcf_cannot_supply_portfolio_history(flat_mc: ok.MonteCarlo) -> None:
    with pytest.raises(ValueError, match="portfolio"):
        ok.MonteCarlo(parent=ok.PortfolioDCF(mc=flat_mc))


def test_standalone_default_strategy_has_no_payments(flat_mc: ok.MonteCarlo) -> None:
    dcf = ok.PortfolioDCF(mc=flat_mc)
    assert "norm" in repr(dcf)
    assert dcf.discount_rate == ok.settings.DEFAULT_DISCOUNT_RATE
    assert (dcf.monte_carlo_cash_flow("fv") == 0).all().all()
    assert (dcf.monte_carlo_wealth() == 1_000).all().all()


def test_standalone_rejects_portfolio_strategy(flat_mc: ok.MonteCarlo, synthetic_env: dict) -> None:
    pf = ok.Portfolio(["A.US"], inflation=False)
    dcf = ok.PortfolioDCF(mc=flat_mc)
    previous = dcf.cashflow_parameters
    with pytest.raises(ValueError, match="portfolio"):
        dcf.cashflow_parameters = ok.IndexationStrategy(pf)
    assert dcf.cashflow_parameters is previous


def test_shared_draw_keeps_scenarios_independent(flat_mc: ok.MonteCarlo) -> None:
    a, b = _monthly(flat_mc, -10), _monthly(flat_mc, 10)
    assert a.mc is b.mc is flat_mc
    assert flat_mc.parent is None
    first = flat_mc.monte_carlo_returns_ts
    assert a.monte_carlo_wealth().iloc[-1, 0] == 880
    assert b.monte_carlo_wealth().iloc[-1, 0] == 1120
    assert flat_mc.percentile_distribution_cagr([100]) == {100: 0.0}

    a.cashflow_parameters.amount = -20
    assert a.monte_carlo_wealth().iloc[-1, 0] == 760
    assert b.monte_carlo_wealth().iloc[-1, 0] == 1120
    assert flat_mc.monte_carlo_returns_ts is first
    first.iloc[0, 0] = 0.25
    assert a.monte_carlo_wealth().iloc[-1].tolist() == [1010, 760]
    assert b.monte_carlo_wealth().iloc[-1].tolist() == [1370, 1120]
    assert flat_mc.percentile_distribution_cagr([100])[100] == pytest.approx(0.25)


def test_rate_edit_is_local(flat_mc: ok.MonteCarlo, mocker: MockerFixture) -> None:
    a, b = _monthly(flat_mc, -10), _monthly(flat_mc, 10)
    engine = mocker.spy(calc, "_simulate_paths_mc")
    for dcf in (a, b):
        returned = dcf.monte_carlo_wealth()
        returned.iloc[-1, 0] = -99
        dcf.monte_carlo_cash_flow("pv")
    assert engine.call_count == 2
    assert a.monte_carlo_wealth().iloc[-1, 0] == 880
    a.discount_rate = 0.10
    assert a.monte_carlo_wealth("pv").iloc[-1, 0] == pytest.approx(880 / 1.10)
    assert b.monte_carlo_wealth("pv").iloc[-1, 0] == 1120
    assert engine.call_count == 3


def test_shared_mc_bulk_update_is_atomic() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03), start="2027-01", period=1, mc_number=2)
    a, b = _monthly(mc, -10), _monthly(mc, 10)
    first = mc.monte_carlo_returns_ts
    before = [dcf.monte_carlo_wealth() for dcf in (a, b)]
    with pytest.raises(ValueError, match="parameters"):
        a.set_mc_parameters("norm", (None, 0.03))
    with pytest.raises(ValueError, match="seed"):
        b.set_mc_parameters("t", (4, 0.005, 0.03), period=3, mc_number=5, seed=-1)
    assert mc.monte_carlo_returns_ts is first
    assert (mc.distribution, mc.distribution_parameters, mc.period, mc.mc_number, mc.seed) == (
        "norm",
        (0.005, 0.03),
        1,
        2,
        None,
    )
    for dcf, balances in zip((a, b), before, strict=True):
        pd.testing.assert_frame_equal(dcf.monte_carlo_wealth(), balances)

    a.set_mc_parameters("t", (4, 0.005, 0.03), period=2, mc_number=3, seed=42)
    expected = [dcf.monte_carlo_wealth() for dcf in (a, b)]
    for balances in expected:
        assert balances.shape == (25, 3)
        assert balances.index[0] == pd.Period("2026-12", freq="M")
    draw = mc.monte_carlo_returns_ts
    with pytest.raises(ValueError, match="df"):
        b.set_mc_parameters("t", (2, 0.005, 0.03), period=5)
    assert mc.monte_carlo_returns_ts is draw
    assert (mc.distribution, mc.distribution_parameters, mc.period, mc.mc_number, mc.seed) == (
        "t",
        (4, 0.005, 0.03),
        2,
        3,
        42,
    )
    for dcf, balances in zip((a, b), expected, strict=True):
        pd.testing.assert_frame_equal(dcf.monte_carlo_wealth(), balances)


def test_replacing_strategy_only_refreshes_its_owner(flat_mc: ok.MonteCarlo) -> None:
    first, second = _monthly(flat_mc, -10), _monthly(flat_mc, 10)
    paths = flat_mc.monte_carlo_returns_ts
    assert first.monte_carlo_wealth().iloc[-1, 0] == 880
    original = second.monte_carlo_cash_flow("fv")
    first.cashflow_parameters = ok.TimeSeriesStrategy(initial_investment=1000, time_series_dic={"2027-03": 30})
    flows = first.monte_carlo_cash_flow("fv")
    flows.iloc[2, 0] = -500
    assert first.monte_carlo_cash_flow("fv").iloc[2, 0] == 30
    assert first.monte_carlo_wealth().iloc[-1, 0] == 1030
    pd.testing.assert_frame_equal(original, second.monte_carlo_cash_flow("fv"))
    assert flat_mc.monte_carlo_returns_ts is paths


def test_same_shape_redraw_refreshes_both_consumers(flat_mc: ok.MonteCarlo) -> None:
    first, second = _monthly(flat_mc, -10), _monthly(flat_mc, 10)
    previous = [dcf.monte_carlo_wealth() for dcf in (first, second)]
    assert flat_mc.percentile_distribution_cagr([50])[50] == 0
    flat_mc.distribution_parameters = (0.01, 0.0)
    assert flat_mc.percentile_distribution_cagr([50])[50] == pytest.approx(1.01**12 - 1)
    for dcf, before in zip((first, second), previous, strict=True):
        assert (dcf.monte_carlo_wealth().iloc[-1] > before.iloc[-1]).all()


@pytest.mark.parametrize(("amount", "years"), [(-10, 1.0), (-1_000, 0.1)])
def test_standalone_survival_uses_opening_month(flat_mc: ok.MonteCarlo, amount: int, years: float) -> None:
    dcf = _monthly(flat_mc, amount)
    assert dcf.monte_carlo_survival_period().tolist() == [years, years]


def test_standalone_irr_uses_funded_cashflows(flat_mc: ok.MonteCarlo) -> None:
    dcf = _monthly(flat_mc, -10)
    wealth = dcf.monte_carlo_wealth()
    assert dcf.initial_investment_fv == 1_000
    assert wealth.index[[0, -1]].astype(str).tolist() == ["2026-12", "2027-12"]
    assert (wealth.iloc[-1] == 880).all()
    np.testing.assert_allclose(dcf.monte_carlo_irr(), 0.0, atol=1e-10)


def test_depletion_preserves_raw_and_masked_views(flat_mc: ok.MonteCarlo) -> None:
    dcf = _monthly(flat_mc, -300)
    assert dcf.monte_carlo_wealth().iloc[4, 0] == -200
    assert (dcf.monte_carlo_wealth(include_negative_values=False).iloc[4:] == 0).all().all()
    assert dcf.monte_carlo_cash_flow("fv", remove_if_wealth_index_negative=False).iloc[3, 0] == -300
    assert dcf.monte_carlo_cash_flow("fv").iloc[3, 0] == 0
    np.testing.assert_allclose(dcf.monte_carlo_irr(), 0.0, atol=1e-10)


def test_dated_flows_follow_the_horizon(flat_mc: ok.MonteCarlo) -> None:
    dcf = ok.PortfolioDCF(mc=flat_mc, discount_rate=0)
    strategy = ok.TimeSeriesStrategy(initial_investment=1_000, time_series_dic={"2028-01": 50})
    dcf.cashflow_parameters = strategy
    for period, expected in [(1, 1000), (2, 1050), (1, 1000)]:
        flat_mc.period = period
        assert (dcf.monte_carlo_wealth().iloc[-1] == expected).all()
    assert strategy.time_series_dic == {"2028-01": 50}


@pytest.mark.parametrize(
    "operation",
    [
        methodcaller("wealth_index", "fv"),
        methodcaller("cash_flow_ts", "fv"),
        methodcaller("irr"),
        methodcaller("irr", real=True),
        attrgetter("wealth_index_fv_with_assets"),
        methodcaller("survival_date_hist"),
        methodcaller("survival_period_hist"),
        attrgetter("initial_investment_pv"),
        methodcaller("plot_forecast_monte_carlo", backtest=True),
    ],
)
def test_standalone_dcf_requires_history(
    flat_mc: ok.MonteCarlo, operation: Callable[[ok.PortfolioDCF], object]
) -> None:
    dcf = _monthly(flat_mc, -10)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="histor"):
        operation(dcf)
    assert plt.get_fignums() == before


def test_standalone_forecast_plot_uses_simulated_wealth(flat_mc: ok.MonteCarlo) -> None:
    dcf = _monthly(flat_mc, -10)
    ax = dcf.plot_forecast_monte_carlo(backtest=False)
    try:
        assert len(ax.lines) == flat_mc.mc_number
        assert ax.lines[0].get_ydata()[-1] == 880
    finally:
        plt.close(ax.figure)


def test_standalone_survival_applies_threshold_per_path(flat_mc: ok.MonteCarlo) -> None:
    flat_mc.monte_carlo_returns_ts.iloc[0, 0] = -0.55
    dcf = _monthly(flat_mc, -100)
    assert dcf.monte_carlo_survival_period(threshold=0.4).tolist() == [0.1, 0.5]


@pytest.mark.parametrize(
    ("family", "params"),
    [("norm", (0.005, 0.03)), ("t", (4, 0.005, 0.03)), ("lognorm", (0.03, -1, 1.005))],
)
def test_documented_example_never_loads_history(
    family: str, params: tuple[float, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    def deny(*args: object, **kwargs: object) -> None:
        pytest.fail("Standalone simulations must not load or fit historical data")

    monkeypatch.setattr(ok.Portfolio, "__init__", deny)
    for name in ("get_symbol_info", "get_ror", "get_macro_ts"):
        monkeypatch.setattr(ok.QueryData, name, deny)
    for distribution in (stats.t, stats.lognorm):
        monkeypatch.setattr(distribution, "fit", deny)

    mc = ok.MonteCarlo(
        distribution=family, distribution_parameters=params, start="2027-01", period=1, mc_number=3, seed=42
    )
    returns = mc.monte_carlo_returns_ts
    assert returns.shape == (12, 3)
    np.testing.assert_allclose(
        list(mc.percentile_distribution_cagr([5, 50, 95]).values()),
        (1 + returns).prod().sub(1).quantile([0.05, 0.50, 0.95]),
    )
    spending = ok.PortfolioDCF(mc=mc, discount_rate=0.04)
    spending.cashflow_parameters = ok.IndexationStrategy(
        initial_investment=1_000, frequency="month", amount=-10, indexation=0.02
    )
    saving = ok.PortfolioDCF(mc=mc, discount_rate=0.04)
    saving.cashflow_parameters = ok.PercentageStrategy(initial_investment=1_000, frequency="month", percentage=0.12)
    assert spending.monte_carlo_wealth().shape == saving.monte_carlo_wealth().shape == (13, 3)
    assert spending.monte_carlo_cash_flow("fv").iloc[1, 0] == pytest.approx(-10 * 1.02 ** (1 / 12))
    assert spending.monte_carlo_survival_period().shape == spending.monte_carlo_irr().shape == (3,)
    assert spending.mc.monte_carlo_returns_ts is saving.mc.monte_carlo_returns_ts is returns


def test_standalone_preserves_unbounded_draws(flat_mc: ok.MonteCarlo) -> None:
    flat_mc.monte_carlo_returns_ts.iloc[0, 0] = -1.25
    dcf = ok.PortfolioDCF(mc=flat_mc)
    assert dcf.monte_carlo_wealth().iloc[1, 0] == -250
    assert dcf.monte_carlo_wealth(include_negative_values=False).iloc[1, 0] == 0
    assert flat_mc.percentile_distribution_cagr([0])[0] == -1.25


def test_replacing_mc_refreshes_only_the_recipient(flat_mc: ok.MonteCarlo) -> None:
    a, b = _monthly(flat_mc, 0), _monthly(flat_mc, 10)
    assert a.monte_carlo_wealth().iloc[-1, 0] == 1_000
    before = b.monte_carlo_wealth()
    a.mc = ok.MonteCarlo(distribution_parameters=(0.01, 0.0), period=1, start="2028-01", mc_number=2)
    wealth = a.monte_carlo_wealth()
    np.testing.assert_allclose(wealth.iloc[-1], 1_000 * 1.01**12)
    pd.testing.assert_index_equal(a.monte_carlo_cash_flow("fv").index, a.mc.monte_carlo_returns_ts.index)
    pd.testing.assert_frame_equal(b.monte_carlo_wealth(), before)
    assert b.mc is flat_mc


def test_mc_replacement_cannot_cross_portfolio_boundaries(flat_mc: ok.MonteCarlo, synthetic_env: dict) -> None:
    standalone = ok.PortfolioDCF(mc=flat_mc)
    historical = ok.Portfolio(["A.US"], inflation=False).dcf
    attached = historical.mc
    with pytest.raises(ValueError, match="standalone"):
        standalone.mc = attached
    with pytest.raises(ValueError, match="portfolio"):
        historical.mc = flat_mc
    assert standalone.mc is flat_mc
    assert historical.mc is attached


def test_in_place_schedule_edits_refresh_both_outputs(flat_mc: ok.MonteCarlo) -> None:
    dcf = ok.PortfolioDCF(mc=flat_mc, discount_rate=0)
    strategy = ok.TimeSeriesStrategy(initial_investment=1_000)
    dcf.cashflow_parameters = strategy
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 1_000
    strategy.time_series_dic["2027-03"] = 100
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 1_100
    assert dcf.monte_carlo_cash_flow("fv").iloc[2, 0] == 100
    strategy.time_series.loc["2027-03"] = -50
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 950
    strategy.extra_cashflow_ts.clear()
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 1_000


def test_invalid_drawdown_rule_preserves_payments(flat_mc: ok.MonteCarlo) -> None:
    flat_mc.monte_carlo_returns_ts.iloc[0, 0] = -0.25
    dcf = ok.PortfolioDCF(mc=flat_mc, discount_rate=0)
    strategy = ok.CutWithdrawalsIfDrawdown(
        amount=-10, indexation=0, frequency="month", crash_threshold_reduction=[(0.20, 0.40)]
    )
    dcf.cashflow_parameters = strategy
    before = dcf.monte_carlo_cash_flow("fv")
    assert before.iloc[0].tolist() == [-6, -10]
    with pytest.raises(ValueError, match="crash_threshold_reduction"):
        strategy.crash_threshold_reduction = [(0.20, 1.50)]
    assert strategy.crash_threshold_reduction == [(0.20, 0.40)]
    pd.testing.assert_frame_equal(dcf.monte_carlo_cash_flow("fv"), before)


def test_in_place_drawdown_rule_edits_refresh_payments(flat_mc: ok.MonteCarlo) -> None:
    flat_mc.monte_carlo_returns_ts.iloc[0, 0] = -0.25
    dcf = ok.PortfolioDCF(mc=flat_mc, discount_rate=0)
    strategy = ok.CutWithdrawalsIfDrawdown(amount=-10, indexation=0, frequency="month")
    dcf.cashflow_parameters = strategy
    assert dcf.monte_carlo_cash_flow("fv").iloc[0].tolist() == [-6, -10]
    strategy.crash_threshold_reduction[0] = (0.20, 0.50)
    assert dcf.monte_carlo_cash_flow("fv").iloc[0].tolist() == [-5, -10]


@pytest.mark.parametrize("in_place", [False, True], ids=["replace", "in-place"])
def test_invalid_payment_date_preserves_the_last_valid_schedule(flat_mc: ok.MonteCarlo, in_place: bool) -> None:
    dcf = ok.PortfolioDCF(mc=flat_mc, discount_rate=0)
    strategy = ok.TimeSeriesStrategy(initial_investment=1_000, time_series_dic={"2027-03": 100})
    dcf.cashflow_parameters = strategy
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 1_100
    if in_place:
        strategy.time_series_dic["2027-13"] = -500
        with pytest.raises(ValueError):
            dcf.monte_carlo_cash_flow("fv")
    else:
        with pytest.raises(ValueError):
            strategy.time_series_dic = {"2027-04": 200, "2027-13": -500}
    assert strategy.time_series_dic == {"2027-03": 100}
    assert dcf.monte_carlo_cash_flow("fv").iloc[2, 0] == 100
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 1_100
    strategy.time_series_dic["2027-03"] = 50
    assert dcf.monte_carlo_wealth().iloc[-1, 0] == 1_050


def test_invalid_in_place_drawdown_rule_preserves_valid_schedule(flat_mc: ok.MonteCarlo) -> None:
    flat_mc.monte_carlo_returns_ts.iloc[0, 0] = -0.25
    dcf = ok.PortfolioDCF(mc=flat_mc, discount_rate=0)
    strategy = ok.CutWithdrawalsIfDrawdown(amount=-10, indexation=0, frequency="month")
    dcf.cashflow_parameters = strategy
    previous = dcf.monte_carlo_cash_flow("fv")
    strategy.crash_threshold_reduction.append((0.2, 1.5))
    with pytest.raises(ValueError, match="crash_threshold_reduction"):
        dcf.monte_carlo_wealth()
    assert strategy.crash_threshold_reduction == [(0.20, 0.40), (0.50, 1)]
    pd.testing.assert_frame_equal(dcf.monte_carlo_cash_flow("fv"), previous)
