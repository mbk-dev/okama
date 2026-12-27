"""Standalone DCF ownership, draw reuse and result freshness."""

import pandas as pd
import pytest
from pytest_mock import MockerFixture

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
