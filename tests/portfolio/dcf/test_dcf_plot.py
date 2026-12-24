import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import pytest

import okama as ok
from okama.settings import DEFAULT_DISCOUNT_RATE

# Ensure non-interactive backend for headless test runs
matplotlib.use("Agg")


@pytest.fixture()
def pf_single_monthly(synthetic_env):
    """Single-asset Portfolio with monthly rebalancing and no inflation (mocked data)."""
    return ok.Portfolio(["A.US"], ccy="USD", inflation=False, rebalancing_strategy=ok.Rebalance(period="month"))


def _configure_dcf_for_plot(pf):
    ind = ok.IndexationStrategy(pf)
    ind.initial_investment = 10_000
    ind.frequency = "year"
    ind.amount = -500
    ind.indexation = DEFAULT_DISCOUNT_RATE
    pf.dcf.cashflow_parameters = ind
    pf.dcf.mc.period = 1
    pf.dcf.mc.mc_number = 3
    return pf.dcf


def test_plot_forecast_monte_carlo_returns_axes_backtest(pf_single_monthly):
    dcf = _configure_dcf_for_plot(pf_single_monthly)
    ax = dcf.plot_forecast_monte_carlo(backtest=True, figsize=(4, 3))
    assert ax is not None
    assert ax.figure is not None
    assert len(ax.lines) >= 1
    plt.close("all")


def test_plot_forecast_monte_carlo_returns_axes_no_backtest(pf_single_monthly):
    dcf = _configure_dcf_for_plot(pf_single_monthly)
    ax = dcf.plot_forecast_monte_carlo(backtest=False, figsize=(4, 3))
    assert ax is not None
    assert ax.figure is not None
    assert len(ax.lines) == dcf.mc.mc_number
    plt.close("all")


@pytest.mark.usefixtures("synthetic_env")
@pytest.mark.parametrize(
    ("frequency", "start", "end"),
    [
        ("month", "2020-01", "2020-12"),
        ("month", "2020-05", "2021-02"),
        ("year", "2020-01", "2020-12"),
        ("year", "2020-03", "2021-01"),
        ("quarter", "2020-01", "2020-12"),
        ("half-year", "2020-01", "2021-01"),
    ],
)
def test_backtest_continues_indexed_payments(
    monkeypatch: pytest.MonkeyPatch, frequency: str, start: str, end: str
) -> None:
    def configure(portfolio: ok.Portfolio) -> ok.PortfolioDCF:
        portfolio.dcf.cashflow_parameters = ok.IndexationStrategy(
            portfolio, initial_investment=10_000, frequency=frequency, amount=100, indexation=0.12
        )
        return portfolio.dcf

    reference = configure(ok.Portfolio(["A.US"], first_date=start, inflation=False)).cash_flow_ts(discounting="fv")
    dcf = configure(ok.Portfolio(["A.US"], first_date=start, last_date=end, inflation=False))
    dcf.set_mc_parameters(period=2, mc_number=2, seed=1)
    original = dcf.monte_carlo_wealth
    strategy = dcf.cashflow_parameters
    forecasts = []

    def capture(**kwargs: object) -> pd.DataFrame:
        wealth = original(**kwargs)
        forecasts.append(dcf.monte_carlo_cash_flow(discounting="fv", remove_if_wealth_index_negative=False).iloc[:, 0])
        return wealth

    monkeypatch.setattr(dcf, "monte_carlo_wealth", capture)
    ax = dcf.plot_forecast_monte_carlo(backtest=True)
    plt.close(ax.figure)
    assert dcf.cashflow_parameters is strategy
    assert (strategy.initial_investment, strategy.amount, strategy.frequency, strategy.indexation) == (
        10_000,
        100,
        frequency,
        0.12,
    )
    (forecast,) = forecasts
    if frequency == "month":
        # Monthly forecast labels start at the last historical month.
        forecast.index = forecast.index + 1
        if end == "2020-12":
            assert forecast.iloc[0] == pytest.approx(112.00, abs=0.005)
    expected = reference.loc[pd.Period(end, "M") + 1 :]
    pd.testing.assert_series_equal(forecast.loc[expected.index], expected, check_names=False)
