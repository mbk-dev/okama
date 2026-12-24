"""Regression tests for indexed payments when a Monte Carlo forecast continues a backtest (#238)."""

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import okama as ok
from tests.helpers.factories import FakeAsset, FakeCurrencyAsset

# Ensure non-interactive backend for headless test runs
matplotlib.use("Agg")

AMOUNT = 100.0
INDEXATION = 0.12
MONTHS_PER_PERIOD = {"quarter": 3, "half-year": 6, "year": 12}


@pytest.fixture()
def long_history_env(mocker):
    """One synthetic asset with monthly returns from 2017-01 to 2025-12 (offline)."""
    rng = np.random.default_rng(238)
    idx = pd.period_range("2017-01", "2025-12", freq="M")
    ror = pd.Series(rng.normal(0.005, 0.03, size=len(idx)), index=idx, name="A.US")
    fake_assets = {"A.US": FakeAsset("A.US", ror, currency="USD", name="Asset A")}
    mocker.patch(
        "okama.common.make_asset_list.ListMaker._get_asset_obj_dict",
        side_effect=lambda symbols, first_date=None, last_date=None: {
            s: fake_assets[s] for s in symbols if isinstance(s, str) and s in fake_assets
        },
    )
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=FakeCurrencyAsset)


def _make_dcf(frequency: str, first_date: str, last_date: str, indexation: float = INDEXATION, amount: float = AMOUNT):
    pf = ok.Portfolio(["A.US"], first_date=first_date, last_date=last_date, inflation=False)
    # A large initial investment keeps the portfolio away from depletion, so no payment is cut to zero.
    strategy = ok.IndexationStrategy(
        pf, initial_investment=10_000_000, frequency=frequency, amount=amount, indexation=indexation
    )
    pf.dcf.cashflow_parameters = strategy
    pf.dcf.set_mc_parameters(distribution="norm", period=3, mc_number=2, seed=1)
    return pf.dcf


def _plot_and_capture(dcf) -> dict:
    """Plot the forecast with the backtest and record the strategy state seen by the forecast."""
    original = dcf.monte_carlo_wealth
    captured: dict = {}

    def capture(**kwargs):
        captured["amount"] = dcf.cashflow_parameters.amount
        captured["cash_flow"] = dcf.monte_carlo_cash_flow(discounting="fv", remove_if_wealth_index_negative=False).iloc[
            :, 0
        ]
        return original(**kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dcf, "monte_carlo_wealth", capture)
        dcf.plot_forecast_monte_carlo(backtest=True)
    plt.close("all")
    return captured


def _uninterrupted_cash_flow(frequency: str, first_date: str, indexation: float, amount: float) -> pd.Series:
    dcf = _make_dcf(frequency, first_date, "2024-12", indexation=indexation, amount=amount)
    return dcf.cash_flow_ts(discounting="fv", remove_if_wealth_index_negative=False)


def _assert_same_payments(actual, expected) -> None:
    actual = np.asarray(actual, dtype=float)
    assert actual.size > 0
    np.testing.assert_allclose(actual, np.asarray(expected, dtype=float), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    ("first_date", "last_date", "indexation", "amount"),
    [
        ("2018-01", "2018-12", 0.12, 100.0),
        ("2018-01", "2019-06", 0.12, 100.0),
        ("2018-01", "2018-03", 0.12, 100.0),
        ("2018-05", "2019-02", 0.12, 100.0),
        ("2018-01", "2018-12", -0.05, 100.0),
        ("2018-01", "2018-12", 0.12, -100.0),
    ],
)
def test_monthly_forecast_payments_continue_uninterrupted_schedule(
    long_history_env, first_date, last_date, indexation, amount
):
    dcf = _make_dcf("month", first_date, last_date, indexation=indexation, amount=amount)
    forecast = _plot_and_capture(dcf)["cash_flow"]
    # Forecast rows are labeled one month before the payment month, so shift them forward.
    forecast = pd.Series(forecast.to_numpy(), index=forecast.index + 1)
    uninterrupted = _uninterrupted_cash_flow("month", first_date, indexation, amount)
    months = forecast.index[forecast.index <= uninterrupted.index[-1]]
    # The first forecast payment is the month after the backtest, and later payments stay on the schedule.
    assert months[0] == pd.Period(last_date, "M") + 1
    _assert_same_payments(forecast.loc[months], uninterrupted.loc[months])


@pytest.mark.parametrize(
    ("frequency", "first_date", "last_date", "indexation", "amount"),
    [
        ("year", "2018-01", "2020-01", 0.12, 100.0),
        ("year", "2018-01", "2019-01", 0.12, 100.0),
        ("year", "2018-01", "2020-12", 0.12, 100.0),
        ("year", "2018-03", "2020-12", 0.12, 100.0),
        ("year", "2018-01", "2020-06", 0.12, 100.0),
        ("year", "2018-01", "2020-01", 0.12, -100.0),
        ("year", "2018-01", "2020-12", -0.05, 100.0),
        ("quarter", "2019-01", "2020-12", 0.12, 100.0),
        ("quarter", "2019-01", "2020-01", 0.12, 100.0),
        ("quarter", "2019-05", "2020-08", 0.12, 100.0),
        ("half-year", "2019-01", "2020-01", 0.12, 100.0),
        ("half-year", "2019-01", "2020-09", 0.12, 100.0),
    ],
)
def test_periodic_forecast_payments_continue_uninterrupted_schedule(
    long_history_env, frequency, first_date, last_date, indexation, amount
):
    dcf = _make_dcf(frequency, first_date, last_date, indexation=indexation, amount=amount)
    forecast = _plot_and_capture(dcf)["cash_flow"]
    uninterrupted = _uninterrupted_cash_flow(frequency, first_date, indexation, amount)
    last_month = pd.Period(last_date, "M")
    # Skip the final forecast row, which can be a partial period at the end of the forecast horizon.
    months = [m for m in forecast.index[:-1] if m > last_month and m <= uninterrupted.index[-1]]
    # If the backtest ends inside a calendar period, the first forecast period runs from last_date to the
    # end of that period and is prorated, so start the comparison after that period end.
    months_per_period = MONTHS_PER_PERIOD[frequency]
    position_in_period = last_month.month % months_per_period
    if position_in_period != 0:
        period_end = last_month + (months_per_period - position_in_period)
        months = [m for m in months if m > period_end]
    payments = forecast.loc[months]
    payments = payments[payments != 0]
    _assert_same_payments(payments, uninterrupted.loc[payments.index])


def test_annual_december_ending_backtest_pays_next_schedule_amount_next_december(long_history_env):
    dcf = _make_dcf("year", "2018-01", "2020-12")
    forecast = _plot_and_capture(dcf)["cash_flow"]
    assert forecast.loc[pd.Period("2021-12", "M")] == pytest.approx(AMOUNT * (1 + INDEXATION) ** 3, rel=1e-9)


def test_annual_january_ending_backtest_pays_schedule_amounts_each_december(long_history_env):
    dcf = _make_dcf("year", "2018-01", "2020-01")
    forecast = _plot_and_capture(dcf)["cash_flow"]
    assert forecast.loc[pd.Period("2020-12", "M")] == pytest.approx(AMOUNT * (1 + INDEXATION) ** 2, rel=1e-9)
    assert forecast.loc[pd.Period("2021-12", "M")] == pytest.approx(AMOUNT * (1 + INDEXATION) ** 3, rel=1e-9)


def test_half_year_december_ending_backtest_keeps_indexed_amounts_in_sequence(long_history_env):
    """Half-year forecast periods that start in December end in March and September, not June and December.

    The payment months move, but each full forecast payment should carry the next indexed amount of the
    uninterrupted schedule.
    """
    dcf = _make_dcf("half-year", "2019-01", "2020-12")
    forecast = _plot_and_capture(dcf)["cash_flow"]
    uninterrupted = _uninterrupted_cash_flow("half-year", "2019-01", INDEXATION, AMOUNT)
    last_month = pd.Period("2020-12", "M")
    full_forecast = [float(v) for m, v in forecast.iloc[:-1].items() if m > last_month and v != 0]
    # The first forecast group runs from December to March and is prorated.
    full_forecast = full_forecast[1:]
    expected = [float(v) for m, v in uninterrupted.items() if m > last_month and v != 0][: len(full_forecast)]
    assert len(full_forecast) >= 3
    _assert_same_payments(full_forecast, expected)


def test_forecast_amount_unchanged_when_frequency_is_none(long_history_env):
    dcf = _make_dcf("none", "2018-01", "2018-12")
    captured = _plot_and_capture(dcf)
    assert captured["amount"] == AMOUNT


@pytest.mark.parametrize("frequency", ["month", "year"])
def test_strategy_is_unchanged_after_plot_with_backtest(long_history_env, frequency):
    dcf = _make_dcf(frequency, "2018-01", "2020-12")
    strategy = dcf.cashflow_parameters
    _plot_and_capture(dcf)
    assert dcf.cashflow_parameters is strategy
    assert strategy.amount == AMOUNT
    assert strategy.initial_investment == 10_000_000
