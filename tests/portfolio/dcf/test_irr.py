import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pytest_mock import MockerFixture

import okama as ok
from okama.portfolios import dcf_calculations
from okama.settings import _MONTHS_PER_YEAR, DEFAULT_DISCOUNT_RATE
from tests.helpers.factories import FakeAsset, FakeCurrencyAsset


def test_irr_core_single_in_single_out_matches_closed_form():
    # -1000 at t0, +1200 at t12 on a monthly grid -> annual IRR is exactly 20%.
    cf = np.zeros(13)
    cf[0] = -1000.0
    cf[12] = 1200.0
    result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=_MONTHS_PER_YEAR)
    assert result[0] == pytest.approx(0.2, abs=1e-9)


def test_irr_core_textbook_per_period_rate():
    # -100, +60, +60 with periods_per_year=1 -> per-period IRR from 100 x^2 - 60 x - 60 = 0.
    cf = np.array([-100.0, 60.0, 60.0])
    result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=1)
    x = (60.0 + np.sqrt(3600.0 + 24000.0)) / 200.0
    assert result[0] == pytest.approx(x - 1.0, abs=1e-9)


def test_irr_core_no_sign_change_returns_nan():
    cf = np.array([-100.0, -50.0, -30.0])
    result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=1)
    assert np.isnan(result[0])


def test_irr_core_vectorized_columns_are_independent():
    # Two columns solved at once; periods_per_year=1 so annual == per-period rate.
    cf = np.array(
        [
            [-1000.0, -1000.0],
            [0.0, 0.0],
            [1200.0, 900.0],
        ]
    )
    result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=1)
    assert result[0] == pytest.approx(np.sqrt(1.2) - 1.0, abs=1e-9)
    assert result[1] == pytest.approx(np.sqrt(0.9) - 1.0, abs=1e-9)


def test_irr_core_depleted_partial_recovery_is_negative():
    # Invested 1000, recovered only 300 over the period, terminal 0 -> finite, negative IRR.
    cf = np.array([-1000.0, 100.0, 100.0, 100.0, 0.0])
    result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=1)
    assert np.isfinite(result[0])
    assert result[0] < 0.0


def test_irr_core_uses_brentq_fallback_when_newton_does_not_converge():
    # A deliberately bad seed + a single Newton step cannot converge, so the column
    # is routed to the brentq fallback, which must still find the textbook root.
    cf = np.array([-100.0, 60.0, 60.0])
    result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=1, guess=1e6, max_iter=1)
    x = (60.0 + np.sqrt(3600.0 + 24000.0)) / 200.0
    assert result[0] == pytest.approx(x - 1.0, abs=1e-9)


def test_irr_core_brentq_fallback_long_column_no_overflow_warning():
    # A ~20-year monthly column forced into the brentq fallback must not leak numpy
    # warnings (brentq evaluates npv near rate=-1 where (1+rate)**(-t) overflows),
    # and must still find the correct root: (1+r)**240 = 2 -> annual = 2**(1/20)-1.
    n = 241
    cf = np.zeros(n)
    cf[0] = -1000.0
    cf[-1] = 2000.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result = dcf_calculations.irr_of_cashflow_matrix(cf, periods_per_year=12, guess=1e6, max_iter=1)
    assert result[0] == pytest.approx(2 ** (1.0 / 20.0) - 1.0, abs=1e-9)


@pytest.fixture()
def pf_no_inflation(synthetic_env):
    """Two-asset portfolio, monthly rebalancing, no inflation (mocked data)."""
    return ok.Portfolio(["A.US", "B.US"], ccy="USD", inflation=False, rebalancing_strategy=ok.Rebalance(period="month"))


def test_irr_equals_cagr_without_intermediate_cashflows(pf_no_inflation):
    # MWRR with a single inflow and single outflow is identically the TWR/CAGR.
    ind = ok.IndexationStrategy(pf_no_inflation)
    ind.initial_investment = 10_000
    ind.frequency = "none"  # no regular cash flow -> only initial_investment and terminal value
    ind.indexation = DEFAULT_DISCOUNT_RATE
    pf_no_inflation.dcf.cashflow_parameters = ind

    expected_cagr = pf_no_inflation.get_cagr().iloc[-1].loc[pf_no_inflation.symbol]
    assert pf_no_inflation.dcf.irr() == pytest.approx(expected_cagr, abs=1e-9)


def test_irr_raises_when_cashflow_parameters_none(pf_no_inflation):
    pf_no_inflation.dcf.cashflow_parameters = None
    with pytest.raises(AttributeError, match=r"'cashflow_parameters' is not defined\."):
        pf_no_inflation.dcf.irr()


def _reference_irr(dcf_obj):
    """Independent, slow reference: rebuild the vector and solve with scipy.brentq."""
    from scipy import optimize

    cash_flow = dcf_obj.cash_flow_ts("fv", remove_if_wealth_index_negative=True)
    terminal = dcf_obj.wealth_index("fv", include_negative_values=False)[dcf_obj.parent.symbol].iloc[-1]
    initial_investment = dcf_obj.cashflow_parameters.initial_investment
    n_months = dcf_obj.parent.ror.shape[0]

    v = np.empty(n_months + 1, dtype=float)
    v[0] = -initial_investment
    v[1:] = -cash_flow.reindex(dcf_obj.parent.ror.index).fillna(0.0).to_numpy()
    v[-1] += terminal

    t = np.arange(n_months + 1, dtype=float)

    def npv(rate):
        return float((v * (1.0 + rate) ** (-t)).sum())

    monthly = optimize.brentq(npv, -1.0 + 1e-9, 1e6, xtol=1e-12, maxiter=200)
    return (1.0 + monthly) ** _MONTHS_PER_YEAR - 1.0


def test_irr_matches_brentq_reference_indexation(pf_no_inflation):
    ind = ok.IndexationStrategy(pf_no_inflation)
    ind.initial_investment = 10_000
    ind.frequency = "year"
    ind.amount = -500
    ind.indexation = DEFAULT_DISCOUNT_RATE
    pf_no_inflation.dcf.cashflow_parameters = ind
    assert pf_no_inflation.dcf.irr() == pytest.approx(_reference_irr(pf_no_inflation.dcf), abs=1e-8)


def test_irr_matches_brentq_reference_percentage(pf_no_inflation):
    pc = ok.PercentageStrategy(pf_no_inflation)
    pc.initial_investment = 50_000
    pc.frequency = "half-year"
    pc.percentage = -0.05
    pf_no_inflation.dcf.cashflow_parameters = pc
    assert pf_no_inflation.dcf.irr() == pytest.approx(_reference_irr(pf_no_inflation.dcf), abs=1e-8)


@pytest.mark.parametrize(
    ("year", "contribution", "terminal", "nominal", "real"),
    [
        (2022, 650_000, 1_911_509.07837, 0.0952585, 0.0035605),
        (2023, 1_750_000, 3_080_530.66326, 0.0861618, -0.0028875),
    ],
)
def test_irr_deflates_each_december_payment_at_its_own_date(
    mocker: MockerFixture, year: int, contribution: int, terminal: float, nominal: float, real: float
) -> None:
    # Monthly okama data retrieved 2026-12-28. The annual quadratic in issue #254 gives the reference rates.
    data = pd.read_csv(Path(__file__).parents[2] / "fixtures" / "irr_rub_2022_2024.csv", index_col="date")
    data.index = pd.PeriodIndex(data.index, freq="M")
    window = data.loc[str(year) : str(year + 1)]
    mocker.patch("okama.common.make_asset_list.asset.Asset", FakeCurrencyAsset)
    mocker.patch("okama.api.data_queries.QueryData.get_macro_ts", return_value=window["RUB.INFL"])
    assets = [FakeAsset(s, window[s], currency="RUB") for s in ("MCFTR.INDX", "RGBITR.INDX")]
    pf = ok.Portfolio(assets, weights=[0.6, 0.4], ccy="RUB", rebalancing_strategy=ok.Rebalance(period="year"))
    pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(
        pf,
        initial_investment=1_000_000,
        time_series_dic={f"{year}-12": contribution},
        time_series_discounted_values=False,
    )
    assert pf.dcf.wealth_index("fv")[pf.symbol].iloc[-1] == pytest.approx(terminal, abs=1e-5)
    assert pf.dcf.irr() == pytest.approx(nominal, abs=1e-6)
    assert pf.dcf.irr(real=True) == pytest.approx(real, abs=1e-6)


@pytest.fixture
def pf_with_inflation(synthetic_env: dict) -> ok.Portfolio:
    return ok.Portfolio(["A.US", "B.US"], inflation=True)


def test_real_irr_matches_real_cagr_without_payments(pf_with_inflation: ok.Portfolio) -> None:
    pf = pf_with_inflation
    pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(pf, initial_investment=1000)
    assert pf.dcf.irr(real=True) == pytest.approx(pf.get_cagr(real=True)[pf.symbol].iloc[-1], abs=1e-9)


def test_real_irr_matches_nominal_with_zero_inflation(pf_with_inflation: ok.Portfolio) -> None:
    pf = pf_with_inflation
    pf.inflation_ts = pf.inflation_ts * 0
    pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(
        pf, initial_investment=1000, time_series_dic={"2020-06": -250}, time_series_discounted_values=False
    )
    assert pf.dcf.irr(real=True) == pytest.approx(pf.dcf.irr(), abs=1e-9)


def test_real_irr_counts_only_funded_withdrawals_until_depletion(pf_with_inflation: ok.Portfolio) -> None:
    pf = pf_with_inflation
    pf._ror = pf.ror * 0
    pf.inflation_ts = pf.inflation_ts * 0
    pf.inflation_ts.loc[["2020-06", "2020-12"]] = 0.25
    pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(
        pf,
        initial_investment=1000,
        time_series_dic={"2020-06": -400, "2020-12": -800, "2021-01": -100},
        time_series_discounted_values=False,
    )
    # Only 600 of the second withdrawal is funded. Real payments of 320 and 384 imply a six-month rate of -20%.
    assert pf.dcf.irr(real=True) == pytest.approx(-0.36, abs=1e-9)


def test_real_irr_is_nan_for_all_zero_flows(pf_with_inflation: ok.Portfolio) -> None:
    pf = pf_with_inflation
    pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(pf, initial_investment=0)
    assert np.isnan(pf.dcf.irr(real=True))


def test_real_irr_requires_inflation(pf_no_inflation: ok.Portfolio) -> None:
    pf_no_inflation.dcf.cashflow_parameters = ok.TimeSeriesStrategy(pf_no_inflation, initial_investment=1000)
    with pytest.raises(ValueError, match="inflation=True"):
        pf_no_inflation.dcf.irr(real=True)


def test_real_irr_rejects_missing_month(pf_with_inflation: ok.Portfolio) -> None:
    pf = pf_with_inflation
    pf.inflation_ts = pf.inflation_ts.drop(pf.ror.index[5])
    pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(pf, initial_investment=1000)
    with pytest.raises(ValueError, match="inflation"):
        pf.dcf.irr(real=True)
