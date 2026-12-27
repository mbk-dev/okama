"""Cash-flow contracts without portfolio history."""

import numpy as np
import pandas as pd
import pytest

import okama as ok
from okama.portfolios import dcf_calculations as calc


_CASES = pytest.mark.parametrize(
    ("strategy_type", "options", "payments", "closing"),
    [
        (ok.IndexationStrategy, {"frequency": "month", "amount": -10, "indexation": 0}, [-10] * 12, 880),
        (ok.IndexationStrategy, {"frequency": "month", "amount": 10, "indexation": 0}, [10] * 12, 1120),
        (
            ok.PercentageStrategy,
            {"frequency": "month", "percentage": -0.12},
            [-10 * 0.99**i for i in range(12)],
            1000 * 0.99**12,
        ),
        (
            ok.TimeSeriesStrategy,
            {"time_series_dic": {"2027-03": 100, "2027-10": -50}},
            [0, 0, 100, 0, 0, 0, 0, 0, 0, -50, 0, 0],
            1050,
        ),
        (
            ok.VanguardDynamicSpending,
            {"percentage": -0.10, "min_max_annual_withdrawals": (20, 60), "indexation": 0},
            [0] * 11 + [-60],
            940,
        ),
        (
            ok.CutWithdrawalsIfDrawdown,
            {"frequency": "month", "amount": -10, "indexation": 0, "crash_threshold_reduction": [(0.20, 0.40)]},
            [-6] * 12,
            678,
        ),
    ],
    ids=["withdraw", "deposit", "percentage", "dated", "annual-cap", "drawdown"],
)


def _paths(strategy: ok.CashFlow) -> pd.DataFrame:
    paths = pd.DataFrame(0.0, index=pd.period_range("2027-01", periods=12, freq="M"), columns=range(2))
    if isinstance(strategy, ok.CutWithdrawalsIfDrawdown):
        paths.iloc[0, 0] = -0.25
    return paths


@_CASES
def test_standalone_strategy_outputs(
    strategy_type: type[ok.CashFlow], options: dict, payments: list[float], closing: float
) -> None:
    strategy = strategy_type(initial_investment=1_000, **options)
    paths = _paths(strategy)
    assert strategy.parent is None
    assert strategy.NAME in repr(strategy)
    wealth, flows = calc.get_monte_carlo_cashflow_outputs(paths, strategy, 0.0)
    assert wealth.shape == (13, 2)
    pd.testing.assert_index_equal(flows.index, paths.index)
    np.testing.assert_allclose(flows.iloc[:, 0], payments)
    assert wealth.iloc[-1, 0] == pytest.approx(closing)
    if isinstance(strategy, ok.CutWithdrawalsIfDrawdown):
        assert (flows.iloc[:, 1] == -10).all()
        assert wealth.iloc[-1, 1] == 880


@pytest.mark.parametrize(
    "strategy_type", [ok.IndexationStrategy, ok.VanguardDynamicSpending, ok.CutWithdrawalsIfDrawdown]
)
def test_offline_indexation(strategy_type: type[ok.IndexationStrategy] | type[ok.VanguardDynamicSpending]) -> None:
    strategy = strategy_type()
    assert strategy.indexation == ok.settings.DEFAULT_DISCOUNT_RATE
    strategy.indexation = 0
    with pytest.raises(ValueError, match="inflation"):
        strategy.indexation = "inflation"
    assert strategy.indexation == 0


def test_attached_dcf_rejects_unowned_strategy(synthetic_env: dict) -> None:
    pf = ok.Portfolio(["A.US"], inflation=False)
    old = pf.dcf.cashflow_parameters
    with pytest.raises(ValueError, match="portfolio"):
        pf.dcf.cashflow_parameters = ok.IndexationStrategy(parent=None)
    assert pf.dcf.cashflow_parameters is old


@pytest.mark.parametrize(
    ("strategy_type", "field", "value"),
    [
        (ok.IndexationStrategy, "amount", -20),
        (ok.PercentageStrategy, "percentage", -0.08),
        (ok.TimeSeriesStrategy, "extra_cashflow_ts", {"2027-06": 200}),
        (ok.VanguardDynamicSpending, "floor_ceiling", (-0.025, 0.05)),
        (ok.CutWithdrawalsIfDrawdown, "crash_threshold_reduction", [(0.25, 0.5)]),
    ],
)
def test_parentless_strategy_is_editable(strategy_type: type[ok.CashFlow], field: str, value: object) -> None:
    strategy = strategy_type()
    setattr(strategy, field, value)
    assert getattr(strategy, field) == value


@_CASES
def test_public_strategy_parity(
    strategy_type: type[ok.CashFlow], options: dict, payments: list[float], closing: float
) -> None:
    strategy = strategy_type(initial_investment=1_000, **options)
    paths = _paths(strategy)
    mc = ok.MonteCarlo(distribution_parameters=(0.0, 0.0), start="2027-01", period=1, mc_number=2)
    mc.monte_carlo_returns_ts.iloc[:, :] = paths.to_numpy()
    dcf = ok.PortfolioDCF(mc=mc, discount_rate=0.0)
    dcf.cashflow_parameters = strategy
    wealth = dcf.monte_carlo_wealth()
    flows = dcf.monte_carlo_cash_flow("fv", remove_if_wealth_index_negative=False)
    expected_wealth, expected_flows = calc.get_monte_carlo_cashflow_outputs(paths, strategy, 0.0)
    pd.testing.assert_frame_equal(wealth, expected_wealth)
    pd.testing.assert_frame_equal(flows, expected_flows)
    np.testing.assert_allclose(flows.iloc[:, 0], payments)
    assert wealth.iloc[-1, 0] == pytest.approx(closing)


@pytest.mark.parametrize(
    ("strategy_type", "options", "message"),
    [
        (ok.VanguardDynamicSpending, {"percentage": 0.10}, "withdrawals"),
        (ok.CutWithdrawalsIfDrawdown, {"amount": 10, "frequency": "month"}, "negative"),
        (ok.CutWithdrawalsIfDrawdown, {"amount": -1_001}, "initial investment"),
        (ok.CutWithdrawalsIfDrawdown, {"crash_threshold_reduction": [(0.2, 1.5)]}, "crash_threshold_reduction"),
        (ok.CutWithdrawalsIfDrawdown, {"crash_threshold_reduction": [(0.0, 0.5)]}, "crash_threshold_reduction"),
        (ok.PercentageStrategy, {"percentage": -1.1}, "100%"),
        (ok.IndexationStrategy, {"frequency": "week"}, "frequency"),
    ],
)
def test_standalone_constructor_enforces_strategy_limits(
    strategy_type: type[ok.CashFlow], options: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        strategy_type(**options)
