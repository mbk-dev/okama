from __future__ import annotations  # noqa: I001

import copy
import logging
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from scipy import optimize

import okama.portfolios.core as core
import okama.portfolios.mc as mc_module
import okama.portfolios.cashflow_strategies as cf
import okama.portfolios.dcf_calculations as dcf_calculations
from okama import settings
from okama.common import validators
from okama.common.error import UndefinedIndexationError
from okama.common.helpers import helpers
from okama.common.solver import Result

logger = logging.getLogger(__name__)


class _SolverConverged(Exception):
    """Internal signal: error_rel dropped below tolerance_rel during the root search."""


class _SolverBudgetExhausted(Exception):
    """Internal signal: the root search spent all iter_max objective evaluations."""


# Constants for cashflow strategy types
class CashflowStrategyType:
    """Constants for cashflow strategy types."""

    FIXED_AMOUNT = "fixed_amount"
    FIXED_PERCENTAGE = "fixed_percentage"


# Constants for withdrawal goals
class WithdrawalGoal:
    """Constants for withdrawal goals."""

    MAINTAIN_BALANCE_PV = "maintain_balance_pv"
    MAINTAIN_BALANCE_FV = "maintain_balance_fv"
    SURVIVAL_PERIOD = "survival_period"


class PortfolioDCF:
    """
    Calculate cash flows for a portfolio or a standalone Monte Carlo simulation.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Source of historical returns and an attached simulation via ``portfolio.dcf``.
        Supply exactly one of ``parent`` and ``mc``.
    discount_rate : float or None, default None
        Annual effective rate for present values. Defaults to historical inflation
        CAGR when available, otherwise ``settings.DEFAULT_DISCOUNT_RATE``.
    mc : MonteCarlo or None, default None
        Standalone simulation. Multiple DCFs can share its return paths while
        keeping their own strategies, rates and results.

    Examples
    --------
    >>> mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03), period=1, mc_number=3)
    >>> forecast = ok.PortfolioDCF(mc=mc, discount_rate=0.04)
    >>> forecast.monte_carlo_wealth().shape
    (13, 3)
    """

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        discount_rate: float | None = None,
        *,
        mc: mc_module.MonteCarlo | None = None,
    ) -> None:
        if (parent is None) == (mc is None):
            raise ValueError("Provide exactly one of parent or mc.")
        if parent is not None and not isinstance(parent, core.Portfolio):
            raise TypeError("parent must be a Portfolio. Pass a standalone MonteCarlo as mc=mc.")
        self.parent = parent
        self.discount_rate = discount_rate
        self._wealth_index_fv = pd.DataFrame(dtype=float)
        self._monte_carlo_wealth_fv = pd.DataFrame(dtype=float)
        self._monte_carlo_cash_flow_fv = pd.DataFrame(dtype=float)
        self._cash_flow_fv = pd.Series(dtype=float, name="cash_flow_fv")
        self._historical_payments: pd.Series | None = None
        self._mc_results_state: tuple | None = None
        self.mc = mc if mc is not None else mc_module.MonteCarlo(self)
        self._cashflow_parameters: cf.CashFlow | None = cf.IndexationStrategy(parent=parent)

    @property
    def mc(self) -> mc_module.MonteCarlo:
        """Simulation for this DCF. Replacing a standalone source affects only this scenario."""
        return self._mc

    @mc.setter
    def mc(self, value: mc_module.MonteCarlo) -> None:
        if not isinstance(value, mc_module.MonteCarlo):
            raise TypeError("mc must be a MonteCarlo instance.")
        if self.parent is None and value.parent is not None:
            raise ValueError("mc must be a standalone MonteCarlo without a portfolio.")
        if self.parent is not None and value.parent is not self:
            raise ValueError("A portfolio DCF requires its own MonteCarlo instance.")
        self._mc = value
        # Two simulations can have the same revision but different paths.
        self._mc_results_state = None

    def __repr__(self) -> str:
        dic = {
            "Portfolio symbol": getattr(self.parent, "symbol", "standalone"),
            "Monte Carlo distribution": self.mc.distribution,
            "Monte Carlo period": self.mc.period,
            "Cash flow strategy": self.cashflow_parameters.NAME if hasattr(self.cashflow_parameters, "NAME") else None,
            "discount_rate": self.discount_rate,
        }
        return repr(pd.Series(dic))

    @property
    def discount_rate(self) -> float:
        """Annual effective discount rate for this DCF."""
        if self.parent is not None:
            self._require_portfolio()
        return self._discount_rate

    @discount_rate.setter
    def discount_rate(self, discount_rate: float | None) -> None:
        self._wealth_index_fv = pd.DataFrame()
        self._cash_flow_fv = pd.DataFrame()
        self._monte_carlo_wealth_fv = pd.DataFrame()
        self._monte_carlo_cash_flow_fv = pd.DataFrame()
        if discount_rate is None and hasattr(self.parent, "inflation"):
            self._discount_rate = helpers.Frame.get_cagr(self.parent.inflation_ts)
            if self._discount_rate is None:
                self._discount_rate = settings.DEFAULT_DISCOUNT_RATE
        elif discount_rate is None:
            self._discount_rate = settings.DEFAULT_DISCOUNT_RATE
        else:
            validators.validate_real("discount rate", discount_rate)
            self._discount_rate = discount_rate
        self._discount_rate_input = discount_rate
        if self.parent is not None:
            self._history_revision = self.parent._history_revision

    @property
    def cashflow_parameters(self) -> cf.CashFlow | None:
        """Cash-flow strategy for this DCF. Assign None to clear the strategy."""
        return self._cashflow_parameters

    @cashflow_parameters.setter
    def cashflow_parameters(self, cashflow_parameters: cf.CashFlow | None) -> None:
        if cashflow_parameters is not None:
            if not isinstance(cashflow_parameters, cf.CashFlow):
                raise TypeError("cashflow_parameters must be a CashFlow instance or None")
            if (self.parent is None) != (cashflow_parameters.parent is None):
                raise ValueError("The strategy and DCF must both use a portfolio or both be standalone.")
            cashflow_parameters._clear_cf_cache()
        self._cashflow_parameters = cashflow_parameters
        self._mc_results_state = None

    def set_mc_parameters(
        self,
        distribution: str = "norm",
        distribution_parameters: tuple | None = None,
        period: int = 1,
        mc_number: int = 100,
        seed: int | None = None,
        *,
        annual: bool = False,
    ) -> None:
        """
        Set the distribution, horizon and seed for the simulation.

        A standalone update replaces the complete model for every DCF sharing
        this simulation. It preserves the start month. With a portfolio, missing
        distribution parameters are fitted to history.

        Parameters
        ----------
        distribution : {'norm', 'lognorm', 't'}, default 'norm'
            Monthly return distribution.
        distribution_parameters : tuple or None, default None
            Monthly parameters by default, as described in `MonteCarlo`.
        period : int, default 1
            Forecast horizon in years.
        mc_number : int, default 100
            Number of paths.
        seed : int or None, default None
            Random seed for reproducible draws.
        annual : bool, default False
            Supply complete annual simple return moments as (mean, risk)
            for norm and lognorm or (df, mean, risk) for t. As in
            `MonteCarlo`, risk is the standard deviation. The model stores
            monthly parameters and continues to simulate monthly returns.

        Examples
        --------
        >>> pf = ok.Portfolio(first_date="2015-01", last_date="2024-10")
        >>> pf.dcf.set_mc_parameters(distribution="t", distribution_parameters=(3, None, None))
        """
        distribution_parameters = mc_module._monthly_parameters(distribution, distribution_parameters, annual)
        if self.parent is None:
            self.mc._set_standalone_parameters(distribution, distribution_parameters, period, mc_number, seed)
            return
        self.mc.distribution = distribution
        self.mc.distribution_parameters = distribution_parameters
        self.mc.period = period
        self.mc.mc_number = mc_number
        self.mc.seed = seed

    def _refresh_historical_schedules(self) -> None:
        """Invalidate both cached outputs when a payment changes in place."""
        strategy = self.cashflow_parameters
        if strategy is None:
            raise AttributeError("'cashflow_parameters' is not defined.")
        # The drawdown rule setter clears caches when the rules change.
        strategy._refresh_schedules()
        payments = strategy.time_series
        if self._historical_payments is None or not payments.equals(self._historical_payments):
            self._wealth_index_fv = pd.DataFrame(dtype=float)
            self._cash_flow_fv = pd.Series(dtype=float, name="cash_flow_fv")
            self._historical_payments = payments.copy()

    def _require_portfolio(self) -> core.Portfolio:
        if self.parent is None:
            raise ValueError("This operation requires a portfolio with historical data.")
        self.parent._sync_member_history()
        if self is not self.parent.dcf and getattr(self, "_history_revision", None) != self.parent._history_revision:
            if hasattr(self.cashflow_parameters, "_indexation_input"):
                self.cashflow_parameters._current_indexation()
            self.discount_rate = self._discount_rate_input
        return self.parent

    def wealth_index(
        self, discounting: Literal["fv", "pv"], include_negative_values: bool = False
    ) -> pd.Series | pd.DataFrame:
        """
        Calculate wealth index time series for the portfolio with cash flow (contributions and withdrawals)
        using historical rate of returns.

        Wealth index (Cumulative Wealth Index) is a time series that presents the value of portfolio over
        historical time period considering cash flows.

        Accumulated inflation time series is added if `inflation=True` in the Portfolio.

        If there is no cash flow, Wealth index is obtained from the accumulated return multiplied
        by the initial investments. That is: initial_investment * (Accumulated_Return + 1)

        Parameters
        ----------
        discounting : {'fv', 'pv'}
            Type of discounting to apply:
            - 'fv': Future Values - nominal values without discounting
            - 'pv': Present Values - values discounted to present using the discount rate
        include_negative_values : bool, default False
            Whether to include negative wealth index values in the result.
            If False, negative values are replaced with zeros.

        Returns
        -------
        pd.DataFrame
            Time series of wealth index values for portfolio and accumulated inflation (if applicable).

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(["VOO.US", "GLD.US"], weights=[0.8, 0.2])
        >>> ind = ok.IndexationStrategy(pf)  # Set Cash Flow Strategy parameters
        >>> ind.initial_investment = 100  # initial investments value
        >>> ind.frequency = "year"  # withdrawals frequency
        >>> ind.amount = -6  # initial withdrawals amount
        >>> ind.indexation = "inflation"  # the indexation is equal to inflation
        >>> pf.dcf.cashflow_parameters = ind  # assign the strategy to Portfolio
        >>> pf.dcf.wealth_index(discounting="fv", include_negative_values=False).plot()
        >>> plt.show()
        """
        portfolio = self._require_portfolio()
        self._refresh_historical_schedules()
        if self._wealth_index_fv.empty:
            df = portfolio._add_inflation()
            infl_symbol = getattr(portfolio, "inflation", None)
            df = dcf_calculations.get_wealth_indexes_fv_with_cashflow(
                ror=df,
                portfolio_symbol=portfolio.symbol,
                inflation_symbol=infl_symbol,
                cashflow_parameters=self.cashflow_parameters,
                task="backtest",
            )
            self._wealth_index_fv = portfolio._make_df_if_series(df)
        wealth_index_fv = self._wealth_index_fv.copy()
        if not include_negative_values:
            wealth_index_fv_s = dcf_calculations.remove_negative_values(self._wealth_index_fv[portfolio.name])
            wealth_index_fv[portfolio.name] = wealth_index_fv_s.fillna(0)
        if discounting.lower() == "fv":
            return wealth_index_fv
        elif discounting.lower() == "pv":
            return dcf_calculations.discount_monthly_cash_flow(wealth_index_fv, self.discount_rate, reverse=False)
        else:
            raise ValueError("'discounting' must be either 'fv' or 'pv'")

    def cash_flow_ts(self, discounting: Literal["fv", "pv"], remove_if_wealth_index_negative: bool = True) -> pd.Series:
        """
        Cash flow Future Values (FV) or Present Values (PV) time series for the portfolio.

        The cash flow time series presents the values of contributions and withdrawals over
        historical time period.

        Parameters
        ----------
        discounting : {'fv', 'pv'}
            Type of discounting to apply:
            - 'fv': Future Values - nominal values without discounting
            - 'pv': Present Values - values discounted to present using the discount rate
        remove_if_wealth_index_negative : bool, default True
            If True, cash flow values are replaced with 0 when wealth index is negative (or zero).

        Returns
        -------
        pd.Series
            Time series of cash flow values for portfolio.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(["VOO.US", "GLD.US"], weights=[0.8, 0.2])
        >>> ind = ok.IndexationStrategy(pf)  # Set Cash Flow Strategy parameters
        >>> ind.initial_investment = 100  # initial investments value
        >>> ind.frequency = "year"  # withdrawals frequency
        >>> ind.amount = -0.5 * 12  # initial withdrawals amount
        >>> ind.indexation = "inflation"  # the indexation is equal to inflation
        >>> pf.dcf.cashflow_parameters = ind  # assign the strategy to Portfolio
        >>> pf.dcf.cash_flow_ts(discounting="fv", remove_if_wealth_index_negative=True).plot()
        >>> plt.show()
        """
        portfolio = self._require_portfolio()
        self._refresh_historical_schedules()
        if self._cash_flow_fv.empty:
            self._cash_flow_fv = dcf_calculations.get_cash_flow_fv(
                ror=portfolio.ror,
                portfolio_symbol=portfolio.symbol,
                cashflow_parameters=self.cashflow_parameters,
                task="backtest",
            )
        cash_flow_fv = self._cash_flow_fv.copy()
        if remove_if_wealth_index_negative:
            wealth_index = self.wealth_index(discounting="fv", include_negative_values=False)
            condition = wealth_index[portfolio.name] == 0
            cash_flow_fv[condition] = 0
        if discounting.lower() == "fv":
            return cash_flow_fv
        elif discounting.lower() == "pv":
            return dcf_calculations.discount_monthly_cash_flow(cash_flow_fv, self.discount_rate, reverse=False)
        else:
            raise ValueError("'discounting' must be either 'fv' or 'pv'")

    def irr(self, real: bool = False) -> float:
        """
        Calculate the annualized money-weighted return over the full historical period.

        The initial outflow precedes the first month. At month-end, contributions are outflows
        and funded withdrawals are inflows. Payments stop at depletion. Any remaining balance
        is liquidated at the last month-end.

        Parameters
        ----------
        real : bool, default False
            For real IRR, divide each month-end flow, including liquidation, by cumulative price
            growth through that month using ``Portfolio.inflation_ts`` in the portfolio currency.
            Missing monthly inflation raises ValueError. The default returns nominal IRR.

        Returns
        -------
        float
            Effective annual rate ``(1 + monthly_irr) ** 12 - 1``, or NaN without a sign change.
            Over at least 12 months with no intermediate payments and positive terminal wealth, IRR
            equals CAGR. With multiple sign changes, the root can depend on the solver seed.

        Examples
        --------
        Prices rose about 11.92% by the December 2022 contribution and 20.22% by liquidation.

        >>> pf = ok.Portfolio(["MCFTR.INDX", "RGBITR.INDX"], weights=[0.6, 0.4], ccy="RUB",
        ...                   first_date="2022-01", last_date="2023-12", rebalancing_strategy=ok.Rebalance(period="year"))
        >>> pf.dcf.cashflow_parameters = ok.TimeSeriesStrategy(
        ...     pf, initial_investment=1_000_000, time_series_dic={"2022-12": 650_000}, time_series_discounted_values=False)
        >>> pf.dcf.irr(), pf.dcf.irr(real=True)  # about 9.53% nominal and 0.36% real
        """
        portfolio = self._require_portfolio()
        if self.cashflow_parameters is None:
            raise AttributeError("'cashflow_parameters' is not defined.")

        price_index = None
        if real:
            if not hasattr(portfolio, "inflation_ts"):
                raise ValueError("Real IRR is not defined. Set inflation=True in Portfolio to calculate it.")
            inflation = portfolio.inflation_ts.reindex(portfolio.ror.index).to_numpy()
            if not np.isfinite(inflation).all() or np.any(inflation <= -1):
                raise ValueError("Real IRR requires valid inflation data for every portfolio month.")
            price_index = (1 + inflation).cumprod()

        cash_flow = self.cash_flow_ts(discounting="fv", remove_if_wealth_index_negative=False)
        cash_flow = cash_flow.reindex(portfolio.ror.index).fillna(0.0).to_frame(portfolio.symbol)
        wealth = self.wealth_index(discounting="fv", include_negative_values=True)
        initial = self.cashflow_parameters.initial_investment
        return float(dcf_calculations.irr_from_wealth(wealth, cash_flow, initial, price_index)[0])

    @property
    def wealth_index_fv_with_assets(self) -> pd.DataFrame:
        """
        Wealth index Future Values (FV) time series for the portfolio and all assets considering cash flow (contributions and
        withdrawals).

        Wealth index (Cumulative Wealth Index) is a time series that presents the value of portfolio over
        historical time period. Accumulated inflation time series is added if `inflation=True` in the Portfolio.

        If there is no cash flow, Wealth index is obtained from the accumulated return multiplied
        by the initial investments. That is: initial_investment * (Accumulated_Return + 1)

        Returns
        -------
        DataFrame
            Time series of wealth index values for portfolio, each asset and accumulated inflation.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(["VOO.US", "GLD.US"], weights=[0.8, 0.2])
        >>> ind = ok.IndexationStrategy(pf)  # Set Cash Flow Strategy parameters
        >>> ind.initial_investment = 100  # initial investments value
        >>> ind.frequency = "year"  # withdrawals frequency
        >>> ind.amount = -0.5 * 12  # initial withdrawals amount
        >>> ind.indexation = "inflation"  # the indexation is equal to inflation
        >>> pf.dcf.cashflow_parameters = ind  # assign the strategy to Portfolio
        >>> pf.dcf.wealth_index_fv_with_assets.plot()
        >>> plt.show()
        """
        portfolio = self._require_portfolio()
        self._refresh_historical_schedules()
        ls = [portfolio.ror, portfolio.assets_ror]
        ror_df = pd.concat(ls, axis=1, join="inner")
        wealth_df = dcf_calculations.get_historical_wealth_with_assets(
            ror_df, self.cashflow_parameters, self.discount_rate
        )
        if wealth_df is None:
            wealth_df = ror_df.apply(
                dcf_calculations.get_wealth_indexes_fv_with_cashflow,
                axis=0,
                args=(None, None, self.cashflow_parameters, "backtest"),
            )
        if hasattr(portfolio, "inflation"):
            inflation_wi = helpers.Frame.get_wealth_indexes(
                ror=portfolio.inflation_ts, initial_amount=self.cashflow_parameters.initial_investment
            )
            wealth_df = pd.concat([wealth_df, inflation_wi], axis=1, join="inner")
        return wealth_df

    def survival_period_hist(self, threshold: float = 0) -> float:
        """
        Calculate the period when the portfolio has positive balance considering withdrawals on the historical data.

        The portfolio survival period (longevity period) depends on the investment strategy: asset allocation,
        rebalancing, withdrawals rate etc.

        Parameters
        ----------
        threshold : float, default 0
            The percentage of the initial investments when the portfolio balance considered voided.
            This parameter is important to use in cash flow strategies with a fixed
            withdrawal percentage (PercentageStrategy).

        Returns
        -------
        float
            The portfolio survival period (longevity period) in years.

        Examples
        --------
        >>> pf = ok.Portfolio(["SPY.US", "AGG.US"], ccy="USD", first_date="2010-01", last_date="2024-10")
        >>> # set cash flow strategy
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> ind.amount = -2_500  # set annual withdrawal size
        >>> ind.frequency = "year"  # set withdrawal frequency to year
        >>> pf.dcf.cashflow_parameters = ind
        >>> # Calculate the historical survival period for the cash flow strategy.
        >>> # The balance is considered voided when it's equal to 0 (threshold=0)
        >>> pf.dcf.survival_period_hist(threshold=0)
        5.1
        """
        return helpers.Date.get_period_length(
            last_date=self.survival_date_hist(threshold=threshold), first_date=self.parent.first_date
        )

    def survival_date_hist(self, threshold: float = 0) -> pd.Timestamp:
        """
        Get the date when the portfolio balance become negative considering withdrawals on the historical data.

        The portfolio survival date (longevity date) depends on the investment strategy: asset allocation,
        rebalancing, withdrawals rate etc.

        Parameters
        ----------
        threshold : float, default 0
            The percentage of the initial investments when the portfolio balance considered voided.
            This parameter is important to use in cash flow strategies with a fixed
            withdrawal percentage (PercentageStrategy).

        Returns
        -------
        pd.Timestamp
            The portfolio survival date.

        Examples
        --------
        >>> pf = ok.Portfolio(["SPY.US", "AGG.US"], ccy="USD", first_date="2010-01", last_date="2024-10")
        >>> # set cash flow strategy
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> ind.amount = -2_500  # set annual withdrawal size
        >>> ind.frequency = "year"  # set withdrawal frequency to year
        >>> pf.dcf.cashflow_parameters = ind
        >>> # Calculate the historical survival period for the cash flow strategy
        >>> pf.dcf.survival_date_hist(threshold=0)
        Timestamp('2015-01-31 00:00:00')
        """
        ws = self.wealth_index(discounting="fv", include_negative_values=False).loc[:, self.parent.symbol]
        return helpers.Frame.get_survival_date(ws, self.discount_rate, threshold)

    @property
    def initial_investment_pv(self) -> float | None:
        """
        The discounted value (PV) of the initial investments at the historical first date.

        Returns
        -------
        float or None
            The discounted value (PV) of the initial investments at the historical first date.

        Examples
        --------
        >>> # Get discounted PV value of `initial_investment` for a portfolio with 4 years of history (at 2020-04).
        >>> pf = ok.Portfolio(["EQMX.MOEX", "SBGB.MOEX"], ccy="RUB", last_date="2024-10")
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> pf.dcf.cashflow_parameters = ind  # assign cash flow strategy to portfolio
        >>> pf.dcf.discount_rate = 0.10  # define discount rate as 10%
        >>> pf.dcf.initial_investment_pv
        6574.643143611553
        """
        portfolio = self._require_portfolio()
        if hasattr(self.cashflow_parameters, "initial_investment"):
            monthly_discount_rate = (1 + self.discount_rate) ** (1 / settings._MONTHS_PER_YEAR) - 1
            return self.cashflow_parameters.initial_investment / (1.0 + monthly_discount_rate) ** portfolio.ror.shape[0]
        else:
            return None

    @property
    def initial_investment_fv(self) -> float | None:
        """
        Opening investment in future-value units for the selected strategy.

        When the `initial_investment` parameter is not defined, `initial_investment_fv` is set to None.

        Returns
        -------
        float or None
            The future value (FV) of the initial investments.

        Examples
        --------
        >>> # Get discounted FV of initial_investment value for a period of 10 years.
        >>> pf = ok.Portfolio(["EQMX.MOEX", "SBGB.MOEX"], ccy="RUB")
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> pf.dcf.cashflow_parameters = ind  # assign cash flow strategy to portfolio
        >>> pf.dcf.mc.period = 10  # define forecast period
        >>> pf.dcf.discount_rate = 0.10  # define discount rate as 10%
        >>> pf.dcf.initial_investment_fv
        25937.424601000024
        """
        if hasattr(self.cashflow_parameters, "initial_investment"):
            return self.cashflow_parameters.initial_investment
        else:
            return None

    @staticmethod
    def _freeze_cashflow_state(value: object) -> object:
        if isinstance(value, pd.Series):
            return (
                "series",
                str(value.dtype),
                value.name,
                tuple(value.index),
                tuple(PortfolioDCF._freeze_cashflow_state(x) for x in value.tolist()),
            )
        if isinstance(value, dict):
            return tuple((k, PortfolioDCF._freeze_cashflow_state(v)) for k, v in value.items())
        if isinstance(value, (list, tuple)):
            return tuple(PortfolioDCF._freeze_cashflow_state(x) for x in value)
        if isinstance(value, (float, np.floating)) and np.isnan(value):
            return ("nan",)
        if value is None or isinstance(value, (str, int, float, bool, np.number, pd.Period, pd.Timestamp)):
            return value
        raise TypeError("Unsupported cash-flow state")

    def _ensure_monte_carlo_outputs(self) -> None:
        """Share results only while both the mutable draw and strategy are unchanged."""
        parameters = self.cashflow_parameters
        supported = (
            cf.IndexationStrategy,
            cf.PercentageStrategy,
            cf.TimeSeriesStrategy,
            cf.VanguardDynamicSpending,
            cf.CutWithdrawalsIfDrawdown,
        )
        if type(parameters) in supported:
            parameters._refresh_schedules()
        # Resolve history-dependent rates before capturing the strategy state.
        rate = self.discount_rate
        version = self.mc._returns_state()
        state = None
        if version is not None and type(parameters) in supported:
            try:
                signature = self._freeze_cashflow_state(
                    {k: v for k, v in vars(parameters).items() if k not in ("parent", "portfolio")}
                )
                state = (
                    version,
                    type(parameters),
                    signature,
                    rate,
                    (self.parent.first_date, self.parent.last_date) if self.parent is not None else None,
                )
            except (TypeError, RecursionError):
                pass
        if state is None:
            # Unobserved inputs cannot safely reuse previously derived outputs.
            self._monte_carlo_wealth_fv = pd.DataFrame(dtype=float)
            self._monte_carlo_cash_flow_fv = pd.DataFrame(dtype=float)
            self._mc_results_state = None
            return
        if state != self._mc_results_state or self._monte_carlo_wealth_fv.empty or self._monte_carlo_cash_flow_fv.empty:
            self._monte_carlo_wealth_fv, self._monte_carlo_cash_flow_fv = dcf_calculations._cashflow_outputs(
                self.mc.monte_carlo_returns_ts, parameters, rate, compact_flows=True
            )
            self._mc_results_state = state

    def monte_carlo_wealth(
        self, discounting: Literal["fv", "pv"] = "fv", include_negative_values: bool = True
    ) -> pd.DataFrame:
        """
        Calculate monthly wealth with withdrawals or contributions for each simulated path.

        The opening balance is the strategy's initial investment, dated one month
        before the first simulated return. The first return month is ``start``
        for a standalone forecast or the last historical month of a portfolio.

        Parameters
        ----------
        discounting : {'fv', 'pv'}, default 'fv'
            'fv' - calculate Future Value (not discounted) wealth indexes.
            'pv' - calculate Present Value (discounted) wealth indexes.
        include_negative_values : bool, default True
            If True, negative values in the wealth index are preserved.
            If False, negative values are replaced with 0.

        Returns
        -------
        DataFrame
            Table with n random wealth indexes monthly time series.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(
        ...     ["SPY.US", "AGG.US", "GLD.US"],
        ...     weights=[0.60, 0.35, 0.05],
        ...     rebalancing_strategy=ok.Rebalance(period="month"),
        ... )
        >>> pf.dcf.set_mc_parameters(distribution="t", period=10, mc_number=100)  # Set Monte Carlo parameters
        >>> # set cash flow parameters
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> ind.amount = -500  # set withdrawal size
        >>> ind.frequency = "year"  # set withdrawal frequency
        >>> pf.dcf.cashflow_parameters = ind  # assign cash flow strategy to portfolio
        >>> pf.dcf.monte_carlo_wealth(discounting="fv").plot()
        >>> plt.legend("")  # don't show legend for each line
        >>> plt.show()
        """
        if self.cashflow_parameters is None:
            raise AttributeError("'cashflow_parameters' is not defined.")
        self._ensure_monte_carlo_outputs()
        if self._monte_carlo_wealth_fv.empty:
            return_ts = self.mc.monte_carlo_returns_ts
            self._monte_carlo_wealth_fv = dcf_calculations.get_wealth_indexes_fv_with_cashflow_mc(
                return_ts, self.cashflow_parameters, self.discount_rate
            )
        if not include_negative_values:
            monte_carlo_wealth_fv = dcf_calculations.zero_wealth_after_first_void(self._monte_carlo_wealth_fv)
        else:
            monte_carlo_wealth_fv = self._monte_carlo_wealth_fv.copy()
        if discounting.lower() == "fv":
            return monte_carlo_wealth_fv
        elif discounting.lower() == "pv":
            return dcf_calculations.discount_monthly_cash_flow(monte_carlo_wealth_fv, self.discount_rate)
        else:
            raise ValueError("'discounting' must be either 'fv' or 'pv'")

    def monte_carlo_cash_flow(
        self, discounting: Literal["fv", "pv"], remove_if_wealth_index_negative: bool = True
    ) -> pd.DataFrame:
        """
        Calculate monthly cash flows for each simulated path.

        Rows align with the simulated returns. The extra opening row of the
        wealth table has no corresponding cash flow in this result.

        Parameters
        ----------
        discounting : {'fv', 'pv'}
            Type of discounting to apply:
            - 'fv': Future Values - nominal values without discounting
            - 'pv': Present Values - values discounted to present using the discount rate
        remove_if_wealth_index_negative : bool, default True
            If True, cash flow values are replaced with 0 when wealth index is negative (or zero).

        Returns
        -------
        DataFrame
            Table with n random cash flow monthly time series.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(
        ...     ["SPY.US", "AGG.US", "GLD.US"],
        ...     weights=[0.60, 0.35, 0.05],
        ...     rebalancing_strategy=ok.Rebalance(period="month"),
        ... )
        >>> pf.dcf.set_mc_parameters(distribution="t", period=10, mc_number=100)  # Set Monte Carlo parameters
        >>> # set cash flow parameters
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> ind.amount = -500  # set withdrawal size
        >>> ind.frequency = "year"  # set withdrawal frequency
        >>> pf.dcf.cashflow_parameters = ind  # assign cash flow strategy to portfolio
        >>> pf.dcf.monte_carlo_cash_flow(discounting="fv").plot()
        >>> plt.legend("")  # don't show legend for each line
        >>> plt.show()
        """
        if self.cashflow_parameters is None:
            raise AttributeError("'cashflow_parameters' is not defined.")
        self._ensure_monte_carlo_outputs()
        if self._monte_carlo_cash_flow_fv.empty:
            return_ts = self.mc.monte_carlo_returns_ts
            self._monte_carlo_cash_flow_fv = dcf_calculations.get_cash_flow_fv_mc(
                return_ts, self.cashflow_parameters, self.discount_rate
            )
        mc_cash_flow_fv = self._monte_carlo_cash_flow_fv.copy()
        if remove_if_wealth_index_negative:
            mc_wealth_index = self.monte_carlo_wealth(discounting="fv", include_negative_values=False)
            condition = mc_wealth_index == 0
            mc_cash_flow_fv[condition] = 0
        if discounting.lower() == "fv":
            return mc_cash_flow_fv
        elif discounting.lower() == "pv":
            return dcf_calculations.discount_monthly_cash_flow(mc_cash_flow_fv, self.discount_rate)
        else:
            raise ValueError("'discounting' must be either 'fv' or 'pv'")

    def plot_forecast_monte_carlo(
        self,
        backtest: bool = True,
        figsize: tuple | None = None,
    ) -> Axes:
        """
        Plot Monte Carlo simulation for portfolio future wealth indexes optionally together with historical wealth index.

        Wealth index (Cumulative Wealth Index) is a time series that presents the value of portfolio over
        time period considering cash flows (portfolio withdrawals/contributions).

        Random wealth indexes are generated according to a given distribution.

        Parameters
        ----------
        backtest : bool, default True
            Include historical wealth if True. Standalone forecasts require ``backtest=False``.

        figsize : tuple of (float, float), default None
            Figure size (width, height) in inches. If None, matplotlib defaults are used.

        Returns
        -------
        Axes
            Matplotlib axes object.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(
        ...     assets=["SPY.US", "AGG.US", "GLD.US"],
        ...     weights=[0.60, 0.35, 0.05],
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ... )
        >>> # Set Monte Carlo parameters
        >>> pf.dcf.set_mc_parameters(distribution="norm", period=50, mc_number=200)
        >>> # set cash flow parameters
        >>> ind = ok.IndexationStrategy(pf)  # create cash flow strategy linked to the portfolio
        >>> ind.initial_investment = 10_000  # add initial investment to cash flow strategy
        >>> ind.amount = -500  # set withdrawal size
        >>> ind.frequency = "year"  # set withdrawal frequency
        >>> pf.dcf.cashflow_parameters = ind  # assign cash flow strategy to portfolio
        >>> pf.dcf.plot_forecast_monte_carlo(backtest=True)
        >>> plt.yscale("log")  # Y-axis has logarithmic scale
        >>> plt.show()
        """
        if backtest:
            ax = self._plot_mc_with_backtest(figsize)
        else:
            s2 = self.monte_carlo_wealth(discounting="fv", include_negative_values=False)
            ax = s2.plot(legend=None, figsize=figsize)
        return ax

    def _plot_mc_with_backtest(self, figsize: tuple | None = None) -> Axes:
        if self.cashflow_parameters is None:
            raise AttributeError("'cashflow_parameters' is not defined.")
        original_cashflow = self.cashflow_parameters
        s1 = self.wealth_index(discounting="fv", include_negative_values=False)[self.parent.symbol]
        ax = s1.plot(legend=None, figsize=figsize)
        last_backtest_value = s1.iloc[-1]
        if last_backtest_value > 0:
            temp_cashflow = copy.copy(original_cashflow)
            try:
                self.cashflow_parameters = temp_cashflow
                temp_cashflow.initial_investment = last_backtest_value
                if temp_cashflow.NAME == "fixed_amount" and temp_cashflow.frequency != "none":
                    dcf_calculations._continue_indexation(temp_cashflow, self.parent.ror.index)
                s2 = self.monte_carlo_wealth(discounting="fv", include_negative_values=False)
                for s in s2:
                    s2[s].plot(legend=None, ax=ax)
            finally:
                self.cashflow_parameters = original_cashflow
        return ax

    def monte_carlo_survival_period(self, threshold: float = 0) -> pd.Series:
        """
        Return years of survival for each simulated path, rounded to one decimal.

        Standalone forecasts start at the opening balance, one month before
        the first return. Portfolio forecasts start at the last historical date.

        Parameters
        ----------
        threshold : float, default 0
            The percentage of the initial investments when the portfolio balance considered voided.
            This parameter is important to use in cash flow strategies with a fixed
            withdrawal percentage (PercentageStrategy).

        Returns
        -------
        Series
            Survival period distribution for a portfolio with cash flows.

        Examples
        --------
        >>> pf = ok.Portfolio(["SPY.US", "AGG.US", "GLD.US"], weights=[0.60, 0.35, 0.05])
        >>> # set Monte Carlos parameters
        >>> pf.dcf.set_mc_parameters(
        ...     distribution="t",  # use Student's distribution (t-distribution)
        ...     period=50,  # make forecast for 50 years
        ...     mc_number=200,  # create 200 randow wealth indexes
        ... )
        >>> # Set Cash Flow parameters
        >>> pc = ok.PercentageStrategy(pf)  # create PercentageStrategy linked to the portfolio
        >>> pc.initial_investment = 10_000  # add initial investments size
        >>> pc.frequency = "year"  # set cash flow frequency
        >>> pc.percentage = -0.20  # set withdrawal percentage
        >>> # Assign the strategy to Portfolio
        >>> pf.dcf.cashflow_parameters = pc
        >>> s = pf.dcf.monte_carlo_survival_period(threshold=0.10)  # the balance is considered voided at 10%
        >>> s.min()
        np.float64(10.5)
        >>> s.max()
        np.float64(33.5)
        >>> s.mean()
        np.float64(17.9055)
        >>> s.quantile(50 / 100)
        np.float64(17.5)
        """
        s2 = self.monte_carlo_wealth(discounting="fv", include_negative_values=False)
        dates: pd.Series = helpers.Frame.get_survival_date(s2, self.discount_rate, threshold)
        first_date = self.parent.last_date if self.parent is not None else s2.index[0].to_timestamp(freq="M")
        if (
            not dates.empty
            and not dates.isna().any()
            and first_date.tz is None
            and first_date == first_date.normalize()
        ):
            return ((dates - first_date) / np.timedelta64(365, "D")).round(1)
        return dates.apply(helpers.Date.get_period_length, args=(first_date,))

    def monte_carlo_irr(self) -> pd.Series:
        """
        Distribution of money-weighted IRRs across Monte Carlo forecast paths.

        For each simulated path the nominal internal rate of return (MWRR) is computed
        over the forecast horizon, honoring the configured cash flow strategy. It is the
        forward-looking counterpart of :meth:`irr`.

        All paths share a single Monte Carlo return draw (see `MonteCarlo.seed` for
        reproducibility). The per-path investor cash-flow vector on a monthly grid
        ``t = 0 .. M`` (``M = mc.period * 12``) is:

        - ``t = 0`` (Monte Carlo start): ``-initial_investment``
        - ``t = 1 .. M``: ``-monte_carlo_cash_flow`` (withdrawals become inflows)
        - ``t = M``: additionally ``+`` the terminal wealth value (floored at 0)

        Each path includes the funded part of the withdrawal that depletes it.
        With no intermediate cash flows each path's IRR equals that path's CAGR.

        Returns
        -------
        Series
            One annualized effective IRR per Monte Carlo path (length ``mc_number``).
            NaN for paths whose cash flow has no sign change.

        Examples
        --------
        >>> pf = ok.Portfolio(["SPY.US", "AGG.US"], ccy="USD")
        >>> pf.dcf.set_mc_parameters(distribution="norm", period=20, mc_number=100, seed=0)
        >>> ind = ok.IndexationStrategy(pf)
        >>> ind.initial_investment = 10_000
        >>> ind.frequency = "year"
        >>> ind.amount = -500
        >>> pf.dcf.cashflow_parameters = ind
        >>> pf.dcf.monte_carlo_irr().quantile([0.1, 0.5, 0.9])
        """
        if self.cashflow_parameters is None:
            raise AttributeError("'cashflow_parameters' is not defined.")
        wealth = self.monte_carlo_wealth(discounting="fv", include_negative_values=True)
        cash_flow = self.monte_carlo_cash_flow(discounting="fv", remove_if_wealth_index_negative=False)
        irr = dcf_calculations.irr_from_wealth(wealth, cash_flow, self.cashflow_parameters.initial_investment)
        return pd.Series(irr, index=cash_flow.columns, name="monte_carlo_irr")

    def find_the_largest_withdrawals_size(
        self,
        goal: Literal["maintain_balance_pv", "maintain_balance_fv", "survival_period"],
        withdrawals_range: tuple[float, float] = (0, 1),
        target_survival_period: int = 25,
        percentile: int = 20,
        threshold: float = 0,
        tolerance_rel: float = 0.10,
        iter_max: int = 20,
    ) -> Result:
        """
        Find the largest withdrawal size for Monte Carlo simulation according to a cash flow strategy.

        You can find the largest withdrawal size for three goals:

        - 'maintain_balance_pv' to keep the purchasing power of the investments after inflation
          for the whole period defined in Monte Carlo parameters.
        - 'maintain_balance_fv' to keep the nominal size of the investments for the whole period
          defined in Monte Carlo parameters.
        - 'survival_period' to keep a positive balance for a period defined by `target_survival_period`.

        The method works with IndexationStrategy, PercentageStrategy and their subclasses only.

        The withdrawal size defined in cash flow strategy must be negative.

        The result of finding a solution has the following parameters:
        - 'success' - whether the solution was found or not.
        - 'withdrawal_abs' - the absolute amount of withdrawal size (the best solution if found).
        - 'withdrawal_rel' - the relative amount of withdrawal size (the best solution if found).
        - 'error_rel' - characterizes how accurately the goal is fulfilled.
        - 'solutions' - the history of attempts to find solutions (withdrawal values and error level).

        The algorithm evaluates the goal at both ends of `withdrawals_range` first
        and stops early if the solution lies outside the range; otherwise it finds
        the withdrawal size with Brent's method (`scipy.optimize.brentq`) over the
        cached set of Monte Carlo scenarios.

        Parameters
        ----------
        goal : {'maintain_balance_fv', 'maintain_balance_pv', 'survival_period'}
            'maintain_balance_fv' - the goal is to maintain the balance not lower than the nominal amount of the initial investment
            for the whole period defined in Monte Carlo parameters.
            'maintain_balance_pv' - the goal is to keep the purchasing power of the investments after inflation
            for the whole period defined in Monte Carlo parameters.
            'survival_period' - the goal is to keep positive balance
            for a period defined by 'target_survival_period'.

        withdrawals_range : tuple of (float, float), default (0, 1)
            The expected range of annualized withdrawal size measured as a percentage
            of the Initial Investment (CashFlow.initial_investment).
            0.01 stands for 1%. (0.02, 0.05) means that expected withdrawal is in range from 2% to 5% of Initial Investment.
            The first value is expected minimum withdrawal. The second value is expected maximum withdrawal.
            The search for a solution occurs only within this range.

        percentile : int, default 20
            The percentile of Monte-Carlo simulation distribution where the goal is achieved.
            Percentile must be from 0 to 100.
            1st or 5th percentiles are the examples of "bad" scenarios. 50th is median.
            95th or 99th are optimistic scenarios.

        threshold : float, default 0
            The percentage of initial investments when the portfolio balance is considered voided.
            Important for the "fixed_percentage" Cash flow strategy.

        target_survival_period : int, default 25
            The smallest acceptable survival period. It works with the 'survival_period' goal only
            and is ignored for the 'maintain_balance_pv' and 'maintain_balance_fv' goals.
            For the 'survival_period' goal the value must be less than the MonteCarlo.period parameter.

        iter_max : int, default 20
            The maximum number of objective evaluations (each runs one Monte Carlo
            simulation), including the two evaluations at the ends of `withdrawals_range`.

        tolerance_rel : float, default 0.10
            The allowed tolerance for the solution. The tolerance is the largest error for the achieved goal.

        Returns
        -------
        Result
            The result of the solution search.

        Raises
        ------
        UndefinedIndexationError
            If the indexation rate is not finite. Historical inflation requires at least 12 monthly observations.
        ValueError
            If the strategy has no recurring withdrawal frequency or the search parameters are invalid.

        Examples
        --------
        >>> pf = ok.Portfolio(
        ...     assets=["MCFTR.INDX", "RUCBTRNS.INDX"],
        ...     weights=[0.3, 0.7],
        ...     inflation=True,
        ...     ccy="RUB",
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ... )
        >>> # Fixed Percentage strategy
        >>> pc = ok.PercentageStrategy(pf)
        >>> pc.initial_investment = 10_000
        >>> pc.frequency = "year"
        >>> # Assign a strategy
        >>> pf.dcf.cashflow_parameters = pc
        >>> # Set Monte Carlo parameters (seed makes the search reproducible)
        >>> pf.dcf.set_mc_parameters(distribution="norm", period=50, mc_number=200, seed=42)
        >>> res = pf.dcf.find_the_largest_withdrawals_size(
        ...     percentile=50,
        ...     goal="survival_period",
        ...     threshold=0.05,
        ...     target_survival_period=25,
        ... )
        >>> res
        success                  True
        withdrawal_abs   -1598.947236
        withdrawal_rel       0.159895
        error_rel               0.048
        attempts                    7
        dtype: object

        In the result, `withdrawal_abs` is the absolute value of the withdrawal (the first withdrawal value),
        and `withdrawal_rel` is the relative withdrawal size (the first withdrawal value divided by the initial investment).

        Even if the solution was not found, it is still possible to see the intermediate steps:
        the two evaluations at the range ends followed by the Brent root-finding steps.
        Exact values depend on the historical data window the distribution is fitted to.

        >>> res.solutions
          withdrawal_abs withdrawal_rel error_rel error_rel_change
        0       -10000.0              1     0.928                0
        1            0.0              0       1.0            0.072
        2   -5186.721992       0.518672     0.768           -0.232
        3   -2593.360996       0.259336      0.46           -0.308
        4   -1296.680498       0.129668     0.276           -0.184
        5   -1782.935685       0.178294     0.168           -0.108
        6   -1598.947236       0.159895     0.048            -0.12
        """
        # Validation
        self._validate_parameters(
            goal, withdrawals_range, target_survival_period, percentile, threshold, tolerance_rel, iter_max
        )

        # Initialization
        backup_obj = self.cashflow_parameters
        backup_main_parameter = self._get_main_parameter()
        start_investment = self.cashflow_parameters.initial_investment
        expected_min_withdrawal, expected_max_withdrawal = self._get_withdrawal_bounds(
            withdrawals_range, start_investment
        )
        # Both bounds are negative. The largest withdrawal (expected_max_withdrawal)
        # is numerically the smallest value, which makes it the left end for brentq.
        lower_m, upper_m = expected_max_withdrawal, expected_min_withdrawal

        solutions = pd.DataFrame(columns=["withdrawal_abs", "withdrawal_rel", "error_rel", "error_rel_change"])
        residual_cache: dict[float, float] = {}

        def _evaluate(m: float) -> float:
            """Signed residual of the goal at withdrawal parameter `m` (one MC simulation).

            Positive when the goal is met (the withdrawal can be increased),
            negative otherwise. Every fresh evaluation is recorded in `solutions`;
            repeated points are served from the cache without spending budget.
            """
            if m in residual_cache:
                return residual_cache[m]
            iteration = solutions.shape[0]
            if iteration >= iter_max:
                raise _SolverBudgetExhausted
            self._set_main_parameter(m)
            condition, error_rel = self._calculate_goal_metrics(
                goal, percentile, threshold, start_investment, target_survival_period
            )
            withdrawal_abs, withdrawal_rel = self._calculate_withdrawal_metrics(m, start_investment)
            solutions.loc[iteration, "withdrawal_abs"] = withdrawal_abs
            solutions.at[iteration, "withdrawal_rel"] = withdrawal_rel
            solutions.at[iteration, "error_rel"] = error_rel
            gradient = (
                solutions.at[iteration, "error_rel"] - solutions.at[iteration - 1, "error_rel"] if iteration > 0 else 0
            )
            solutions.at[iteration, "error_rel_change"] = gradient
            logger.info(f"Evaluation {iteration}: m={m:.6f}, error_rel={error_rel:.3f}, gradient={gradient:.3f}")
            if error_rel < tolerance_rel:
                raise _SolverConverged
            residual = error_rel if condition else -error_rel
            residual_cache[m] = residual
            return residual

        try:
            if _evaluate(lower_m) > 0:
                # Even the largest allowed withdrawal sustains the goal:
                # the root lies outside withdrawals_range.
                return self._best_attempt_result(solutions)
            if _evaluate(upper_m) < 0:
                # Even the smallest allowed withdrawal fails the goal:
                # there is no root inside withdrawals_range.
                return self._best_attempt_result(solutions)
            xtol = max(abs(upper_m - lower_m) * 1e-6, 1e-12)
            optimize.brentq(_evaluate, lower_m, upper_m, xtol=xtol, maxiter=iter_max)
            # brentq located the sign change with xtol precision, but error_rel
            # never dropped below tolerance_rel (e.g. a steep step in the
            # survival-period goal): report the best attempt.
            return self._best_attempt_result(solutions)
        except _SolverConverged:
            last = solutions.iloc[-1]
            logger.info(
                f"Solution found: {last['withdrawal_abs']:.2f} or {last['withdrawal_rel'] * 100:.2f}% "
                f"after {solutions.shape[0]} evaluations."
            )
            return Result(
                success=True,
                withdrawal_abs=float(last["withdrawal_abs"]),
                withdrawal_rel=float(last["withdrawal_rel"]),
                error_rel=float(last["error_rel"]),
                solutions=solutions,
            )
        except _SolverBudgetExhausted:
            return self._best_attempt_result(solutions)
        finally:
            self._restore_cashflow_parameters_from_backup(backup_obj, backup_main_parameter)

    def _best_attempt_result(self, solutions: pd.DataFrame) -> Result:
        """Build a failure Result from the recorded attempt with the smallest error."""
        best_idx = pd.to_numeric(solutions["error_rel"]).idxmin()
        best_result = solutions.loc[best_idx]
        logger.warning(
            f"Solution not found after {solutions.shape[0]} evaluations. "
            f"Best withdrawal: {best_result['withdrawal_abs']:.2f} ({best_result['withdrawal_rel'] * 100:.2f}%) "
            f"with error: {best_result['error_rel'] * 100:.2f}%"
        )
        return Result(
            success=False,
            withdrawal_abs=float(best_result["withdrawal_abs"]),
            withdrawal_rel=float(best_result["withdrawal_rel"]),
            error_rel=float(best_result["error_rel"]),
            solutions=solutions,
        )

    def _validate_parameters(
        self,
        goal: str,
        withdrawals_range: tuple[float, float],
        target_survival_period: int,
        percentile: int,
        threshold: float,
        tolerance_rel: float,
        iter_max: int,
    ) -> None:
        """Validate input parameters."""
        strategy = self.cashflow_parameters
        if isinstance(strategy, (cf.IndexationStrategy, cf.PercentageStrategy)) and strategy.periods_per_year == 0:
            raise ValueError("The solver requires a recurring withdrawal frequency, such as 'month' or 'year'.")
        if isinstance(strategy, cf.IndexationStrategy) and not np.isfinite(strategy.indexation):
            raise UndefinedIndexationError(
                "The indexation rate is undefined. Set a finite rate or provide at least 12 months of inflation history."
            )
        if withdrawals_range[0] > withdrawals_range[1]:
            raise ValueError("withdrawals_range[0] must be smaller than withdrawals_range[1]")
        if withdrawals_range[0] < 0 or withdrawals_range[1] > 1:
            raise ValueError("withdrawals_range[0] and withdrawals_range[1] must be in range from 0 to 1.")
        if goal == WithdrawalGoal.SURVIVAL_PERIOD and target_survival_period > self.mc.period * (1 - tolerance_rel):
            # target_survival_period only constrains the 'survival_period' goal; the
            # 'maintain_balance_*' goals never read it (see _calculate_goal_metrics).
            # The Monte Carlo period length must be greater than target_survival_period by at least the tolerance_rel.
            # Otherwise, solutions with very low withdrawal rates will be successful,
            # since for them, survival_period will be equal to the Monte Carlo period,
            # and the error will be lower than the tolerance_rel.
            raise ValueError(
                f"target_survival_period must be less than Monte Carlo simulation period ({self.mc.period})."
            )
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be between 0 and 100")
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")
        if iter_max < 1:
            raise ValueError("iter_max must be at least 1.")

    def _calculate_goal_metrics(
        self, goal: str, percentile: int, threshold: float, start_investment: float, target_survival_period: int
    ) -> tuple[bool, float]:
        """
        Calculate whether goal condition is met and relative error.

        Returns
        -------
        Tuple[bool, float]
            (condition_met, error_rel)
        """
        sp_at_quantile = self.monte_carlo_survival_period(threshold=threshold).quantile(percentile / 100)

        if goal in [WithdrawalGoal.MAINTAIN_BALANCE_FV, WithdrawalGoal.MAINTAIN_BALANCE_PV]:
            discounting = "pv" if goal == WithdrawalGoal.MAINTAIN_BALANCE_PV else "fv"
            s = self.monte_carlo_wealth(discounting, True)
            wealth_at_quantile = s.iloc[-1, :].quantile(percentile / 100)
            condition = (wealth_at_quantile >= start_investment) and (sp_at_quantile == self.mc.period)
            error_rel = abs(wealth_at_quantile - start_investment) / start_investment
            logger.debug(
                f"Goal: {goal}, wealth_at_quantile={wealth_at_quantile:.2f}, main_parameter={self._get_main_parameter():.3f}"
            )
            return condition, error_rel
        elif goal == WithdrawalGoal.SURVIVAL_PERIOD:
            condition = sp_at_quantile >= target_survival_period
            error_rel = abs(sp_at_quantile - target_survival_period) / target_survival_period
            logger.debug(
                f"Goal: {goal}, sp_at_quantile={sp_at_quantile:.2f}, main_parameter={self._get_main_parameter():.3f}"
            )
            return condition, error_rel
        else:
            raise ValueError("The goal can be: maintain_balance_fv, maintain_balance_pv or survival_period.")

    def _calculate_withdrawal_metrics(self, main_parameter: float, start_investment: float) -> tuple[float, float]:
        """Calculate absolute and relative withdrawal values.

        Returns
        -------
        Tuple[float, float]
            (withdrawal_abs, withdrawal_rel)
        """
        if isinstance(self.cashflow_parameters, cf.IndexationStrategy):
            withdrawal_abs = main_parameter
            withdrawal_rel = abs(main_parameter / start_investment * self.cashflow_parameters.periods_per_year)
        elif isinstance(self.cashflow_parameters, cf.PercentageStrategy):
            withdrawal_abs = main_parameter * start_investment / self.cashflow_parameters.periods_per_year
            withdrawal_rel = abs(main_parameter)
        else:
            raise ValueError(
                "This method works with IndexationStrategy, PercentageStrategy cash flow strategies and their subclasses only."
            )

        return withdrawal_abs, withdrawal_rel

    def _restore_cashflow_parameters_from_backup(
        self, backup_obj: cf.CashFlow | None, backup_main_parameter: float | None = None
    ) -> None:
        self.cashflow_parameters = backup_obj
        if self.cashflow_parameters is None:
            return

        if backup_main_parameter is not None:
            self._set_main_parameter(backup_main_parameter)
        else:
            self.cashflow_parameters._clear_cf_cache()

    def _get_withdrawal_bounds(
        self,
        withdrawals_range: tuple[float, float],
        start_investment: float,
    ) -> tuple[float, float]:
        """Calculate min and max withdrawal bounds based on strategy type.

        Returns
        -------
        Tuple[float, float]
            (expected_min_withdrawal, expected_max_withdrawal)
        """
        if isinstance(self.cashflow_parameters, cf.IndexationStrategy):
            return (
                -withdrawals_range[0] * start_investment / self.cashflow_parameters.periods_per_year,
                -withdrawals_range[1] * start_investment / self.cashflow_parameters.periods_per_year,
            )
        elif isinstance(self.cashflow_parameters, cf.PercentageStrategy):
            return -withdrawals_range[0], -withdrawals_range[1]
        else:
            raise ValueError(
                "This method works with IndexationStrategy, PercentageStrategy cash flow strategies and their subclasses only."
            )

    def _get_main_parameter(self) -> float:
        """Get the main withdrawal parameter based on strategy type."""
        if isinstance(self.cashflow_parameters, cf.IndexationStrategy):
            return self.cashflow_parameters.amount
        elif isinstance(self.cashflow_parameters, cf.PercentageStrategy):
            return self.cashflow_parameters.percentage
        else:
            raise ValueError(
                "This method works with IndexationStrategy, PercentageStrategy cash flow strategies and their subclasses only."
            )

    def _set_main_parameter(self, value: float) -> None:
        """Set the main withdrawal parameter based on strategy type."""
        if isinstance(self.cashflow_parameters, cf.IndexationStrategy):
            self.cashflow_parameters.amount = value
        elif isinstance(self.cashflow_parameters, cf.PercentageStrategy):
            self.cashflow_parameters.percentage = value
        else:
            raise ValueError(
                "This method works with IndexationStrategy, PercentageStrategy cash flow strategies and their subclasses only."
            )
