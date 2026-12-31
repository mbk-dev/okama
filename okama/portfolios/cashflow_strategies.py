from __future__ import annotations

import math

import pandas as pd

import okama.portfolios.core as core
from okama import settings
from okama.common import validators


class CashFlow:
    """
    Parent class for cash flow strategies.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Omit for a standalone Monte Carlo forecast.
    frequency : str, optional
        Frequency of cash flows. Default is "none".
    initial_investment : float, optional
        Initial investment amount. Default is 1000.0.
    time_series_dic : dict, optional
        Dictionary with dates and cash flow values. Default is empty dict.
    time_series_discounted_values : bool, optional
        If True, values in time_series_dic are considered as discounted (PV). Default is False.
    """

    NAME = "cash_flow"

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        frequency: str | None = "none",
        initial_investment: float = 1000.0,
        time_series_dic: dict | None = None,
        time_series_discounted_values: bool = False,
    ) -> None:
        self.parent = parent
        if parent is None:
            self.frequency = frequency
        else:
            self._frequency = frequency
            self._pandas_frequency = settings.frequency_mapping.get(self.frequency)
        self._initial_investment = initial_investment
        self.time_series_dic = {} if time_series_dic is None else time_series_dic
        self.time_series_discounted_values = time_series_discounted_values

    @property
    def frequency(self) -> str:
        """
        The frequency of regular withdrawals or contributions in the strategy.

        Allowed values for frequency:

        - 'none' no frequency (default value)
        - 'year' annual cash flows
        - 'half-year' 6 months cash flows
        - 'quarter' 3 months cash flows
        - 'month' 1 month cash flows

        Returns
        -------
        str
            The frequency of withdrawals or contributions.
        """
        return self._frequency

    @frequency.setter
    def frequency(self, frequency: str | None) -> None:
        if frequency in settings.frequency_mapping.keys():
            self._clear_cf_cache()
            self._frequency = frequency
            self._pandas_frequency = settings.frequency_mapping.get(self.frequency)
        else:
            raise ValueError(f"frequency must be in {settings.frequency_mapping.keys()}")

    @property
    def periods_per_year(self) -> int:
        """
        Get the number of periods per year based on the frequency.

        Returns
        -------
        int
            Number of periods per year.
        """
        return settings.frequency_periods_per_year[self.frequency]

    @property
    def initial_investment(self) -> float:
        """
        Initial investment (FV) amount at the start of the calculation period.

        For historical backtesting, this is the investment at `first_date`.
        A Monte Carlo forecast opens one month before its first simulated return.
        Initial investment must be positive.

        Returns
        -------
        float
            Portfolio initial investment.
        """
        return self._initial_investment

    @initial_investment.setter
    def initial_investment(self, initial_investment):
        if initial_investment is not None:
            validators.validate_real("initial_investment", initial_investment)
            if initial_investment <= 0:
                raise ValueError("Initial investment must be positive.")
        self._clear_cf_cache()
        self._initial_investment = initial_investment

    @property
    def time_series_dic(self) -> dict:
        """
        Extra cash flows by date, also available as extra_cashflow_ts.
        Use negative amounts for withdrawals and positive amounts for contributions.
        In a FinPlan, keys are matched against the owning stage's month index for
        the selected forecast or historical backtest calendar; they are not merged
        into the plan's index. Use dates within that stage's calculation window.

        Examples
        --------
        >>> ts = ok.TimeSeriesStrategy(initial_investment=1_000)
        >>> ts.extra_cashflow_ts = {"2027-03": 100, "2027-10": -50}
        >>> ts.time_series_dic["2027-03"]
        100
        """
        return self._time_series_dic

    @time_series_dic.setter
    def time_series_dic(self, time_series_dic: dict) -> None:
        if not isinstance(time_series_dic, dict):
            raise TypeError("time_series_dic must be a dictionary.")
        self._make_series_from_dic(time_series_dic)
        self._clear_cf_cache()

    extra_cashflow_ts = time_series_dic

    def _make_series_from_dic(self, schedule: dict | None = None) -> None:
        schedule = self._time_series_dic if schedule is None else schedule
        payments = pd.Series(schedule, dtype=float, name="cashflow_ts")
        payments.index = pd.to_datetime(payments.index).to_period("M")
        self.time_series = payments.sort_index()
        self._time_series_dic = schedule
        self._applied_payments = schedule.copy()

    def _refresh_schedules(self) -> None:
        """Rebuild only after dictionary edits so direct Series edits survive."""
        if self._time_series_dic != self._applied_payments:
            try:
                self._make_series_from_dic()
            except (TypeError, ValueError, OverflowError):
                self._time_series_dic = self._applied_payments.copy()
                raise

    def _set_indexation(self, indexation: str | float | None) -> None:
        requested = indexation
        if indexation is None or indexation == "inflation":
            if hasattr(self.portfolio, "inflation"):
                indexation = self.portfolio.get_cagr().iloc[-1].loc[self.portfolio.inflation]
            elif indexation == "inflation":
                raise ValueError("There is no information about historical inflation. Set inflation=True to calculate.")
            else:
                indexation = settings.DEFAULT_DISCOUNT_RATE
        else:
            validators.validate_real("indexation", indexation)
        self._indexation_revision = getattr(self.portfolio, "_history_revision", None)
        self._indexation_input = requested
        self._indexation = indexation
        self._clear_cf_cache()

    def _current_indexation(self) -> float:
        if hasattr(self.portfolio, "inflation") and self._indexation_input in (None, "inflation"):
            self.portfolio._sync_member_history()
            if getattr(self, "_indexation_revision", None) != self.portfolio._history_revision:
                self._set_indexation(self._indexation_input)
        return self._indexation

    def _clear_cf_cache(self):
        if hasattr(self.parent, "dcf"):
            self.parent.dcf._monte_carlo_wealth_fv = pd.DataFrame(dtype=float)
            self.parent.dcf._wealth_index_fv = pd.DataFrame(dtype=float)
            self.parent.dcf._cash_flow_fv = pd.DataFrame(dtype=float)
            self.parent.dcf._monte_carlo_cash_flow_fv = pd.DataFrame(dtype=float)


class IndexationStrategy(CashFlow):
    """
    Cash flow strategy with regular indexed withdrawals or contributions.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Omit for a standalone Monte Carlo forecast.
    frequency : str, optional
        Frequency of cash flows. Default is "none".
    initial_investment : float, optional
        Initial investment amount. Default is 1000.0.
    time_series_dic : dict, optional
        Dictionary with dates and cash flow values. Default is empty dict.
    time_series_discounted_values : bool, optional
        If True, values in time_series_dic are considered as discounted (PV). Default is False.
    amount : float, optional
        Amount of regular cash flow. Negative for withdrawals, positive for contributions. Default is 0.
        The frequency of withdrawals or contributions is determined by the `frequency` parameter.
    indexation : str or float, optional
        Annual effective growth rate of payments. With no inflation series,
        None uses ``settings.DEFAULT_DISCOUNT_RATE``. The value ``"inflation"``
        requires portfolio inflation data.

    Examples
    --------
    >>> import matplotlib.pyplot as plt

    >>> pf = ok.Portfolio(first_date="2015-01", last_date="2024-10")  # create Portfolio with default parameters
    >>> # Set the cash flow strategy
    >>> ind = ok.IndexationStrategy(pf)  # create IndexationStrategy linked to the portfolio
    >>> ind.initial_investment = 10_000  # add initial investments size
    >>> ind.frequency = "year"  # set cash flow frequency
    >>> ind.amount = -1_500  # set withdrawal size
    >>> ind.indexation = "inflation"
    >>> # Assign the strategy to Portfolio
    >>> pf.dcf.cashflow_parameters = ind
    >>> # Plot wealth index with cash flow
    >>> pf.dcf.wealth_index(discounting="fv", include_negative_values=False).plot()
    >>> plt.show()
    """

    NAME = "fixed_amount"

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        frequency: str | None = "none",
        initial_investment: float = 1000.0,
        time_series_dic: dict | None = None,
        time_series_discounted_values: bool = False,
        amount: float = 0,
        indexation: str | float | None = None,
    ) -> None:
        super().__init__(
            parent,
            frequency=frequency,
            initial_investment=initial_investment,
            time_series_dic=time_series_dic,
            time_series_discounted_values=time_series_discounted_values,
        )
        self.portfolio = self.parent
        if parent is None:
            self.amount = amount
        else:
            self._amount = amount
        self.indexation = indexation

    def __repr__(self) -> str:
        dic = {
            "Strategy name": self.NAME,
            "Portfolio symbol": getattr(self.parent, "symbol", "standalone"),
            "Cash flow initial investment": self.initial_investment,
            "Cash flow frequency": self.frequency,
            "Cash flow strategy": self.NAME,
            "Cash flow amount": self.amount,
            "Cash flow indexation": self.indexation,
        }
        return repr(pd.Series(dic))

    @property
    def amount(self) -> float:
        """
        Portfolio regular withdrawal or contribution size.
        Negative value corresponds to withdrawals. Positive value corresponds to contributions.
        Cash flow value is indexed each period by 'indexation'.

        The frequency of withdrawals or contributions is determined by the `frequency` parameter.
        The amount is not capped by the strategy's initial_investment. In a
        FinPlan, the plan supplies the opening balance for the calculation.

        Returns
        -------
        float
            Portfolio regular cash flow size.
        """
        return self._amount

    @amount.setter
    def amount(self, amount: float) -> None:
        self._clear_cf_cache()
        validators.validate_real("amount", amount)
        self._amount = amount

    @property
    def indexation(self) -> float:
        """
        Annual effective growth rate of payments.

        Returns
        -------
        float
            Cash flow indexation rate.
        """
        return self._current_indexation()

    @indexation.setter
    def indexation(self, indexation: str | float | None) -> None:
        self._set_indexation(indexation)


class PercentageStrategy(CashFlow):
    """
    Cash flow strategy with regular fixed percentage withdrawals or contributions.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Omit for a standalone Monte Carlo forecast.
    frequency : str, optional
        Frequency of cash flows. Default is "none".
    initial_investment : float, optional
        Initial investment amount. Default is 1000.0.
    time_series_dic : dict, optional
        Dictionary with dates and cash flow values. Default is empty dict.
    time_series_discounted_values : bool, optional
        If True, values in time_series_dic are considered as discounted (PV). Default is False.
    percentage : float, optional
        Percentage of portfolio balance to be withdrawn or contributed. Negative for withdrawals. Default is 0.0.

    Examples
    --------
    >>> import matplotlib.pyplot as plt

    >>> pf = ok.Portfolio(first_date="2015-01", last_date="2024-10")  # create Portfolio with default parameters
    >>> pc = ok.PercentageStrategy(pf)  # create PercentageStrategy linked to the portfolio
    >>> pc.initial_investment = 10_000  # add initial investments size
    >>> pc.frequency = "year"  # set cash flow frequency
    >>> pc.percentage = -0.12  # set withdrawal percentage
    >>> # Assign the strategy to Portfolio
    >>> pf.dcf.cashflow_parameters = pc
    >>> # Plot wealth index with cash flow
    >>> pf.dcf.wealth_index(discounting="fv", include_negative_values=False).plot()
    >>> plt.show()
    """

    NAME = "fixed_percentage"

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        frequency: str | None = "none",
        initial_investment: float = 1000.0,
        time_series_dic: dict | None = None,
        time_series_discounted_values: bool = False,
        percentage: float = 0.0,
    ) -> None:
        super().__init__(
            parent,
            frequency=frequency,
            initial_investment=initial_investment,
            time_series_dic=time_series_dic,
            time_series_discounted_values=time_series_discounted_values,
        )
        self.portfolio = self.parent
        if parent is None:
            self.percentage = percentage
        else:
            self._percentage = percentage

    def __repr__(self) -> str:
        dic = {
            "Strategy name": self.NAME,
            "Portfolio symbol": getattr(self.parent, "symbol", "standalone"),
            "Cash flow initial investment": self.initial_investment,
            "Cash flow frequency": self.frequency,
            "Cash flow strategy": self.NAME,
            "Cash flow percentage": self.percentage,
        }
        return repr(pd.Series(dic))

    @property
    def percentage(self) -> float:
        """
        The percentage of withdrawals or contributions.

        The size of withdrawals or contribution is defined as a percentage of portfolio balance per year.

        Returns
        -------
        float
            The percentage of withdrawals or contributions.
        """
        return self._percentage

    @percentage.setter
    def percentage(self, percentage):
        self._clear_cf_cache()
        validators.validate_real("percentage", percentage)
        if percentage < -1:
            raise ValueError("Withdrawal Percentage must less or equal to the Initial investment (100%).")
        self._percentage = percentage


class TimeSeriesStrategy(CashFlow):
    """
    Cash flow strategy with user-defined withdrawals and contributions.

    Withdrawals, contributions, as well as their dates, are defined in the dictionary.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Omit for a standalone Monte Carlo forecast.
    initial_investment : float, optional
        Initial investment amount. Default is 0.
    time_series_dic : dict, optional
        Dictionary with dates and cash flow values. Default is empty dict.
    time_series_discounted_values : bool, default True
        Controls how dictionary amounts are used in future-value cash flows.
        For task="monte_carlo" (forecast), True uses amounts verbatim as nominal
        payments at their dates; False treats them as today's money and compounds
        them by discount_rate from the forecast start. Forecast ledgers of planned
        nominal payments normally use True.
        For task="backtest", False uses historical nominal payments verbatim;
        True compounds amounts by discount_rate from the historical window start.
        The historical branch is the mirror image of the forecast branch.
        Compounding uses elapsed months from the calculation start (the whole
        plan's start for FinPlan), rather than restarting at each stage.
        Explicit True and False retain their existing meanings; use False to
        preserve the previous default when migrating an existing strategy.

    Examples
    --------
    >>> import matplotlib.pyplot as plt

    >>> pf = ok.Portfolio(first_date="2015-01", last_date="2024-10")  # create Portfolio with default parameters
    >>> # create simple dictionary with cash flow amounts and dates
    >>> d = {"2018-02": 2_000, "2024-03": -4_000}
    >>> ts = ok.TimeSeriesStrategy(pf)  # create TimeSeresStrategy linked to the portfolio
    >>> ts.time_series_dic = d  # use the dictionary to set cash flow
    >>> ts.initial_investment = 1_000  # add initial investments size (optional)
    >>> # Assign the strategy to Portfolio
    >>> pf.dcf.cashflow_parameters = ts
    >>> # Plot wealth index with cash flow
    >>> pf.dcf.wealth_index(discounting="fv", include_negative_values=False).plot()
    >>> plt.show()
    """

    NAME = "time_series"

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        initial_investment: float = 0,
        time_series_dic: dict | None = None,
        time_series_discounted_values: bool = True,
    ) -> None:
        super().__init__(
            parent,
            frequency="none",
            initial_investment=initial_investment,
            time_series_dic=time_series_dic,
            time_series_discounted_values=time_series_discounted_values,
        )
        self.portfolio = self.parent

    def __repr__(self) -> str:
        dic = {
            "Strategy name": self.NAME,
            "Portfolio symbol": getattr(self.parent, "symbol", "standalone"),
            "Cash flow initial investment": self.initial_investment,
            "Cash flow strategy": self.NAME,
        }
        return repr(pd.Series(dic))


class VanguardDynamicSpending(PercentageStrategy):
    """
    Vanguard Dynamic Spending strategy.

    The withdrawal amount is calculated as a percentage of the portfolio balance.

    The `floor_ceiling` parameter limits the withdrawals relative to the
    previous year's cash flow.

    The absolute withdrawal amount can be optionally limited with
    `min_max_annual_withdrawal`. If `adjust_min_max=True`, these bounds are indexed
    using `indexation`.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Omit for a standalone Monte Carlo forecast.
    initial_investment : float, optional
        Initial investment amount. Default is 1000.0.
    time_series_dic : dict, optional
        Dictionary with dates and cash flow values. Default is empty dict.
    time_series_discounted_values : bool, optional
        If True, values in time_series_dic are considered as discounted (PV). Default is False.
    percentage : float, optional
        Percentage of portfolio balance to be withdrawn. Negative value. Default is 0.0.
    min_max_annual_withdrawals : tuple[float, float], optional
        Optional absolute min/max annual withdrawal amounts (positive values). Default is None.
    adjust_min_max : bool, optional
        If True, min/max bounds are indexed using `indexation`. Default is True.
    floor_ceiling : tuple[float, float], optional
        Year-to-year withdrawal change limits relative to the previous year's withdrawal.
        Example: (-0.025, 0.05) means the next withdrawal cannot be more than 2.5% lower
        or 5% higher than the previous year's withdrawal. Default is None.
    adjust_floor_ceiling : bool, optional
        If True, the previous year's withdrawal amount is indexed before applying
        floor/ceiling limits. Default is False.
    indexation : str or float, optional
        Annual effective rate. With no portfolio, None uses ``settings.DEFAULT_DISCOUNT_RATE``.

    Examples
    --------
    >>> import matplotlib.pyplot as plt

    >>> pf = ok.Portfolio(
    ...     ["SPY.US", "BND.US"], weights=[0.6, 0.4], first_date="2010-01", last_date="2024-10", ccy="USD", inflation=True
    ... )
    >>> vds = ok.VanguardDynamicSpending(
    ...     parent=pf,
    ...     initial_investment=1_000_000,
    ...     percentage=-0.08,
    ...     floor_ceiling=(-0.025, 0.05),
    ...     min_max_annual_withdrawals=(40_000, 100_000),
    ...     adjust_min_max=True,
    ...     indexation="inflation",
    ... )
    >>> pf.dcf.cashflow_parameters = vds
    >>> pf.dcf.wealth_index(discounting="fv", include_negative_values=False).plot()
    >>> plt.show()
    """

    NAME = "VDS"

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        initial_investment: float = 1000.0,
        time_series_dic: dict | None = None,
        time_series_discounted_values: bool = False,
        percentage: float = 0.0,
        min_max_annual_withdrawals: tuple[float, float] | None = None,
        adjust_min_max: bool = True,
        floor_ceiling: tuple[float, float] | None = None,
        adjust_floor_ceiling: bool = False,
        indexation: str | float | None = None,
    ) -> None:
        super().__init__(
            parent=parent,
            frequency="year",
            initial_investment=initial_investment,
            time_series_dic=time_series_dic,
            time_series_discounted_values=time_series_discounted_values,
            percentage=percentage,
        )
        self.portfolio = self.parent
        self.min_max_annual_withdrawals = min_max_annual_withdrawals
        self.adjust_min_max = adjust_min_max
        self.floor_ceiling = floor_ceiling
        self.adjust_floor_ceiling = adjust_floor_ceiling
        self.indexation = indexation

    def __repr__(self) -> str:
        dic = {
            "Strategy name": self.NAME,
            "Portfolio symbol": getattr(self.parent, "symbol", "standalone"),
            "Cash flow initial investment": self.initial_investment,
            "Cash flow frequency": self.frequency,
            "Cash flow strategy": self.NAME,
            "Cash flow percentage": self.percentage,  # negative
            "Minimum annual withdrawal": (
                self.min_max_annual_withdrawals[0] if self.min_max_annual_withdrawals is not None else None
            ),  # positive
            "Maximum annual withdrawal": (
                self.min_max_annual_withdrawals[1] if self.min_max_annual_withdrawals is not None else None
            ),  # positive
            "Max and Min withdrawals are indexed": str(self.adjust_min_max),
            "Floor": self.floor_ceiling[0] if self.floor_ceiling is not None else None,  # negative
            "Ceiling": self.floor_ceiling[1] if self.floor_ceiling is not None else None,  # positive
            "Floor and Ceiling are indexed": str(self.adjust_floor_ceiling),
            "Indexation": self.indexation,
        }
        return repr(pd.Series(dic))

    @property
    def percentage(self) -> float:
        """
        The percentage of withdrawals (no contributions are allowed in VDS strategy). The value must be negative.

        The size of withdrawals is defined as a percentage of portfolio balance per year.

        Returns
        -------
        float
            The percentage of withdrawals or contributions.
        """
        return self._percentage

    @percentage.setter
    def percentage(self, percentage):
        self._clear_cf_cache()
        validators.validate_real("percentage", percentage)
        if percentage < -1:
            raise ValueError("Withdrawal Percentage must less or equal to the Initial investment (100%).")
        if percentage > 0:
            raise ValueError("Only withdrawals are allowed in VDS strategy. Percentage must be negative or zero.")
        self._percentage = percentage

    @property
    def frequency(self):
        """
        Frequency of cash flows. Always 'year' for VDS.
        """
        return "year"

    @frequency.setter
    def frequency(self, value):
        if value != "year":
            raise AttributeError("In VDS the 'frequency' can only be equal to a year.")
        else:
            CashFlow.frequency.fset(self, "year")

    @property
    def min_max_annual_withdrawals(self):
        """
        Minimum and maximum annual withdrawal limits.
        """
        return self._min_max_annual_withdrawals

    @min_max_annual_withdrawals.setter
    def min_max_annual_withdrawals(self, value: tuple[float, float] | None):
        if value is None:
            # None disables the absolute min/max annual withdrawal limits.
            self._clear_cf_cache()
            self._min_max_annual_withdrawals = None
            return
        if not isinstance(value, tuple):
            raise TypeError("min_max_annual_withdrawals must be a tuple (float, float) or None.")
        min_w = value[0]
        max_w = value[1]
        validators.validate_real("minimum annual withdrawal", min_w)
        validators.validate_real("maximum annual withdrawal", max_w)
        if min_w < 0:
            raise ValueError("Min withdrawal cannot be negative.")
        if max_w < 0:
            raise ValueError("Max withdrawal cannot be negative.")
        if min_w > max_w:
            raise ValueError("Minimum withdrawal cannot be greater than maximum withdrawal.")
        self._clear_cf_cache()
        self._min_max_annual_withdrawals = value

    @property
    def adjust_min_max(self):
        """
        Whether to adjust min and max limits by indexation.
        """
        return self._adjust_min_max

    @adjust_min_max.setter
    def adjust_min_max(self, value):
        if not isinstance(value, bool):
            raise TypeError("adjust_min_max must be a True or False.")
        self._clear_cf_cache()
        self._adjust_min_max = value

    @property
    def floor_ceiling(self):
        """
        Floor and ceiling percentages relative to the previous year's withdrawal.
        """
        return self._floor_ceiling

    @floor_ceiling.setter
    def floor_ceiling(self, value: tuple[float, float] | None):
        if value is None:
            # None disables the year-over-year floor/ceiling limits.
            self._clear_cf_cache()
            self._floor_ceiling = None
            return
        if not isinstance(value, tuple):
            raise TypeError("floor_ceiling must be a tuple (float, float) or None.")
        floor = value[0]
        ceiling = value[1]
        validators.validate_real("floor", floor)
        validators.validate_real("ceiling", ceiling)
        if floor >= 0:
            raise ValueError("Floor must be negative.")
        if ceiling <= 0:
            raise ValueError("Ceiling must be positive.")
        self._clear_cf_cache()
        self._floor_ceiling = value

    @property
    def adjust_floor_ceiling(self):
        """
        Whether to adjust floor and ceiling by indexation.
        """
        return self._adjust_floor_ceiling

    @adjust_floor_ceiling.setter
    def adjust_floor_ceiling(self, value):
        if not isinstance(value, bool):
            raise TypeError("adjust_floor_ceiling must be True or False.")
        self._clear_cf_cache()
        self._adjust_floor_ceiling = value

    @property
    def indexation(self) -> float:
        """
        Indexation rate for Minimum/Maximum annual withdrawal and Floor/Ceiling.

        Returns
        -------
        float
            Indexation rate.
        """
        return self._current_indexation()

    @indexation.setter
    def indexation(self, indexation: str | float | None) -> None:
        self._set_indexation(indexation)

    def _calculate_withdrawal_size(  # noqa: C901
        self, last_withdrawal: float, balance: float, number_of_periods: int
    ) -> float:
        """
        Calculate regular withdrawal size (Extra Withdrawals are not taken into account). Used in helpers.

        Parameters
        ----------
        last_withdrawal : float
            Withdrawal amount from the previous period.
        balance : float
            Current portfolio balance.
        number_of_periods : int
            Number of periods elapsed.

        Returns
        -------
        float
            Calculated withdrawal size.
        """
        # All values are positive
        withdrawal_size_by_percentage = balance * abs(self.percentage)
        if self.floor_ceiling is not None:
            floor, ceiling = self.floor_ceiling
            floor_indexed = (
                abs(last_withdrawal) * (1 + self.indexation) * (1 + floor)
                if self.adjust_floor_ceiling
                else abs(last_withdrawal) * (1 + floor)
            )
            ceiling_indexed = (
                abs(last_withdrawal) * (1 + self.indexation) * (1 + ceiling)
                if self.adjust_floor_ceiling
                else abs(last_withdrawal) * (1 + ceiling)
            )
        if self.min_max_annual_withdrawals is not None:
            min_withdrawal, max_withdrawal = self.min_max_annual_withdrawals
            min_indexed = (
                abs(min_withdrawal) * (1 + self.indexation) ** number_of_periods
                if self.adjust_min_max
                else abs(min_withdrawal)
            )
            max_indexed = (
                abs(max_withdrawal) * (1 + self.indexation) ** number_of_periods
                if self.adjust_min_max
                else abs(max_withdrawal)
            )
        # Chek what limitation is actual
        if self.floor_ceiling is not None and self.min_max_annual_withdrawals is not None:
            # Upper limit
            if ceiling_indexed > max_indexed:
                max_final = max_indexed
            elif min_indexed < ceiling_indexed <= max_indexed:
                max_final = ceiling_indexed
            else:
                # floor_indexed & ceiling_indexed = 0 for the first withdrawal (last_withdrawal = 0)
                max_final = max_indexed
            # Lower limit
            if floor_indexed > min_indexed:
                min_final = floor_indexed
            elif 0 < floor_indexed <= min_indexed:
                min_final = min_indexed
            else:
                # floor_indexed & ceiling_indexed = 0 for the first withdrawal (last_withdrawal = 0)
                min_final = min_indexed
        elif self.floor_ceiling is None and self.min_max_annual_withdrawals is not None:
            # print("ceiling is None")
            min_final = min_indexed
            max_final = max_indexed
        elif self.floor_ceiling is not None and self.min_max_annual_withdrawals is None:
            # print("min_max_annual_withdrawals is None")
            min_final = floor_indexed
            max_final = ceiling_indexed if ceiling_indexed != 0 else withdrawal_size_by_percentage
        else:
            # no limits
            min_final = -math.inf
            max_final = math.inf
        # Apply the limitation to the withdrawal
        if min_final <= withdrawal_size_by_percentage <= max_final:
            withdrawal = -withdrawal_size_by_percentage
            # print(f"withdrawal by percentage. Max: {max_final: .0f}, Min: {min_final: .0f}")
        elif withdrawal_size_by_percentage > max_final:
            withdrawal = -max_final
            # print(f"withdrawal by max_final. By percentage was {withdrawal_size_by_percentage: .0f}")
        elif withdrawal_size_by_percentage < min_final:
            withdrawal = -min_final
            # print(f"withdrawal by min_final. By percentage was {withdrawal_size_by_percentage: .0f}")
        else:
            raise ValueError("Wrong withdrawal size. Check the calculation.")
        return withdrawal


class CutWithdrawalsIfDrawdown(IndexationStrategy):
    """
    Withdrawal strategy that reduces the withdrawal amount if the portfolio drawdown exceeds a certain threshold.

    The reduction coefficients are defined in `crash_threshold_reduction` list of tuples.

    Parameters
    ----------
    parent : Portfolio or None, default None
        Omit for a standalone Monte Carlo forecast.
    frequency : str, optional
        Frequency of cash flows. Default is "year".
    initial_investment : float, optional
        Initial investment amount. Default is 1000.0.
    time_series_dic : dict, optional
        Dictionary with dates and cash flow values. Default is empty dict.
    time_series_discounted_values : bool, optional
        If True, values in time_series_dic are considered as discounted (PV). Default is False.
    amount : float, optional
        Regular withdrawal amount (negative value) before reduction. Default is 0.0.
        The frequency of withdrawals is determined by the `frequency` parameter.
    indexation : str or float, optional
        Annual effective rate for withdrawals. With no portfolio, None uses ``settings.DEFAULT_DISCOUNT_RATE``.
    crash_threshold_reduction : list[tuple[float, float]], optional
        List of tuples (threshold, reduction_coefficient).
        Example: [(0.20, 0.40)] means if drawdown > 20%, reduce withdrawal by 40%.
        Default is [(.20, .40), (.50, 1)].

    Examples
    --------
    >>> import matplotlib.pyplot as plt

    >>> pf = ok.Portfolio(
    ...     ["SPY.US", "BND.US"],
    ...     weights=[0.6, 0.4],
    ...     first_date="2010-01",
    ...     last_date="2024-10",
    ...     ccy="USD",
    ...     inflation=True,
    ... )
    >>> cwid = ok.CutWithdrawalsIfDrawdown(
    ...     parent=pf,
    ...     initial_investment=1_000_000,
    ...     frequency="year",
    ...     amount=-60_000,
    ...     indexation="inflation",
    ...     crash_threshold_reduction=[(0.10, 0.25), (0.20, 0.50), (0.35, 1)],
    ... )
    >>> pf.dcf.cashflow_parameters = cwid
    >>> pf.dcf.wealth_index(discounting="fv", include_negative_values=False).plot()
    >>> plt.show()
    """

    NAME = "CWD"

    def __init__(
        self,
        parent: core.Portfolio | None = None,
        frequency: str | None = "year",
        initial_investment: float = 1000.0,
        time_series_dic: dict | None = None,
        time_series_discounted_values: bool = False,
        amount: float = 0.0,
        indexation: str | float | None = None,
        crash_threshold_reduction: list[tuple[float, float]] | None = None,
    ) -> None:
        super().__init__(
            parent=parent,
            frequency=frequency,
            initial_investment=initial_investment,
            time_series_dic=time_series_dic,
            time_series_discounted_values=time_series_discounted_values,
            amount=amount,
            indexation=indexation,
        )
        self.portfolio = self.parent
        if crash_threshold_reduction is None:
            crash_threshold_reduction = [(0.20, 0.40), (0.50, 1)]
        self.crash_threshold_reduction = crash_threshold_reduction

    def __repr__(self) -> str:
        dic = {
            "Strategy name": self.NAME,
            "Portfolio symbol": getattr(self.parent, "symbol", "standalone"),
            "Cash flow initial investment": self.initial_investment,
            "Cash flow frequency": self.frequency,
            "Cash flow strategy": self.NAME,
            "Cash flow amount": self.amount,
            "Cash flow indexation": self.indexation,
            "Crash threshold reduction": self.crash_threshold_reduction,
        }
        return repr(pd.Series(dic))

    @property
    def amount(self):
        """
        Portfolio regular withdrawals size. Must be negative.
        Cash flow value is indexed each period by 'indexation'.

        The frequency of withdrawals or contributions is determined by the `frequency` parameter.

        Returns
        -------
        float
            Portfolio regular cash flow size.
        """
        return self._amount

    @amount.setter
    def amount(self, amount):
        self._clear_cf_cache()
        validators.validate_real("amount", amount)
        if abs(amount) > self.initial_investment:
            raise ValueError("It's not possible to withdraw more than the initial investment.")
        if amount > 0:
            raise ValueError("Amount must be negative or zero for withdrawals in CWD strategy.")
        self._amount = amount

    @property
    def crash_threshold_reduction(self) -> list[tuple[float, float]]:
        """
        List of tuples (threshold, reduction_coefficient) that define how much withdrawals are reduced
        based on the portfolio drawdown depth.

        Examples
        --------
        >>> strategy = ok.CutWithdrawalsIfDrawdown()
        >>> strategy.crash_threshold_reduction = [(0.05, 0.20), (0.10, 0.40), (0.20, 0.50), (0.30, 1.0)]
        >>> strategy.crash_threshold_reduction
        [(0.05, 0.2), (0.1, 0.4), (0.2, 0.5), (0.3, 1.0)]

        If drawdown is 5%, reduce withdrawal by 20%; if 10%, reduce by 40%; if 20%, reduce by 50%.
        If drawdown is 30% or more, withdrawals stop entirely (100% reduction).
        """
        return self._crash_threshold_reduction

    @crash_threshold_reduction.setter
    def crash_threshold_reduction(self, value: list[tuple[float, float]]) -> None:
        rules = self.make_series_from_list(value)
        for threshold, reduction in rules.items():
            validators.validate_real("threshold", threshold)
            validators.validate_real("reduction", reduction)
            if not 0 < threshold < 1:
                raise ValueError("crash_threshold_reduction first values (threshold) must be in the interval (0, 1).")
            if not 0 <= reduction <= 1:
                raise ValueError("crash_threshold_reduction second values (reductiuon) must be in the interval [0, 1].")
        self._clear_cf_cache()
        self._crash_threshold_reduction_series = rules
        self._crash_threshold_reduction = value
        self._applied_rules = tuple(value)

    def _refresh_schedules(self) -> None:
        super()._refresh_schedules()
        rules = self.crash_threshold_reduction
        if tuple(rules) != self._applied_rules:
            try:
                self.crash_threshold_reduction = rules
            except (TypeError, ValueError, OverflowError):
                self._crash_threshold_reduction = list(self._applied_rules)
                raise

    def _calculate_withdrawal_size(self, drawdown: float, withdrawal_without_drawdowns: float) -> float:
        """
        Calculate regular withdrawal size (Extra Withdrawals are not taken into account). Used in helpers.

        Parameters
        ----------
        drawdown : float
            Current portfolio drawdown (negative value).
        withdrawal_without_drawdowns : float
            Withdrawal amount calculated without considering drawdowns.

        Returns
        -------
        float
            Calculated withdrawal size.
        """
        withdrawal = abs(withdrawal_without_drawdowns)
        for threshold, reduction in self._crash_threshold_reduction_series.items():
            if abs(drawdown) >= threshold:
                withdrawal *= 1 - reduction
                break
        return -withdrawal

    def make_series_from_list(self, l: list[tuple[float, float]]) -> pd.Series:  # noqa: E741
        """
        Convert list of tuples to pandas Series.

        Parameters
        ----------
        l : list[tuple[float, float]]
            List of tuples.

        Returns
        -------
        pd.Series
            Series with threshold as index and reduction as value.
        """
        indices = [abs(index) for index, _ in l]
        values = [abs(value) for _, value in l]
        crash_series = pd.Series(values, index=indices)
        return crash_series.sort_index(ascending=False)
