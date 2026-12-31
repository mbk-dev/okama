import time  # noqa: I001
import itertools
from functools import wraps
from typing import Any
from collections.abc import Callable, Iterator

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from matplotlib.axes import Axes

from scipy.optimize import OptimizeResult, minimize

from okama.custom_asset import CustomAsset
from okama import asset_list, settings
from okama.common.helpers import helpers
from okama.common.helpers.rebalancing import Rebalance
from okama.frontier.errors import (
    FrontierInfeasibleTargetError,
    FrontierSolverError,
    InsufficientFrontierHistoryError,
)

import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _optimizer_scope(method: Callable[..., Any]) -> Callable[..., Any]:
    """Check mutable inputs once at the boundary of a nested numerical calculation."""

    @wraps(method)
    def calculate(self: "EfficientFrontier", *args: Any, **kwargs: Any) -> Any:
        depth = getattr(self, "_optimizer_depth", 0)
        if depth == 0:
            self._prepare_optimizer_inputs()
        self._optimizer_depth = depth + 1
        try:
            return method(self, *args, **kwargs)
        finally:
            self._optimizer_depth = depth

    return calculate


class EfficientFrontier(asset_list.AssetList):
    """
    Efficient Frontier with multi-period optimization.

    In multi-period optimization, portfolios are rebalanced according to a rebalancing strategy.

    Rebalancing is the process by which an investor restores a portfolio to its target allocation
    by selling and buying assets. After rebalancing, the portfolio assets have their target weights.

    Parameters
    ----------
    assets : list[str]
        List of assets. Could include tickers or asset-like objects (`Asset`, `CustomAsset`, `Portfolio`).
        Must contain at least two assets.

    first_date : str, default None
        First date of monthly return time series.
        If None the first date is calculated automatically as the oldest available date for the listed assets.

    last_date : str, default None
        Last date of monthly return time series.
        If None the last date is calculated automatically as the newest available date for the listed assets.

    ccy : str, default 'USD'
        Base currency for the list of assets. All risk metrics and returns are adjusted to the base currency.

    bounds : tuple[tuple[float, float], ...] or None, default None
        Bounds for asset weights. Each asset weight is constrained within the corresponding (min, max) pair.
        For example, `((0.0, 0.5), (0.0, 1.0))` restricts the first asset to [0%, 50%] and leaves the second
        asset unconstrained.

    inflation : bool, default False
        Defines whether to take inflation data into account in the calculations.
        Including inflation could limit available data (`first_date`, `last_date`) as the inflation data is
        usually published with a one-month delay.

    rebalancing_strategy : Rebalance, default Rebalance(period='year')
        Rebalancing strategy used to generate portfolio return series during optimization.
        Only `rebalancing_strategy.period` is used; `abs_deviation` and `rel_deviation` are ignored.

    n_points : int, default 20
        Number of points in the Efficient Frontier.

    full_frontier : bool, default True
        Defines whether to show the full Efficient Frontier or only its upper part.
        If 'False' Efficient Frontier has only the points with the return above Global Minimum Volatility (GMV) point.

    verbose : bool, default False
        If verbose=True calculates elapsed time for each point and the total elapsed time.

    ticker_names : bool, default True
        Defines whether to include full names of assets in the optimization report or only tickers.

    Notes
    -----
    For classic single-period (monthly rebalanced, constant-weight) optimization, use `EfficientFrontierSingle`.
    """

    _FTOL = (1e-06, 1e-05, 1e-3, 1e-02)  # possible tolerance values for the optimizer

    def __init__(
        self,
        assets: list[str | type | CustomAsset] | None = None,
        *,
        first_date: str | None = None,
        last_date: str | None = None,
        ccy: str = "USD",
        bounds: tuple[tuple[float, ...], ...] | None = None,
        inflation: bool = False,
        full_frontier: bool = True,
        rebalancing_strategy: Rebalance = Rebalance(period="year"),  # noqa: B008
        n_points: int = 20,
        verbose: bool = False,
        ticker_names: bool = True,
    ):
        if len(assets) < 2:
            raise ValueError("The number of symbols cannot be less than two")
        super().__init__(
            assets=assets,
            first_date=first_date,
            last_date=last_date,
            ccy=ccy,
            inflation=inflation,
        )

        self._bounds = None
        self.bounds = bounds
        self.rebalancing_strategy = rebalancing_strategy
        self.n_points = n_points
        self.ticker_names = ticker_names
        self.verbose = verbose
        self.full_frontier = full_frontier
        self._ef_points = pd.DataFrame(dtype=float)
        self._mdp_points = pd.DataFrame(dtype=float)
        self._ror_cache: dict[tuple, pd.Series] = {}  # Cache for portfolio return time series by weights

    def __repr__(self):
        dic = {
            "symbols": self.symbols,
            "currency": self._currency.ticker,
            "first_date": self.first_date.strftime("%Y-%m"),
            "last_date": self.last_date.strftime("%Y-%m"),
            "period_length": self._pl_txt,
            "rebalancing_period": self.rebalancing_strategy.period,
            "rebalancing_abs_deviation": self.rebalancing_strategy.abs_deviation,
            "rebalancing_rel_deviation": self.rebalancing_strategy.rel_deviation,
            "bounds": self.bounds,
            "inflation": self.inflation if hasattr(self, "inflation") else "None",
            "n_points": self.n_points,
        }
        return repr(pd.Series(dic))

    @property
    def bounds(self) -> tuple[tuple[float, ...], ...]:
        """
        Return bounds for the assets weights.

        Bounds are used in optimization. Each asset can have weights limitation from 0 to 1.0.

        If an asset has limitation for 10 to 20% bounds are defined as (0.1, 0.2).
        bounds = ((0, .5), (0, 1)) shows that in Portfolio with two assets first one has weight limitations
        from 0 to 50%. The second asset has no limitations.

        Returns
        -------
        tuple of ((float, float),...)
            Weights bounds used for portfolio optimization.

        Examples
        --------
        >>> two_assets = ok.EfficientFrontierSingle(["SPY.US", "AGG.US"])
        >>> two_assets.bounds
        ((0.0, 1.0), (0.0, 1.0))

        By default there are no limitations for assets weights.
        Bounds can be set for a Efficient Frontier object.

        >>> two_assets.bounds = ((0.5, 0.9), (0, 1.0))

        Now the optimization is bounded (SPY has weights limits from 50 to 90%).
        """
        return self._bounds

    @bounds.setter
    def bounds(self, bounds):
        self._ef_points = pd.DataFrame(dtype=float)
        self._mdp_points = pd.DataFrame(dtype=float)

        if bounds:
            if len(bounds) != len(self.symbols):
                raise ValueError(
                    f"The number of symbols ({len(self.symbols)}) "
                    f"and the length of bounds ({len(bounds)}) should be equal."
                )
            self._bounds = bounds
        else:
            self._bounds = ((0.0, 1.0),) * len(self.symbols)  # an N-tuple of 2-tuples

    @property
    def n_points(self) -> int:
        """
        Return or set number of points in the Efficient Frontier.

        Returns
        -------
        int
            Number of points in the Efficient Frontier.

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "BND.US"])
        >>> frontier.n_points  # default number of points
        20
        """
        return self._n_points

    @n_points.setter
    def n_points(self, n_points: int):
        if not isinstance(n_points, int):
            raise ValueError("n_points should be an integer")
        if n_points <= 0:
            raise ValueError("n_points should be greater than zero")
        self._clear_cache()
        self._n_points = n_points

    def _clear_cache(self):
        self._ef_points = pd.DataFrame(dtype=float)  # renew EF points DataFrame
        self._mdp_points = pd.DataFrame(dtype=float)  # renew MDP points DataFrame
        self._ror_cache = {}  # clear portfolio return time series cache
        self._optimizer_input = None
        self._prepared_ror = None
        self.__dict__.pop("_global_max_return_portfolio_weights", None)

    def _optimizer_settings(self) -> tuple:
        """Capture the effective inputs to numerical tables, excluding rendering settings."""
        return (
            tuple(tuple(bound) for bound in self.bounds),
            self.rebalancing_strategy.period,
            self.n_points,
            self.full_frontier,
            tuple(self._asset_labels(self._labels_mode)),
            self.first_date,
            self.last_date,
            settings._MONTHS_PER_YEAR,
            self._FTOL,
        )

    def _prepare_optimizer_inputs(self) -> None:
        """Reuse a single prepared snapshot; never scan the frame inside trial callbacks."""
        ror = self.assets_ror
        values = ror.to_numpy(copy=False)
        # Wide fragmented pandas blocks reduce differently after consolidation.
        # Two-asset sums have only one addition and retain the original order.
        # Use public memory-sharing checks, without depending on pandas internals.
        shared = not ror.empty and np.shares_memory(values, ror.iloc[:, 0].to_numpy(copy=False))
        configuration = (*self._optimizer_settings(), values.strides, shared)
        previous = getattr(self, "_optimizer_input", None)
        if (
            previous is not None
            and previous[0] == configuration
            and previous[1].equals(ror)
            and previous[1].index.identical(ror.index)
            and previous[1].columns.identical(ror.columns)
        ):
            return
        self._clear_cache()
        snapshot = ror.copy(deep=True)
        self._optimizer_input = (configuration, snapshot)
        # Custom frontier classes can supply different calculation semantics.
        if type(self) is EfficientFrontier and (shared or ror.shape[1] == 2):
            self._prepared_ror = Rebalance(period=self.rebalancing_strategy.period)._prepare_ef_data(ror)

    @_optimizer_scope
    def _get_portfolio_ror_ts(self, weights: np.ndarray) -> pd.Series:
        """
        Get portfolio return time series with caching based on weights.

        This method caches the results of portfolio return calculations to avoid
        redundant computations during optimization when the same weights are evaluated
        multiple times (e.g., in objective function and constraints).

        Parameters
        ----------
        weights : np.ndarray
            Portfolio weights for each asset.

        Returns
        -------
        pd.Series
            Monthly rate of return time series for the rebalanced portfolio.
        """
        # Round weights to avoid floating point precision issues in cache keys
        weights_key = tuple(np.round(weights, decimals=10))

        if weights_key not in self._ror_cache:
            prepared = self._prepared_ror
            # Preserve the original strided row dot product for SLSQP differences.
            values = (
                None
                if prepared is None
                else prepared.return_ror_single(np.asarray(weights), self.assets_ror.iloc[0] @ weights)
            )
            if values is None:
                rebalance = Rebalance(period=self.rebalancing_strategy.period)
                result = rebalance.return_ror_ts_ef(weights, self.assets_ror)
            else:
                result = pd.Series(values, index=self.assets_ror.index)
            self._ror_cache[weights_key] = result

        return self._ror_cache[weights_key]

    @property
    def rebalancing_strategy(self) -> Rebalance:
        """
        Rebalancing strategy used to compute portfolio return series during optimization.

        Only `rebalancing_strategy.period` is used in the optimization; `abs_deviation` and `rel_deviation`
        are ignored.

        Returns
        -------
        Rebalance
            Rebalancing strategy.

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "BND.US"])
        >>> frontier.rebalancing_strategy.period
        'year'

        >>> frontier.rebalancing_strategy = ok.Rebalance(period="none")
        """
        return self._rebalancing_strategy

    @rebalancing_strategy.setter
    def rebalancing_strategy(self, rebalancing_strategy: Rebalance):
        if isinstance(rebalancing_strategy, Rebalance):
            if rebalancing_strategy.abs_deviation is not None or rebalancing_strategy.rel_deviation is not None:
                logger.warning(
                    "Absolute and relative constraints (abs_deviation, rel_deviation) are not considered "
                    "during portfolio optimization. Only the rebalancing period is used."
                )
            self._clear_cache()
            self._rebalancing_strategy = rebalancing_strategy
        else:
            raise ValueError("rebalancing_strategy must be of type Rebalance")

    @property
    def ticker_names(self) -> bool:
        """Legacy flag: True shows tickers, False shows full names."""
        return self._labels_mode == "ticker"

    @ticker_names.setter
    def ticker_names(self, tickers: bool) -> None:
        if not isinstance(tickers, bool):
            raise ValueError("tickers should be True or False")
        self._labels_mode = self._labels_mode_from_bool(tickers)

    @property
    def labels(self) -> str:
        """Label mode for reports/charts: 'ticker', 'name' or 'local_name'."""
        return self._labels_mode

    @labels.setter
    def labels(self, mode: str) -> None:
        if mode not in ("ticker", "name", "local_name"):
            raise ValueError("labels must be 'ticker', 'name' or 'local_name'.")
        self._labels_mode = mode

    @property
    def verbose(self):
        """
        Return or set whether to show technical information during the optimization.

        Returns
        -------
        bool
        """
        return self._verbose

    @verbose.setter
    def verbose(self, verbose: bool):
        if not isinstance(verbose, bool):
            raise ValueError("verbose should be True or False")
        self._clear_cache()
        self._verbose = verbose

    @_optimizer_scope
    def get_most_diversified_portfolio(
        self,
        target_return: float | None = None,
    ) -> dict[str, float]:
        """
        Calculate assets weights and portfolio metrics for the most diversified portfolio within bounds.

        The most diversified portfolio is defined as the portfolio with the maximum Diversification Ratio.

        Parameters
        ----------
        target_return : float, default None
            Target Compound Annual Growth Rate (CAGR) for the portfolio. If provided, the optimizer searches for a
            portfolio with the target CAGR and the maximum Diversification Ratio. If None, the global most diversified
            portfolio is returned.

        Returns
        -------
        dict[str, float]
            Mapping with asset weights (keys are tickers or asset names depending on `ticker_names`) and portfolio
            metrics: 'CAGR', 'Risk', and 'Diversification ratio'.

        Raises
        ------
        FrontierInfeasibleTargetError
            If the requested target is outside a proven bound on returns.
        FrontierSolverError
            If the optimizer cannot find a verified portfolio.

        Examples
        --------
        >>> ls4 = ["SPY.US", "AGG.US", "VNQ.US", "GLD.US"]
        >>> x = ok.EfficientFrontier(assets=ls4, ccy="USD", last_date="2021-12")
        >>> x.get_most_diversified_portfolio()  # get a global most diversified portfolio
        {'SPY.US': 0.19612726258395477,
        'AGG.US': 0.649730553241489,
        'VNQ.US': 0.020096313783052246,
        'GLD.US': 0.13404587039150392,
        'CAGR': 0.062355715886719176,
        'Risk': 0.05510135025563423,
        'Diversification ratio': 1.5665720501693001}

        It is possible to get the most diversified portfolio for a given target CAGR.

        >>> abs(x.get_most_diversified_portfolio(target_return=0.08)["CAGR"] - 0.08) <= 1e-6
        True
        """
        if target_return is not None and not np.isfinite(target_return):
            raise ValueError("Target CAGR must be finite.")

        ror = self.assets_ror
        n = ror.shape[1]
        assets_annualized_risk = helpers.Float.annualize_risk(ror.std(), ror.mean())
        # Extreme asset volatility can make SLSQP steps overshoot the global maximum.
        scale = max(1.0, assets_annualized_risk.max()) if target_return is None else 1.0

        def objective(weights: np.ndarray) -> float:
            portfolio_ror = self._get_portfolio_ror_ts(weights)
            return (
                -(weights @ assets_annualized_risk)
                / scale
                / helpers.Float.annualize_risk(portfolio_ror.std(), portfolio_ror.mean())
            )

        constraints = ({"type": "eq", "fun": lambda weights: weights.sum() - 1},)
        if target_return is not None:
            constraints += ({"type": "eq", "fun": lambda weights: target_return - self._get_cagr(weights)},)

        def solve(start: np.ndarray) -> np.ndarray | None:
            result = minimize(
                objective,
                start,
                method="SLSQP",
                options={"disp": False, "ftol": 1e-6 / scale},
                constraints=constraints,
                bounds=self.bounds,
            )
            return result.x if self._is_target_solution(result, target_return) else None

        weights = solve(np.repeat(1 / n, n))
        if target_return is None:
            # Use the same verified starts regardless of whether the MDP line is cached.
            candidates = (weights, solve(self.gmv_annual_weights))
            weights = min((w for w in candidates if w is not None), key=objective, default=None)
        elif weights is None:
            weights = self._retry_mdp_target(target_return, solve)

        if weights is None:
            raise FrontierSolverError(f"No verified MDP for target CAGR {target_return}.")

        portfolio_ror = self._get_portfolio_ror_ts(weights)
        risk = helpers.Float.annualize_risk(portfolio_ror.std(), portfolio_ror.mean())
        cagr = self._get_cagr(weights)
        if risk <= 0:
            raise FrontierSolverError(f"No positive MDP risk for target CAGR {target_return}.")
        ratio = (weights @ assets_annualized_risk) / risk
        if not np.isfinite([risk, cagr, ratio]).all():
            raise FrontierSolverError(f"No finite MDP metrics for target CAGR {target_return}.")
        point = dict(zip(self._asset_labels(self._labels_mode), weights, strict=True))
        point["CAGR"] = cagr
        point["Risk"] = risk
        point["Diversification ratio"] = ratio
        return point

    def _retry_mdp_target(self, target: float, solve: Callable[[np.ndarray], np.ndarray | None]) -> np.ndarray | None:
        """Recover a corner or retry the MDP solve from a portfolio that reaches the target."""
        corner = self._single_asset_corner_portfolio(target)
        if corner is not None and abs(self._get_cagr(corner["Weights"]) - target) <= self._FTOL[0]:
            return corner["Weights"]
        if self._target_outside_return_envelope(target):
            raise FrontierInfeasibleTargetError(f"Target CAGR {target} is infeasible.")
        try:
            seed = self.minimize_risk(target)["Weights"]
        except FrontierSolverError as error:
            raise FrontierSolverError(f"No verified MDP for target CAGR {target}.") from error
        return solve(seed)

    def _target_outside_return_envelope(self, target: float) -> bool:
        """Bound long-only CAGR by the per-month extremes of asset returns."""
        returns = self.assets_ror.to_numpy(dtype=float, na_value=np.nan)
        if any(low < 0 for low, _ in self.bounds) or not returns.size:
            return False
        if not np.isfinite(returns).all() or returns.min() <= -1:
            return False
        # Positive asset growth factors keep the effective weights nonnegative between rebalances.
        extremes = np.stack([returns.min(axis=1), returns.max(axis=1)])
        with np.errstate(over="ignore"):
            lower, upper = np.expm1(np.log1p(extremes).mean(axis=1) * settings._MONTHS_PER_YEAR)
        return bool(target < lower - self._FTOL[0] or target > upper + self._FTOL[0])

    @_optimizer_scope
    def get_tangency_portfolio(self, rf_return: float = 0, rate_of_return: str = "cagr") -> dict:
        """
        Calculate asset weights, risk and return values for tangency portfolio within given bounds.

        Tangency portfolio or Maximum Sharpe Ratio (MSR) is the point on the Efficient Frontier where
        Sharpe Ratio reaches its maximum.

        The Sharpe ratio is the average annual return in excess of the risk-free rate
        per unit of risk (annualized standard deviation).

        Bounds are defined with 'bounds' property.

        Parameters
        ----------
        rf_return : float, default 0
            Risk-free rate of return.

        rate_of_return : {'cagr', 'mean_return'}, default 'cagr'
            Return definition used to calculate Sharpe ratio.

            - 'cagr': Compound Annual Growth Rate.
            - 'mean_return': Arithmetic mean return (annualized).

        Returns
        -------
        dict
             Weights of assets, risk and return of the tangency portfolio.

        Examples
        --------
        >>> three_assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> ef = ok.EfficientFrontier(assets=three_assets, ccy="USD", last_date="2022-06")
        >>> msr = ef.get_tangency_portfolio(rf_return=0.03)  # risk free rate of return is 3%
        >>> msr
        {'Weights': array([0.47687653, 0.25779952, 0.26532395]),
        'Rate_of_return': 0.07759168028010821,
        'Risk': 0.0959884843475395}

        To calculate tangency portfolio parameters for arithmetic mean set rate_of_return='mean_return':

        >>> msr_mean = ef.get_tangency_portfolio(rate_of_return="mean_return", rf_return=0.03)
        >>> msr_mean
        {'Weights': array([0.61143897, 0.00159518, 0.38696585]),
        'Rate_of_return': 0.09876868143927053,
        'Risk': 0.12609086541280776}
        """
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)

        def of_arithmetic_mean(w):
            # Sharpe ratio with arithmetic mean
            portfolio_ror = self._get_portfolio_ror_ts(w)
            mean_return_monthly = portfolio_ror.mean()
            risk_monthly = portfolio_ror.std()
            of_arithmetic_mean.rate_of_return = helpers.Float.annualize_return(mean_return_monthly)
            of_arithmetic_mean.risk = helpers.Float.annualize_risk(risk_monthly, mean_return_monthly)
            return -(of_arithmetic_mean.rate_of_return - rf_return) / of_arithmetic_mean.risk

        def of_geometric_mean(w):
            # Sharpe ratio with CAGR
            portfolio_ror = self._get_portfolio_ror_ts(w)
            mean_return_monthly = portfolio_ror.mean()
            of_geometric_mean.rate_of_return = helpers.Frame.get_cagr(portfolio_ror)
            # Risk
            risk_monthly = portfolio_ror.std()
            of_geometric_mean.risk = helpers.Float.annualize_risk(risk_monthly, mean_return_monthly)
            return -(of_geometric_mean.rate_of_return - rf_return) / of_geometric_mean.risk

        if rate_of_return.lower() in {"cagr", "mean_return"}:
            rate_of_return = rate_of_return.lower()
        else:
            raise ValueError("rate_of_return must be 'cagr' or 'mean_return'")

        objective_function = of_geometric_mean if rate_of_return == "cagr" else of_arithmetic_mean
        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        weights = minimize(
            objective_function,
            init_guess,
            method="SLSQP",
            options={"disp": False},
            constraints=(weights_sum_to_1,),
            bounds=self.bounds,
        )
        if weights.success:
            return {
                "Weights": weights.x,
                "Rate_of_return": objective_function.rate_of_return,
                "Risk": objective_function.risk,
            }
        else:
            raise RuntimeError("No solutions were found")

    @property
    @_optimizer_scope
    def gmv_monthly_weights(self) -> np.ndarray:
        """
        Calculate asset weights of the Global Minimum Volatility (GMV) portfolio. The objective function is
        monthly risk (standard deviation of return).

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        Along the Efficient Frontier, the left-most point is a portfolio with minimum risk when compared to
        all possible portfolios of risky assets.

        Returns
        -------
        numpy.ndarray
            GMV portfolio assets weights.

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "AGG.US"])
        >>> frontier.gmv_monthly_weights
        array([0.0578446, 0.9421554])
        """
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)

        # Set the objective function
        def objective_function(w):
            risk = self._get_portfolio_ror_ts(w).std()
            return risk

        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        weights = minimize(
            objective_function,
            init_guess,
            method="SLSQP",
            options={"disp": False},
            constraints=(weights_sum_to_1,),
            bounds=self.bounds,
        )
        return weights.x

    @property
    @_optimizer_scope
    def gmv_annual_weights(self) -> np.ndarray:
        """
        Calculate asset weights of the Global Minimum Volatility (GMV) portfolio. The objective function is
        annualized risk (standard deviation of return).

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        Along the Efficient Frontier, the left-most point is a portfolio with minimum risk when compared to
        all possible portfolios of risky assets.

        Returns
        -------
        numpy.ndarray
            GMV portfolio assets weights.

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "AGG.US"])
        >>> frontier.gmv_monthly_weights
        array([0.05373824, 0.94626176])
        """
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)

        # Set the objective function
        def objective_function(w):
            ts = self._get_portfolio_ror_ts(w)
            mean_return = ts.mean()
            risk = ts.std()
            return helpers.Float.annualize_risk(risk=risk, mean_return=mean_return)

        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        weights = minimize(
            objective_function,
            init_guess,
            method="SLSQP",
            options={"disp": False},
            constraints=(weights_sum_to_1,),
            bounds=self.bounds,
        )
        return weights.x

    @_optimizer_scope
    def _get_gmv_monthly(self) -> tuple[float, float]:
        """
        Calculate the risk and geometric mean of the Global Minimum Volatility portfolio.

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        """
        ts = self._get_portfolio_ror_ts(self.gmv_monthly_weights)
        geometric_mean_return = (ts.add(1.0).prod()) ** (1 / ts.shape[0]) - 1.0
        return ts.std(), geometric_mean_return

    @property
    @_optimizer_scope
    def gmv_annual_values(self) -> tuple[float, float]:
        """
        Calculate the annualized risk (standard deviation) and CAGR of the Global Minimum Volatility portfolio.

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        Compound annual growth rate (CAGR) is the rate of return that would be required for an investment to grow from
        its initial to its final value, assuming all incomes were reinvested.

        Returns
        -------
        tuple
            Annualized value of risk (standard deviation),
            Compound annual growth rate (CAGR)
            for Global Minimum Volatility portfolio (GMV).

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "AGG.US"])
        >>> frontier.gmv_annual_values
        (0.03695845106087943, 0.04418318557516887)
        """
        returns = self._get_portfolio_ror_ts(self.gmv_annual_weights)
        return (
            helpers.Float.annualize_risk(returns.std(), returns.mean()),
            (returns + 1.0).prod() ** (settings._MONTHS_PER_YEAR / returns.shape[0]) - 1.0,
        )

    @property
    @_optimizer_scope
    def global_max_return_portfolio(self) -> dict:
        """
        Find a portfolio with global max CAGR.

        Compound annual growth rate (CAGR) is the rate of return that would be required for an investment to grow from
        its initial to its final value, assuming all incomes were reinvested.

        Optimize CAGR directly to avoid large accumulated returns on long histories.
        Compare verified solutions with feasible starts, including single-asset
        portfolios when allowed by the bounds.

        Raises
        ------
        FrontierSolverError
            If no optimization succeeds with feasible weights and finite metrics.

        Returns
        -------
        dict
            Weights of assets, CAGR, annualized risk, monthly risk.

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "AGG.US"])
        >>> frontier.global_max_return_portfolio
        {'Weights': array([1., 0.]), 'CAGR': 0.10797159166196812, 'Risk': 0.1583011735798155, 'Risk_monthly': 0.0410282468594492}
        """

        def objective(weights: np.ndarray) -> float:
            return -self._get_cagr(weights)

        corners = list(self._bounded_starts())
        # The centroid is feasible even when the bounds rule out equal weights.
        starts = (np.mean(corners, axis=0), max(corners, key=self._get_cagr))
        solutions = []
        for start in starts:
            result = minimize(
                objective,
                start,
                method="SLSQP",
                options={"maxiter": 100, "ftol": 1e-10},
                constraints=({"type": "eq", "fun": lambda weights: weights.sum() - 1},),
                bounds=self.bounds,
            )
            if self._is_target_solution(result, None):
                solutions.append(result.x)
        if not solutions:
            raise FrontierSolverError("No verified maximum-return portfolio.")

        weights = max((*starts, *solutions), key=self._get_cagr)
        returns = self._get_portfolio_ror_ts(weights)
        cagr = self._get_cagr(weights)
        monthly_risk = returns.std()
        risk = helpers.Float.annualize_risk(monthly_risk, returns.mean())
        if not np.isfinite([cagr, monthly_risk, risk]).all():
            raise FrontierSolverError("Non-finite maximum-return portfolio metrics.")
        return {"Weights": weights, "CAGR": cagr, "Risk": risk, "Risk_monthly": monthly_risk}

    @_optimizer_scope
    def _get_cagr(self, weights: np.ndarray) -> float:
        ts = self._get_portfolio_ror_ts(weights)
        acc_return = (ts + 1.0).prod() - 1.0
        return (1.0 + acc_return) ** (settings._MONTHS_PER_YEAR / ts.shape[0]) - 1.0

    @_optimizer_scope
    def minimize_risk(self, target_value: float) -> dict[str, float]:
        """
        Calculate the portfolio properties to minimize annualized risk at the target CAGR.

        This method finds the portfolio weights that minimize the annualized risk (standard deviation)
        while achieving a specified target Compound Annual Growth Rate (CAGR).

        The optimization is performed for a rebalanced portfolio over the period from 'first_date' to 'last_date'.
        CAGR is the rate of return required for an investment to grow from its initial to its final value,
        assuming all incomes were reinvested.

        Parameters
        ----------
        target_value : float
            Target Compound Annual Growth Rate (CAGR) for the portfolio.
            Should be a decimal value (e.g., 0.107 for 10.7% annual return).

        Returns
        -------
        dict
            Dictionary containing:
            - Asset weights (one key per asset symbol or name)
            - 'CAGR': Target CAGR value
            - 'Risk': Minimized annualized risk (standard deviation)
            - 'Weights': Array of optimal weights
            - 'iterations': Number of optimization iterations performed

        Raises
        ------
        FrontierSolverError
            If no verified solution is found for the given target CAGR value.

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "AGG.US"])
        >>> point = frontier.minimize_risk(0.08)
        >>> round(point["CAGR"], 2)
        0.08
        """

        n = self.assets_ror.shape[1]  # number of assets

        # Multi-start initial guesses. A single equal-weights start makes SLSQP settle in a
        # high-risk basin near the minimum-variance corner when the lowest-risk asset is not
        # the lowest-CAGR asset, missing the true (lower-risk) single-asset solution. Adding the
        # minimum-variance asset vertex as a start lets the optimizer reach that corner.
        lows = np.array([lo for lo, _ in self.bounds])
        highs = np.array([hi for _, hi in self.bounds])
        if lows.sum() > 1 + 1e-12 or highs.sum() < 1 - 1e-12:
            raise FrontierSolverError(f"No solution found for target CAGR value: {target_value}.")
        asset_risk = helpers.Float.annualize_risk(self.assets_ror.std(), self.assets_ror.mean())
        min_variance_vertex = np.zeros(n)
        min_variance_vertex[self.assets_ror.columns.get_loc(asset_risk.idxmin())] = 1.0
        init_guesses = [np.repeat(1 / n, n), min_variance_vertex]
        if self._max_ratio_asset_right_to_max_cagr is not None:
            min_ratio_vertex = np.zeros(n)
            min_ratio_vertex[self._min_ratio_asset["list_position"]] = 1.0
            init_guesses.append(min_ratio_vertex)
        init_guesses = [np.clip(ig, lows, highs) for ig in init_guesses]

        def objective_function(w):
            # annual risk
            ts = self._get_portfolio_ror_ts(w)
            risk_monthly = ts.std()
            objective_function.mean_return = ts.mean()
            return helpers.Float.annualize_risk(risk_monthly, objective_function.mean_return)

        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        cagr_is_target = {
            "type": "eq",
            "fun": lambda weights: target_value - self._get_cagr(weights),
        }

        best = None
        for init_guess in init_guesses:
            candidate = minimize(
                objective_function,
                init_guess,
                method="SLSQP",
                options={
                    "disp": False,
                    "maxiter": 80,
                    "ftol": self._FTOL[0],
                },
                constraints=(weights_sum_to_1, cagr_is_target),
                bounds=self.bounds,
            )
            if self._is_target_solution(candidate, target_value) and (best is None or candidate.fun < best.fun):
                best = candidate

        # Corner guard: when the target CAGR equals a single asset's own CAGR (e.g. the
        # leftmost frontier point, whose target is the minimum asset CAGR), the 100%
        # single-asset portfolio is feasible and is a valid minimum-risk candidate, while
        # SLSQP started away from this vertex of the bounds can fail to converge to it
        # (drifting to a neighbouring asset whose CAGR misses the equality target and
        # returning no solution). This mirrors the corner guard in _maximize_risk.
        corner = self._single_asset_corner_portfolio(target_value)
        if corner is not None and (best is None or corner["Risk"] < best.fun):
            return corner

        if best is None:
            raise FrontierSolverError(f"No solution found for target CAGR value: {target_value}.")

        # Recompute the mean return for the selected (best) weights, as objective_function
        # caches it as a side effect of the most recent evaluation.
        mean_return = self._get_portfolio_ror_ts(best.x).mean()
        asset_labels = self._asset_labels(self._labels_mode)
        point = dict(zip(asset_labels, best.x))  # noqa: B905
        point["CAGR"] = target_value
        point["Mean return"] = mean_return * settings._MONTHS_PER_YEAR
        point["Risk"] = best.fun
        point["Weights"] = best.x
        # SciPy skips iteration when every bound is fixed.
        point["iterations"] = best.get("nit", 0)
        return point

    @_optimizer_scope
    def _maximize_risk(self, target_return: float) -> dict[str, float]:
        """
        Calculate the portfolio properties to maximize annualized value of risk at the target CAGR.

        The objective function is Annualized risk (standard deviation) for rebalanced portfolio time series
        for the period from 'first_date' to 'last_date'.

        Parameters
        ----------
        target_return : float
            Target CAGR value

        Returns
        -------
        dict
            Weights of assets, CAGR, annualized risk and technical optimization parameters.
        """
        n = self.assets_ror.shape[1]  # number of assets

        def objective_function(w):
            # annual risk
            ts = self._get_portfolio_ror_ts(w)
            risk_monthly = ts.std()
            objective_function.mean_return = ts.mean()
            result = -helpers.Float.annualize_risk(risk_monthly, objective_function.mean_return)
            return result

        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        cagr_is_target = {
            "type": "eq",
            "fun": lambda weights: target_return - self._get_cagr(weights),
        }

        constraints = [weights_sum_to_1, cagr_is_target]

        # Prepare initial guess hints
        init_guesses = {}

        # Hint 1: max ratio asset
        if self._max_ratio_asset_right_to_max_cagr:
            init_guess_1 = np.repeat(0, n)
            init_guess_1[self._max_ratio_asset_right_to_max_cagr["list_position"]] = 1.0
            init_guesses["max_ratio_asset_right_to_max_cagr"] = init_guess_1

        # Hint 2: Global max return portfolio
        if hasattr(self, "_global_max_return_portfolio_weights"):
            init_guesses["global_max_return_portfolio"] = self._global_max_return_portfolio_weights.copy()
        else:
            global_max = self.global_max_return_portfolio
            init_guesses["global_max_return_portfolio"] = global_max["Weights"].copy()
            self._global_max_return_portfolio_weights = global_max["Weights"].copy()  # caching result

        solution = None
        for init_guess_key, init_guess_value in init_guesses.items():
            weights = minimize(
                objective_function,
                init_guess_value,
                method="SLSQP",
                options={
                    "disp": False,
                    "ftol": self._FTOL[0],
                    "maxiter": 80,
                },
                constraints=constraints,
                bounds=self.bounds,
            )

            # Calculate points of EF given optimal weights
            if self._is_target_solution(weights, target_return):
                asset_labels = self._asset_labels(self._labels_mode)
                solution = dict(zip(asset_labels, weights.x))  # noqa: B905
                solution["CAGR"] = target_return
                solution["Mean return"] = objective_function.mean_return * settings._MONTHS_PER_YEAR
                solution["Risk"] = -weights.fun
                solution["Weights"] = weights.x
                solution["iterations"] = weights.nit
                solution["init_guess"] = init_guess_key
                break

        # Corner guard: when the target CAGR equals a single asset's own CAGR (the terminal
        # point of the right part), the 100% single-asset portfolio is feasible and is the
        # maximum-risk solution, while SLSQP started exactly at this vertex of the bounds
        # can fail spuriously and the fallback start converges to an interior local maximum
        # with lower risk, drawing a dominated hook next to the asset point.
        corner = self._single_asset_corner_portfolio(target_return)
        if corner is not None and (solution is None or corner["Risk"] > solution["Risk"]):
            corner["init_guess"] = "single_asset_corner"
            solution = corner

        if solution is None:
            raise FrontierSolverError(f"No solution found for target CAGR value: {target_return}.")
        return solution

    def _is_target_solution(self, result: OptimizeResult, target: float | None) -> bool:
        if not result.success or not np.isfinite(result.fun):
            return False
        return self._weights_satisfy_bounds(result.x) and (
            target is None or abs(self._get_cagr(result.x) - target) <= self._FTOL[0]
        )

    def _weights_satisfy_bounds(self, weights: np.ndarray) -> bool:
        lows, highs = np.asarray(self.bounds).T
        tolerance = self._FTOL[0]
        return bool(
            np.all(weights >= lows - tolerance)
            and np.all(weights <= highs + tolerance)
            and abs(weights.sum() - 1) <= tolerance
        )

    @_optimizer_scope
    def _single_asset_corner_portfolio(self, target_value: float) -> dict | None:
        """
        Return the single-asset portfolio point whose CAGR equals the target value, if any.

        The 100% single-asset portfolio is always feasible at its own CAGR (when allowed
        by the bounds), so it is a deterministic candidate for the frontier corner points
        where the SLSQP optimizer started at (or near) this vertex of the bounds can fail
        spuriously or converge to an interior local optimum.
        """
        cagr = helpers.Frame.get_cagr(self.assets_ror)
        lows = np.array([lo for lo, _ in self.bounds])
        highs = np.array([hi for _, hi in self.bounds])
        for position, ticker in enumerate(self.assets_ror.columns):
            if not np.isclose(cagr[ticker], target_value, rtol=0, atol=1e-10):
                continue
            weights = np.zeros(self.assets_ror.shape[1])
            weights[position] = 1.0
            if np.any(weights < lows - 1e-12) or np.any(weights > highs + 1e-12):
                continue  # the single-asset portfolio is not allowed by the bounds
            ts = self._get_portfolio_ror_ts(weights)
            mean_return_monthly = ts.mean()
            asset_labels = self._asset_labels(self._labels_mode)
            point = dict(zip(asset_labels, weights))  # noqa: B905
            point["CAGR"] = target_value
            point["Mean return"] = mean_return_monthly * settings._MONTHS_PER_YEAR
            point["Risk"] = helpers.Float.annualize_risk(ts.std(), mean_return_monthly)
            point["Weights"] = weights
            point["iterations"] = 0
            return point
        return None

    @property
    def _max_cagr_asset(self) -> dict:
        """
        Find an asset with max CAGR.
        """
        max_asset_cagr = helpers.Frame.get_cagr(self.assets_ror).max()
        ticker_with_largest_cagr = helpers.Frame.get_cagr(self.assets_ror).nlargest(1, keep="first").index.values[0]
        return {
            "max_asset_cagr": max_asset_cagr,
            "ticker_with_largest_cagr": ticker_with_largest_cagr,
            "list_position": self.symbols.index(ticker_with_largest_cagr),
        }

    @property
    def _min_ratio_asset(self) -> dict:
        """
        The asset with the minimum ratio between the CAGR (Compound Annual Growth Rate)
        and the risk for assets that are "to the left"
        of the portfolio with the maximum CAGR on the efficiency frontier.
        """
        cagr = helpers.Frame.get_cagr(self.assets_ror)
        risk_monthly = self.assets_ror.std()
        mean_return = self.assets_ror.mean()
        risk = helpers.Float.annualize_risk(risk_monthly, mean_return)

        global_max_cagr = self.global_max_return_portfolio["CAGR"]
        global_max_risk = self.global_max_return_portfolio["Risk"]

        cagr_diff = global_max_cagr - cagr
        risk_diff = global_max_risk - risk

        if risk_diff is not None and (risk_diff == 0).any():
            risk_diff += 0.0001  # to avoid division by zero

        ratio = cagr_diff / risk_diff
        left_assets = risk_diff > 0

        if left_assets.any():
            valid_ratios = ratio[left_assets]
        else:
            right_assets = risk_diff < 0
            valid_ratios = ratio[right_assets]

        min_ticker = valid_ratios.idxmin()
        return {
            "min_asset_cagr": cagr[min_ticker],
            "ticker_with_smallest_ratio": min_ticker,
            "list_position": self.assets_ror.columns.get_loc(min_ticker),
        }

    @property
    def _max_ratio_asset_right_to_max_cagr(self) -> dict | None:
        """
        The asset with the maximum ratio between CAGR and risk among assets that are to the right
        of the portfolio with the maximum CAGR on the Efficient Frontier.
        """
        cagr = helpers.Frame.get_cagr(self.assets_ror)
        risk_monthly = self.assets_ror.std()
        mean_return = self.assets_ror.mean()
        risk = helpers.Float.annualize_risk(risk_monthly, mean_return)

        global_max_cagr = self.global_max_return_portfolio["CAGR"]
        global_max_risk = self.global_max_return_portfolio["Risk"]
        # The global max point "is" an asset only when both its CAGR and its risk match.
        # A small CAGR edge of the best mix (rebalancing bonus below 1%) with a large risk
        # gap still leaves the asset to the right of the frontier end, and the right part
        # must be built to reach it (issue #87).
        global_max_is_asset = (
            np.isclose(cagr, global_max_cagr, rtol=1e-3, atol=1e-5)
            & np.isclose(risk, global_max_risk, rtol=1e-3, atol=1e-5)
        ).any()
        if not global_max_is_asset:
            cagr_diff = cagr - global_max_cagr
            risk_diff = risk - global_max_risk
            right_assets = (risk_diff > 0) & (cagr_diff < 0)

            if right_assets.any():
                valid_ratios = cagr_diff[right_assets] / risk_diff[right_assets]
                max_ticker = valid_ratios.idxmax()
                return {
                    "max_asset_cagr": cagr[max_ticker],
                    "ticker_with_largest_cagr": max_ticker,
                    "list_position": self.assets_ror.columns.get_loc(max_ticker),
                }
        return None

    @property
    def _max_annual_risk_asset(self) -> dict:
        """
        Find an asset with max annual risk.
        """
        max_risk = self.risk_annual.iloc[-1, :].max()
        ticker_with_largest_risk = self.risk_annual.iloc[-1, :].nlargest(1, keep="first").index.values[0]
        return {
            "max_annual_risk": max_risk,
            "ticker_with_largest_risk": ticker_with_largest_risk,
            "list_position": self.symbols.index(ticker_with_largest_risk),
        }

    @property
    def _target_cagr_range_left(self) -> np.ndarray:
        """
        Full range of CAGR values (from min to max).
        """
        if self.full_frontier and self._has_restrictive_bounds:
            min_cagr = self._bounded_extreme_portfolio(maximize_risk=False)["CAGR"]
        elif self.full_frontier:
            cagr_series = helpers.Frame.get_cagr(self.assets_ror)
            right_asset = self._max_ratio_asset_right_to_max_cagr
            if right_asset is not None:
                exclude_ticker = right_asset.get("ticker_with_largest_cagr")
                if exclude_ticker in cagr_series.index and len(cagr_series) > 1:
                    min_cagr = cagr_series.drop(labels=exclude_ticker).min()
                else:
                    min_cagr = cagr_series.min()
            else:
                min_cagr = cagr_series.min()
        else:
            min_cagr = self.gmv_annual_values[1]
        max_cagr = self.global_max_return_portfolio["CAGR"]
        target_range = np.linspace(min_cagr, max_cagr, self.n_points)
        # Ensure every asset's CAGR inside the range is sampled exactly, so the frontier
        # passes through single-asset points lying on its boundary (e.g. the minimum-variance
        # asset) instead of cutting the corner near them.
        asset_cagrs = helpers.Frame.get_cagr(self.assets_ror)
        interior_cagrs = asset_cagrs[(asset_cagrs > min_cagr) & (asset_cagrs < max_cagr)]
        if not interior_cagrs.empty:
            target_range = np.unique(np.append(target_range, interior_cagrs.to_numpy()))
        return target_range

    @property
    def _target_cagr_range_right(self) -> np.ndarray | None:
        """
        Range of CAGR values from the Global CAGR max to the max asset cagr
        to the right of the max CAGR point (if exists).
        """
        maximum = self.global_max_return_portfolio
        if self._has_restrictive_bounds:
            endpoint = self._bounded_extreme_portfolio(maximize_risk=True)
            if endpoint["Risk"] <= maximum["Risk"] + 1e-10:
                return None
            ticker_cagr = endpoint["CAGR"]
        elif self._max_ratio_asset_right_to_max_cagr:
            ticker_cagr = self._max_ratio_asset_right_to_max_cagr["max_asset_cagr"]
        else:
            return None
        max_cagr = maximum["CAGR"]
        if max_cagr - ticker_cagr > 1e-12:
            # Skip only a truly degenerate (zero) span: a narrow-but-real CAGR span still
            # has to be drawn, as the risk gap to the asset corner can be large (issue #87).
            k = abs((self._target_cagr_range_left[0] - self._target_cagr_range_left[-1]) / (max_cagr - ticker_cagr))
            # we don't want too many points in the right range. Therefore if k < 1 n_points value is used
            number_of_points = round(self.n_points / k) + 1 if k > 1 else self.n_points
            # At least two points, so that the range keeps its terminal value (the right
            # asset's own CAGR) after the first point is dropped below.
            number_of_points = max(number_of_points, 2)
            target_range = np.linspace(max_cagr, ticker_cagr, number_of_points)
            return target_range[1:]  # skip the first point (max cagr) as it presents in the left part of the EF
        return None

    @property
    def _has_restrictive_bounds(self) -> bool:
        """Whether the supplied box excludes any long-only asset corner."""
        return any(low > 0 or high < 1 for low, high in self.bounds)

    def _bounded_starts(self) -> Iterator[np.ndarray]:
        """Fill each asset first in turn, giving all single-asset corners under default bounds."""
        lows, highs = np.asarray(self.bounds, dtype=float).T
        if lows.sum() > 1 + 1e-12 or highs.sum() < 1 - 1e-12:
            raise ValueError("Weight bounds must allow weights that sum to one.")
        n = len(lows)

        for first in range(n):
            initial = lows.copy()
            remaining = 1 - initial.sum()
            for position in np.roll(np.arange(n), -first):
                addition = min(remaining, highs[position] - initial[position])
                initial[position] += addition
                remaining -= addition
            yield initial

    def _bounded_extreme_portfolio(self, *, maximize_risk: bool) -> dict:
        """Find a feasible endpoint using multiple starts within the weight bounds.

        Raw asset corners cannot define endpoints when the bounds exclude them.
        Minimize CAGR for the full left branch, or maximize annualized risk for
        the right branch, using the same return calculation as the frontier.
        """

        def objective(weights: np.ndarray) -> float:
            if maximize_risk:
                returns = self._get_portfolio_ror_ts(weights)
                return -helpers.Float.annualize_risk(returns.std(), returns.mean())
            return self._get_cagr(weights)

        best = None
        for initial in self._bounded_starts():
            candidate = minimize(
                objective,
                initial,
                method="SLSQP",
                bounds=self.bounds,
                constraints=({"type": "eq", "fun": lambda weights: weights.sum() - 1},),
                options={"maxiter": 100, "ftol": 1e-10},
            )
            if candidate.success and (best is None or candidate.fun < best.fun):
                best = candidate
        if best is None:
            raise FrontierSolverError("No feasible frontier endpoint found for the supplied weight bounds.")
        returns = self._get_portfolio_ror_ts(best.x)
        return {
            "Weights": best.x,
            "CAGR": self._get_cagr(best.x),
            "Risk": helpers.Float.annualize_risk(returns.std(), returns.mean()),
        }

    @property
    def target_risk_range(self) -> np.ndarray:
        """
        Calculate range of annualized risk values (from min risk to max risk).

        The number of values in the range is defined by 'n_points'.
        The risk is defined as standard deviation of monthly rate or returns time series.

        Returns
        -------
        numpy.ndarray
            Annualized risk values (from min risk to max risk)

        Examples
        --------
        >>> frontier = ok.EfficientFrontier(["SPY.US", "AGG.US"])
        >>> frontier.target_risk_range
        array([0.03695845, 0.04334491, 0.04973137, 0.05611783, 0.06250429,
               0.06889075, 0.07527721, 0.08166367, 0.08805012, 0.09443658,
               0.10082304, 0.1072095 , 0.11359596, 0.11998242, 0.12636888,
               0.13275534, 0.1391418 , 0.14552826, 0.15191472, 0.15830117])
        """
        min_std = self.gmv_annual_values[0]
        ticker_with_largest_risk = self.assets_ror.std().nlargest(1, keep="first").index.values[0]
        max_std_monthly = self.assets_ror.std().max()
        mean_return = self.assets_ror.loc[:, ticker_with_largest_risk].mean()
        max_std = helpers.Float.annualize_risk(max_std_monthly, mean_return)
        return np.linspace(min_std, max_std, self.n_points)

    @property
    @_optimizer_scope
    def ef_points(self):
        """
        Generate multi-period Efficient Frontier.

        Each point on the Efficient Frontier is a rebalanced portfolio with optimized annual risk for a given CAGR.
        In case of non-convexity along the risk axis, the second part of the chart is generated,
        where the maximum risk value is found for each point.

        Returns
        -------
        DataFrame
            Table of weights and risk/return values for the Efficient Frontier.
            The columns:

            - assets weights
            - CAGR
            - Risk (standard deviation)

            All the values are annualized.

        Examples
        --------
        >>> ls = ["SPY.US", "GLD.US"]
        >>> curr = "USD"
        >>> y = ok.EfficientFrontier(
        ...     assets=ls,
        ...     first_date="2004-12",
        ...     last_date="2020-10",
        ...     ccy=curr,
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ...     ticker_names=True,  # Use tickers in DataFrame column names.
        ...     n_points=20,  # Number of points in the Efficient Frontier.
        ... )
        >>> df_reb_year = y.ef_points
        >>> df_reb_year[["Risk", "CAGR", "SPY.US", "GLD.US"]].head(5)
               Risk      CAGR    SPY.US    GLD.US
        0  0.159403  0.087770  1.000000  0.000000
        1  0.157208  0.088178  0.985742  0.014258
        2  0.155011  0.088586  0.971065  0.028935
        3  0.152814  0.088994  0.955931  0.044069
        4  0.150619  0.089402  0.940300  0.059700

        To compare the Efficient Frontiers of annually rebalanced portfolios with not rebalanced portfolios it's possible to draw 2 charts:
        rebalancing_strategy=ok.Rebalance(period='year') and ok.Rebalance(period='none').

        >>> import matplotlib.pyplot as plt

        >>> y.rebalancing_strategy = ok.Rebalance(period="none")
        >>> df_not_reb = y.ef_points
        >>> fig = plt.figure()
        >>> # Plot the assets points using CAGR to match the Efficient Frontier Y-axis.
        >>> ax = y.plot_assets(kind="cagr")
        >>> # Plot the Efficient Frontier for annually rebalanced portfolios
        >>> ax.plot(df_reb_year["Risk"], df_reb_year["CAGR"], label="Annually rebalanced")
        >>> # Plot the Efficient Frontier for not rebalanced portfolios
        >>> ax.plot(df_not_reb["Risk"], df_not_reb["CAGR"], label="Not rebalanced")
        >>> # Set axis labels and the title
        >>> ax.set_title("Multi-period Efficient Frontier: 2 assets")
        >>> ax.set_xlabel("Risk (Standard Deviation)")
        >>> ax.set_ylabel("Return (CAGR)")
        >>> ax.legend()
        >>> plt.show()
        """
        self._sync_member_history()
        if self._ef_points.empty:
            self._get_ef_points()
        return self._ef_points

    def _get_ef_points(self) -> None:
        """
        Get all the points for the Efficient Frontier running optimizer.

        If verbose=True calculates elapsed time for each point and the total elapsed time.
        """
        finite = np.isfinite(self.assets_ror.to_numpy(dtype=float, na_value=np.nan)).all(axis=1)
        months = self.assets_ror.index[finite].unique()
        if len(months) < settings._MONTHS_PER_YEAR:
            raise InsufficientFrontierHistoryError(
                settings._MONTHS_PER_YEAR,
                len(months),
                months.min().strftime("%Y-%m") if len(months) else None,
                months.max().strftime("%Y-%m") if len(months) else None,
            )

        main_start_time = time.time()
        range_left = self._target_cagr_range_left
        if not np.isfinite(range_left).all():
            raise FrontierSolverError("The left frontier branch has non-finite CAGR targets.")

        # left part of the EF
        def compute_left_part_of_ef(i, target_cagr):
            start_time = time.time()
            row = self.minimize_risk(target_cagr)
            end_time = time.time()
            if self.verbose:
                logger.info(f"left EF point #{i + 1}/{self.n_points} is done in {end_time - start_time:.2f} sec.")
            return row

        ef_points_records = Parallel(n_jobs=settings.resolve_n_jobs())(
            delayed(compute_left_part_of_ef)(i, target_cagr) for i, target_cagr in enumerate(range_left)
        )
        # right part of the EF
        range_right = self._target_cagr_range_right
        if range_right is not None:  # range_right can be a DataFrame. Must put an explicit "is not None"
            if not np.isfinite(range_right).all():
                raise FrontierSolverError("The right frontier branch has non-finite CAGR targets.")

            def compute_right_part_of_ef(i, target_cagr):
                start_time = time.time()
                row = self._maximize_risk(target_cagr)
                end_time = time.time()
                if self.verbose:
                    logger.info(
                        f"right EF point #{i + 1}/{len(range_right)} is done in {end_time - start_time:.2f} sec, init guess: {row['init_guess']}."
                    )
                return row

            ef_points_records += Parallel(n_jobs=settings.resolve_n_jobs())(
                delayed(compute_right_part_of_ef)(i, target_cagr) for i, target_cagr in enumerate(range_right)
            )
        df = pd.DataFrame.from_records(ef_points_records)
        df = helpers.Frame.change_columns_order(df, ["Risk", "Mean return", "CAGR"])
        main_end_time = time.time()
        if self.verbose:
            logger.info(f"Total time taken is {(main_end_time - main_start_time) / 60:.2f} min.")
        self._ef_points = df

    @property
    @_optimizer_scope
    def mdp_points(self) -> pd.DataFrame:
        """
        Generate Most diversified portfolios frontier for rebalanced portfolios.

        Each point on the Most diversified portfolios frontier is a rebalanced portfolio with optimized
        Diversification ratio for a given CAGR.

        The points are obtained through the constrained optimization process (optimization with bounds).
        Bounds are defined with 'bounds' property.

        Returns
        -------
        DataFrame
            Table of weights and risk/return values for the Most Diversified Portfolios Frontier.
            The columns:

            - assets weights
            - CAGR (geometric mean)
            - Risk (standard deviation)
            - Diversification ratio

            All the values are annualized.

        Examples
        --------
        >>> ls4 = ["SP500TR.INDX", "MCFTR.INDX", "RGBITR.INDX", "GC.COMM"]
        >>> y = ok.EfficientFrontier(assets=ls4, ccy="RUB", last_date="2021-12", n_points=20)
        >>> y.mdp_points  # print mdp weights, risk, CAGR and Diversification ratio
                Risk      CAGR  Diversification ratio  ...    MCFTR.INDX   RGBITR.INDX  SP500TR.INDX
        0   0.066040  0.092220               1.234567  ...  2.081668e-16  1.000000e+00  0.000000e+00
        1   0.064299  0.093451               1.245678  ...  0.000000e+00  9.844942e-01  5.828671e-16
        ...

        To plot the Most diversification portfolios line use the DataFrame with the points data.
        Additionally 'Plot.plot_assets()' can be used to show the assets in the chart.

        >>> import matplotlib.pyplot as plt

        >>> fig = plt.figure()
        >>> # Plot the assets points
        >>> y.plot_assets(kind="cagr")  # kind should be set to "cagr" as we take "CAGR" column from the mdp_points.
        >>> ax = plt.gca()
        >>> # Plot the Most diversified portfolios line
        >>> df = y.mdp_points
        >>> ax.plot(df["Risk"], df["CAGR"])  # we chose to plot CAGR which is geometric mean of return series
        >>> # Set the axis labels and the title
        >>> ax.set_title("Most diversified portfolios line")
        >>> ax.set_xlabel("Risk (Standard Deviation)")
        >>> ax.set_ylabel("Return (CAGR)")
        >>> plt.show()
        """
        self._sync_member_history()
        if self._mdp_points.empty:
            target_cagrs = self._target_cagr_range_left
            rows_list = []  # Collect all rows to concatenate once at the end
            for x in target_cagrs:
                row = self.get_most_diversified_portfolio(target_return=x)
                rows_list.append(row)
            df = pd.DataFrame.from_records(rows_list)
            df = helpers.Frame.change_columns_order(df, ["Risk", "CAGR"])
            self._mdp_points = df
        return self._mdp_points

    def get_monte_carlo(self, n: int = 100) -> pd.DataFrame:
        """
        Generate random rebalanced portfolios with Monte Carlo simulation.

        Risk (annualized standard deviation) and return (CAGR) are calculated for random weights within `bounds`.

        Parameters
        ----------
        n : int, default 100
            Number of random portfolios to generate with Monte Carlo simulation.

        Returns
        -------
        DataFrame
            Table with Return (CAGR) and Risk values for random portfolios (portfolios with random asset weights).

        Notes
        -----
        Repeated portfolios share request-local preparation. Normal float64
        histories use memory-bounded NumPy batches; low-risk portfolios and
        exceptional inputs retain scalar financial calculations. Generated
        weights and the returned table still scale with the portfolio count.

        Examples
        --------
        >>> ls_m = ["SPY.US", "GLD.US", "PGJ.US", "RGBITR.INDX", "MCFTR.INDX"]
        >>> curr_rub = "RUB"
        >>> x = ok.EfficientFrontier(
        ...     assets=ls_m,
        ...     first_date="2005-01",
        ...     last_date="2020-11",
        ...     ccy=curr_rub,
        ...     rebalancing_strategy=ok.Rebalance(period="year"),  # set rebalancing period to one year
        ...     n_points=20,
        ...     verbose=False,
        ... )
        >>> monte_carlo = x.get_monte_carlo(n=1000)  # it can take some time ...
        >>> monte_carlo.head(5)
               CAGR      Risk
        0  0.182937  0.178518
        1  0.184915  0.172965
        2  0.154892  0.141681
        3  0.185500  0.168739
        4  0.176748  0.192657

        Monte Carlo simulation results can be plotted together with the optimized portfolios on the Efficient Frontier.

        >>> import matplotlib.pyplot as plt

        >>> df_reb_year = x.ef_points  # optimize portfolios for EF. Calculations will take some time ...
        >>> fig = plt.figure()
        >>> # Plot the assets points (optional).
        >>> x.plot_assets(kind="cagr")
        >>> ax = plt.gca()
        >>> # Plot random portfolios (Monte Carlo simulation)
        >>> ax.scatter(monte_carlo.Risk, monte_carlo.CAGR)
        >>> # Plot the Efficient Frontier
        >>> ax.plot(df_reb_year.Risk, df_reb_year.CAGR, label="Annually rebalanced")
        >>> # Set the axis labels and Title
        >>> ax.set_title("Multi-period Efficient Frontier & Monte Carlo simulation")
        >>> ax.set_xlabel("Risk (Standard Deviation)")
        >>> ax.set_ylabel("CAGR")
        >>> ax.legend()
        >>> plt.show()
        """
        weights_series = helpers.Float.get_random_weights(n, self.assets_ror.shape[1], self.bounds)
        return self._get_portfolio_points(weights_series)

    def get_grid_portfolios(self, step: float = 0.10, max_points: int = 100_000) -> pd.DataFrame:
        """
        Generate rebalanced portfolios for all weight combinations on a grid.

        Weights are enumerated with a fixed step that must divide 1.0 evenly
        (e.g. 0.05, 0.10, 0.20, 0.25, 0.50). Per-asset ``bounds`` are respected.

        Parameters
        ----------
        step : float, default 0.10
            Weight increment (e.g. 0.10 for 10 %).
        max_points : int, default 100_000
            Guardrail on the number of grid portfolios. The point count grows
            combinatorially with the number of assets and ``1 / step``; an
            oversized request raises ``ValueError`` before enumeration instead
            of hanging. Raise it to allow larger grids at the cost of runtime.

        Returns
        -------
        DataFrame
            Table with Risk (annualized std) and CAGR for every grid portfolio.

        Notes
        -----
        Repeated portfolios share request-local preparation. Normal float64
        histories use memory-bounded NumPy batches; low-risk portfolios and
        exceptional inputs retain scalar financial calculations. Generated
        weights and the returned table still scale with the portfolio count.

        Examples
        --------
        >>> ls_m = ["SPY.US", "GLD.US"]
        >>> x = ok.EfficientFrontier(
        ...     assets=ls_m,
        ...     first_date="2005-01",
        ...     last_date="2020-11",
        ...     ccy="USD",
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ... )
        >>> grid = x.get_grid_portfolios(step=0.25)
        >>> grid.head()
               CAGR      Risk
        0  ...       ...
        """
        weights_series = helpers.Float.get_grid_weights(
            w_shape=self.assets_ror.shape[1], step=step, bounds=self.bounds, max_points=max_points
        )
        return self._get_portfolio_points(weights_series)

    _BATCH_SIZE = 1024
    _BATCH_ELEMENTS = 262_144
    _SCALAR_RISK_THRESHOLD = 1e-3

    def _get_portfolio_points(self, weights_series: pd.Series) -> pd.DataFrame:
        """Evaluate repeated weights with request-local preparation and bounded return matrices."""
        if weights_series.empty:
            return helpers.Frame.change_columns_order(pd.DataFrame(), ["Risk", "CAGR"])
        rebalance = Rebalance(period=self.rebalancing_strategy.period)
        months = len(self.assets_ror)
        prepared = rebalance._prepare_ef_data(self.assets_ror) if months <= self._BATCH_ELEMENTS else None
        chunk_size = max(1, min(self._BATCH_SIZE, self._BATCH_ELEMENTS // max(1, months)))
        labels = self._asset_labels(self._labels_mode)

        def scalar_metrics(weights: np.ndarray) -> tuple[float, float | None]:
            ror = rebalance.return_ror_ts_ef(weights, self.assets_ror)
            risk = helpers.Float.annualize_risk(ror.std(), ror.mean())
            return risk, helpers.Frame.get_cagr(ror)

        chunks = []
        for start in range(0, len(weights_series), chunk_size):
            weights = np.stack(weights_series.iloc[start : start + chunk_size])
            returns = prepared.return_ror(weights) if prepared is not None else None
            if returns is None:
                rows = []
                for row_weights in weights:
                    risk, cagr = scalar_metrics(row_weights)
                    point = dict(zip(labels, row_weights))  # noqa: B905
                    point["Risk"], point["CAGR"] = risk, cagr
                    rows.append(point)
                chunks.append(pd.DataFrame.from_records(rows))
                continue
            monthly_risk = returns.std(axis=0, ddof=1)
            monthly_mean = returns.mean(axis=0)
            with np.errstate(over="ignore", invalid="ignore"):
                risk = helpers.Float.annualize_risk(monthly_risk, monthly_mean)
                cagr = (
                    (1 + returns).prod(axis=0) ** (12 / months) - 1
                    if months >= 12
                    else np.full(len(weights), None, dtype=object)
                )
            # Annualization subtracts two close powers. Estimate its rounding
            # sensitivity as well as guarding low volatility at ordinary means.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                rounding_bound = 32 * np.finfo(np.float64).eps * np.abs(1 + monthly_mean) ** 24 / np.abs(risk)
            exceptional = (
                (monthly_risk < self._SCALAR_RISK_THRESHOLD)
                | ~np.isfinite(risk)
                | (rounding_bound > 1e-12 * (1 + np.abs(risk)))
            )
            if months >= 12:
                exceptional |= ~np.isfinite(cagr)
            for i in np.flatnonzero(exceptional):
                risk[i], cagr[i] = scalar_metrics(weights[i])
            columns = dict(zip(labels, weights.T))  # noqa: B905
            columns["Risk"], columns["CAGR"] = risk, cagr
            chunks.append(pd.DataFrame(columns))
        result = pd.concat(chunks, ignore_index=True)
        return helpers.Frame.change_columns_order(result, ["Risk", "CAGR"])

    def plot_pair_ef(self, tickers="tickers", figsize: tuple | None = None) -> Axes:
        """
        Plot Efficient Frontier for every pair of assets.

        Efficient Frontier is a set of portfolios which satisfy the condition that no other portfolio exists
        with a higher expected return but with the same risk (standard deviation of return).

        Parameters
        ----------
        tickers : {'tickers', 'names', 'local_names'} or list[str], default 'tickers'
            Annotation type for assets.
            'tickers' - assets symbols are shown in form of 'SPY.US'
            'names' - assets names are used like - 'SPDR S&P 500 ETF Trust'
            'local_names' - native-language names (e.g. 'Сбербанк' / '贵州茅台')
            To show custom annotations for each asset pass the list of names.

        figsize : tuple[float, float], default None
            Figure size (width, height) in inches. If `None`, matplotlib default is used.

        Returns
        -------
        Axes
            Matplotlib axes with the plot.

        Notes
        -----
        At least 3 assets are required.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> ls4 = ["SPY.US", "BND.US", "GLD.US", "VNQ.US"]
        >>> curr = "USD"
        >>> last_date = "2021-07"
        >>> ef = ok.EfficientFrontier(ls4, ccy=curr, last_date=last_date)
        >>> ef.plot_pair_ef()
        >>> plt.show()

        It can be useful to plot the full Efficient Frontier (EF) with optimized 4 asset portfolios
        together with the EFs for each pair of assets.

        >>> ef4 = ok.EfficientFrontier(assets=ls4, ccy=curr, n_points=100)
        >>> df4 = ef4.ef_points
        >>> # Plot Efficient Frontier for every pair of assets. Optimized portfolios will have 2 assets.
        >>> ax = ef4.plot_pair_ef()  # CAGR is used for optimized portfolios.
        >>> # Plot the full Efficient Frontier for 4 asset portfolios.
        >>> ax.plot(df4["Risk"], df4["CAGR"], color="black", linestyle="--")
        >>> plt.show()
        """
        if len(self.symbols) < 3:
            raise ValueError("The number of symbols cannot be less than 3")
        fig, ax = plt.subplots(figsize=figsize)
        for ef in self._get_pair_frontiers():
            ax.plot(ef["Risk"], ef["CAGR"])
        self.plot_assets(kind="cagr", tickers=tickers)
        return ax

    def _get_pair_frontiers(self) -> list[pd.DataFrame]:
        """Reuse the latest pair tables after resolving fresh child financial inputs."""
        previous = getattr(self, "_pair_frontiers", [])
        entries = []
        tables = []
        for position, i in enumerate(itertools.combinations(self.asset_obj_dict.values(), 2)):
            sym_pair = list(i)
            index0 = self.symbols.index(sym_pair[0].symbol)
            index1 = self.symbols.index(sym_pair[1].symbol)
            bounds_pair = (self.bounds[index0], self.bounds[index1])
            child = EfficientFrontier(
                assets=sym_pair,
                ccy=self.currency,
                first_date=self.first_date,
                last_date=self.last_date,
                inflation=hasattr(self, "inflation"),
                full_frontier=True,
                n_points=self.n_points,
                bounds=bounds_pair,
                rebalancing_strategy=self.rebalancing_strategy,
            )
            configuration = child._optimizer_settings()
            ror = child.assets_ror
            old = previous[position] if position < len(previous) else None
            if (
                type(self) is EfficientFrontier
                and old is not None
                and old[0] == configuration
                and old[1].equals(ror)
                and old[1].index.identical(ror.index)
                and old[1].columns.identical(ror.columns)
            ):
                entry = old
            else:
                entry = (configuration, ror.copy(deep=True), child.ef_points[["Risk", "CAGR"]].copy(deep=True))
            entries.append(entry)
            tables.append(entry[2].copy(deep=True))
        # Keep one collection, never child objects or matplotlib figures.
        self._pair_frontiers = entries if type(self) is EfficientFrontier else []
        return tables

    def plot_cml(self, rf_return: float = 0, figsize: tuple | None = None):
        """
        Plot Capital Market Line (CML).

        The Capital Market Line (CML) is the tangent line drawn from the point of the risk-free asset (volatility is
        zero) to the point of tangency portfolio or Maximum Sharpe Ratio (MSR) point.

        The slope of the CML is the Sharpe ratio of the tangency portfolio.

        Parameters
        ----------
        rf_return : float, default 0
            Risk-free rate of return.

        figsize : tuple[float, float], default None
            Figure size (width, height) in inches. If `None`, matplotlib default is used.

        Returns
        -------
        Axes
            Matplotlib axes with the plot.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> three_assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> ef = ok.EfficientFrontier(assets=three_assets, ccy="USD", full_frontier=True)
        >>> ef.plot_cml(rf_return=0.05)  # Risk-Free return is 5%
        >>> plt.show()
        """
        ef = self.ef_points
        tg = self.get_tangency_portfolio(rf_return=rf_return, rate_of_return="cagr")
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(ef.Risk, ef["CAGR"], color="black")
        ax.scatter(tg["Risk"], tg["Rate_of_return"], linewidth=0, color="green", zorder=10)
        ax.annotate(
            "MSR",
            (tg["Risk"], tg["Rate_of_return"]),
            textcoords="offset points",  # how to position the text
            xytext=(-10, 10),  # distance from text to points (x,y)
            ha="center",  # horizontal alignment can be left, right or center
        )
        # plot the line
        x, y = [0, tg["Risk"]], [rf_return, tg["Rate_of_return"]]
        ax.plot(x, y, linewidth=1)
        # set the axis size
        risk_monthly = self.assets_ror.std()
        mean_return_monthly = self.assets_ror.mean()
        risks = helpers.Float.annualize_risk(risk_monthly, mean_return_monthly)
        max_return = self.global_max_return_portfolio["CAGR"]
        min_cagr = self.get_cagr().iloc[-1].min()
        y_bottom = min(min_cagr, rf_return)
        plot_margin = 0.10
        ax.set_ylim(y_bottom * (1 - plot_margin), max_return * (1 + plot_margin))
        ax.set_xlim(0, max(risks) * (1 + plot_margin))
        # plot the assets
        self.plot_assets(kind="cagr")
        return ax

    def plot_transition_map(self, x_axe: str = "risk", figsize: tuple | None = None) -> Axes:
        """
        Plot Transition Map for optimized portfolios on the Efficient Frontier.

        Transition Map shows the relation between asset weights and optimized portfolio properties:

        - CAGR (Compound annual growth rate)
        - Risk (annualized standard deviation of return)

        Parameters
        ----------
        x_axe : {'risk', 'cagr'}, default 'risk'
            Show the relation between weights and CAGR (if 'cagr') or between weights and Risk (if 'risk').
            CAGR or Risk are displayed on the x-axis.

        figsize : tuple[float, float], default None
            Figure size (width, height) in inches. If `None`, matplotlib default is used.

        Returns
        -------
        Axes
            Matplotlib axes with the plot.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> x = ok.EfficientFrontier(["SPY.US", "AGG.US", "GLD.US"], ccy="USD", inflation=False)
        >>> x.plot_transition_map()
        >>> plt.show()

        Transition Map with default settings shows the relation between risk (standard deviation) and asset weights
        for optimized portfolios. The same relation for CAGR can be shown by setting `x_axe='cagr'`.

        >>> x.plot_transition_map(x_axe="cagr")
        >>> plt.show()
        """
        ef = self.ef_points
        linestyle = itertools.cycle(("-", "--", ":", "-."))
        if x_axe.lower() == "cagr":
            xlabel = "CAGR (Compound Annual Growth Rate)"
            x_axe = "CAGR"
        elif x_axe.lower() == "risk":
            xlabel = "Risk (volatility)"
            x_axe = "Risk"
        else:
            raise ValueError("x_axe parameter must be 'cagr' or 'risk'.")
        fig, ax = plt.subplots(figsize=figsize)
        for i in ef:
            if i not in (
                "Risk",
                "Mean return",
                "CAGR",
                "Weights",
                "iterations",
                "init_guess",
            ):  # select only columns with tickers
                ax.plot(ef[x_axe], ef.loc[:, i], linestyle=next(linestyle), label=i)
        ax.set_xlim(ef[x_axe].min(), ef[x_axe].max())
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Weights of assets")
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        return ax
