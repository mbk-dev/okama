import itertools  # noqa: I001
import math

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from scipy.optimize import minimize

from okama.custom_asset import CustomAsset
from okama import asset_list
from okama.common.helpers import helpers


class EfficientFrontierSingle(asset_list.AssetList):
    """
    Efficient Frontier with classic Mean-Variance optimization.

    Efficient Frontier is a set of portfolios which satisfy the condition that no other portfolio exists with a higher
    expected return but with the same risk (standard deviation of return).

    The points on the Efficient Frontier are obtained through the constrained optimization process
    (optimization with bounds). Bounds are defined with 'bounds' property.

    In classic Markowitz optimization portfolios are rebalanced monthly and has constant weights
    (single period optimization).

    Parameters
    ----------
    assets : list, default None
        List of assets. Could include tickers or asset-like objects (Asset, CustomAsset, Portfolio).
        If None a single asset list with a default ticker is used.

    first_date : str, default None
        First date of monthly return time series.
        If None the first date is calculated automatically as the oldest available date for the listed assets.

    last_date : str, default None
        Last date of monthly return time series.
        If None the last date is calculated automatically as the newest available date for the listed assets.

    ccy : str, default 'USD'
        Base currency for the list of assets. All risk metrics and returns are adjusted to the base currency.

    bounds: tuple of ((float, float),...)
        Bounds for the assets weights. Each asset can have weights limitation from 0 to 1.0.
        If an asset has limitation for 10 to 20%, bounds are defined as (0.1, 0.2).
        bounds = ((0, .5), (0, 1)) shows that in Portfolio with two assets first one has weight limitations
        from 0 to 50%. The second asset has no limitations.

    inflation : bool, default True
        Defines whether to take inflation data into account in the calculations.
        Including inflation could limit available data (last_date, first_date)
        as the inflation data is usually published with a one-month delay.
        With inflation = False some properties like real return are not available.

    n_points : int, default 20
        Number of points in the Efficient Frontier.

    full_frontier : bool, default True
        Defines whether to show the full Efficient Frontier or only its upper part.
        If 'False' Efficient Frontier has only the points with the return above Global Minimum Volatility (GMV) point.

    ticker_names : bool, default True
        Defines whether to include full names of assets in the optimization report or only tickers.
    """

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
        n_points: int = 20,
        ticker_names: bool = True,
    ):
        if len(assets) < 2:
            raise ValueError("The number of symbols cannot be less than two")
        super().__init__(
            assets,
            first_date=first_date,
            last_date=last_date,
            ccy=ccy,
            inflation=inflation,
        )

        self._bounds = None
        self.bounds = bounds
        self.full_frontier = full_frontier
        self.n_points = n_points
        self._labels_mode: str = self._labels_mode_from_bool(ticker_names)
        self._ef_points = pd.DataFrame(dtype=float)
        self._mdp_points = pd.DataFrame(dtype=float)

    def __repr__(self):
        dic = {
            "symbols": self.symbols,
            "currency": self._currency.ticker,
            "first_date": self.first_date.strftime("%Y-%m"),
            "last_date": self.last_date.strftime("%Y-%m"),
            "period_length": self._pl_txt,
            "bounds": self.bounds,
            "inflation": self.inflation if hasattr(self, "inflation") else "None",
            "n_points": self.n_points,
        }
        return repr(pd.Series(dic))

    @property
    def bounds(self) -> tuple[tuple[float, ...], ...]:
        """
        Return bounds for the assets weights.

        Bounds are used in Mean-Variance optimization. Each asset can have weights limitation from 0 to 1.0.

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
    def labels(self) -> str:
        """Label mode for reports/charts: 'ticker', 'name' or 'local_name'."""
        return self._labels_mode

    @labels.setter
    def labels(self, mode: str) -> None:
        if mode not in ("ticker", "name", "local_name"):
            raise ValueError("labels must be 'ticker', 'name' or 'local_name'.")
        self._labels_mode = mode

    @property
    def labels_are_tickers(self) -> bool:
        """Legacy flag: True shows tickers, False shows names."""
        return self._labels_mode == "ticker"

    @labels_are_tickers.setter
    def labels_are_tickers(self, value: bool) -> None:
        self._labels_mode = self._labels_mode_from_bool(value)

    @property
    def gmv_monthly_weights(self) -> np.ndarray:
        """
        Calculate asset weights of the Global Minimum Volatility (GMV) portfolio within given bounds.

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        Along the Efficient Frontier, the left-most point is a portfolio with minimum risk when compared to
        all possible portfolios of risky assets.

        In Mean-Variance optimization risk is defined as a standard deviation of return time series.

        Bounds are defined with 'bounds' property.

        Returns
        -------
        numpy.ndarray
            GMV portfolio assets weights.

        Examples
        --------
        >>> two_assets = ok.EfficientFrontierSingle(["SPY.US", "AGG.US"])
        >>> two_assets.gmv_monthly_weights
        array([0.05474178, 0.94525822])
        """
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)
        covariance = self.assets_ror.cov()

        def objective_function(w: np.ndarray) -> float:
            return math.sqrt(w.T @ covariance @ w)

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
            return weights.x
        else:
            raise RuntimeError("No solutions were found")

    @property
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
        >>> ef = ok.EfficientFrontierSingle(["SPY.US", "AGG.US"])
        >>> ef.gmv_annual_weights
        array([0.05474178, 0.94525822])
        """
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)
        covariance = self.assets_ror.cov()
        mean_returns = self.assets_ror.mean()

        # Set the objective function
        def objective_function(w: np.ndarray) -> float:
            risk = math.sqrt(w.T @ covariance @ w)
            mean_return = w.T @ mean_returns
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
        if weights.success:
            return weights.x
        else:
            raise RuntimeError("No solutions were found")

    @property
    def gmv_monthly(self) -> tuple[float, float]:
        """
        Calculate the monthly risk and return of the Global Minimum Volatility (GMV) portfolio within given bounds.

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        Along the Efficient Frontier, the left-most point is a portfolio with minimum risk when compared to
        all possible portfolios of risky assets.

        In Mean-Variance optimization risk is defined as a standard deviation of return time series.

        Bounds are defined with 'bounds' property.

        Returns
        -------
        tuple
            risk, return monthly values for GMV portfolio.

        Examples
        --------
        >>> ef = ok.EfficientFrontierSingle(["SPY.US", "AGG.US", "GLD.US"])
        >>> ef.gmv_monthly
        (0.01024946425526032, 0.0036740056018316597)
        """
        weights = self.gmv_monthly_weights
        return (
            helpers.Frame.get_portfolio_risk(weights, self.assets_ror),
            helpers.Frame.get_portfolio_mean_return(weights, self.assets_ror),
        )

    @property
    def gmv_annualized(self) -> tuple[float, float]:
        """
        Calculate the annualized risk and return of the Global Minimum Volatility (GMV) portfolio within given bounds.

        Global Minimum Volatility portfolio is a portfolio with the lowest risk of all possible.
        Along the Efficient Frontier, the left-most point is a portfolio with minimum risk when compared to
        all possible portfolios of risky assets.

        In Mean-Variance optimization risk is defined as a standard deviation of return time series.

        Bounds are defined with 'bounds' property.

        Returns
        -------
        tuple
            risk, return annualized values for GMV portfolio.

        Examples
        --------
        >>> ef = ok.EfficientFrontierSingle(["SPY.US", "AGG.US", "GLD.US"])
        >>> ef.gmv_annualized
        (0.03697734994430258, 0.0449899573148429)
        """
        risk, mean_return = self.gmv_monthly
        return helpers.Float.annualize_risk(risk, mean_return), helpers.Float.annualize_return(mean_return)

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
        rate_of_return : {cagr, mean_return}, default cagr
            Use CAGR (Compound annual growth rate) or arithmetic mean of return to calculate Sharpe Ratio.

        rf_return : float, default 0
            Risk-free rate of return.

        Returns
        -------
        dict
             Weights of assets, risk and return of the tangency portfolio.

        Examples
        --------
        >>> three_assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> ef = ok.EfficientFrontierSingle(assets=three_assets, ccy="USD", last_date="2022-06")
        >>> msr = ef.get_tangency_portfolio(rf_return=0.03)  # risk free rate of return is 3%
        >>> msr
        {'Weights': array([0.49179786, 0.20135428, 0.30684787]),
        'Rate_of_return': 0.07986836255902685,
        'Risk': 0.1026393969626808}

        To calculate tangency portfolio parameters for arithmetic mean set `rate_of_return="mean_return"`:

        >>> msr_mean = ef.get_tangency_portfolio(rate_of_return="mean_return", rf_return=0.03)
        >>> msr_mean
        {'Weights': array([0.60878298, 0.        , 0.39121702]),
        'Rate_of_return': 0.09835416896227,
        'Risk': 0.1267417312486844}
        """
        assets_ror = self.assets_ror
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)

        def of_arithmetic_mean(w: np.ndarray) -> float:
            # Sharpe ratio
            mean_return_monthly = w.T @ mean_returns
            risk_monthly = math.sqrt(w.T @ covariance @ w)
            of_arithmetic_mean.rate_of_return = helpers.Float.annualize_return(mean_return_monthly)
            of_arithmetic_mean.risk = helpers.Float.annualize_risk(risk_monthly, mean_return_monthly)
            return -(of_arithmetic_mean.rate_of_return - rf_return) / of_arithmetic_mean.risk

        def of_geometric_mean(w: np.ndarray) -> float:
            portfolio_ror = helpers.Frame.get_portfolio_return_ts(w, assets_ror)
            # Rate of return
            mean_return_monthly = w.T @ mean_returns
            of_geometric_mean.rate_of_return = helpers.Frame.get_cagr(portfolio_ror)
            # Risk
            risk_monthly = portfolio_ror.std()
            of_geometric_mean.risk = helpers.Float.annualize_risk(risk_monthly, mean_return_monthly)
            return -(of_geometric_mean.rate_of_return - rf_return) / of_geometric_mean.risk

        if rate_of_return.lower() in {"cagr", "mean_return"}:
            rate_of_return = rate_of_return.lower()
        else:
            raise ValueError("rate_of_return must be 'cagr or 'mean_return'")

        mean_returns = assets_ror.mean()
        covariance = assets_ror.cov() if rate_of_return == "mean_return" else None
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

    def get_most_diversified_portfolio(
        self,
        target_return: float | None = None,
        monthly_return: bool = False,
    ) -> dict:
        """
        Calculate assets weights, annualized values for risk and return, Diversification ratio
        for the most diversified portfolio given the target return within given bounds.

        The most diversified portfolio has the largest Diversification Ratio.

        The Diversification Ratio is the ratio of the weighted average of assets risks divided by the portfolio risk.
        In this case risk is the annuilized standatd deviation for the rate of return .

        Returns
        -------
        dict
             Weights of assets and annualized values for risk, return and CAGR of the most diversified portfolio.

        Parameters
        ----------
        target_return : float, optional
            Rate of return value. The optimization process looks for a portfolio with the target_return
            and largest Diversification ratio. If not sepcifed global most diversified portfolio is obtained.
            Target return value can be in monthly or annual values depending on 'monthly_return' option.
        monthly_return : bool, default False
            Defines whether to use rate of return monthly (True) or annual (False) values.

        Examples
        --------
        >>> ls4 = ["SPY.US", "AGG.US", "VNQ.US", "GLD.US"]
        >>> x = ok.EfficientFrontierSingle(assets=ls4, ccy="USD", last_date="2021-12")
        >>> x.get_most_diversified_portfolio()  # get a global most diversified portfolio
        {'SPY.US': 0.19612726258395477,
        'AGG.US': 0.649730553241489,
        'VNQ.US': 0.020096313783052246,
        'GLD.US': 0.13404587039150392,
        'Mean return': 0.0637820844415733,
        'CAGR': 0.062355715886719176,
        'Risk': 0.05510135025563423,
        'Diversification ratio': 1.5665720501693001}

        It is possible to get the most diversified portfolio for a given target rate of return.
        Set `monthly_return=False` to use annual values for the rate of return.

        >>> x.get_most_diversified_portfolio(target_return=0.10, monthly_return=False)
        {'SPY.US': 0.3389762570274293,
        'AGG.US': 0.12915657041748244,
        'VNQ.US': 0.15083042115027034,
        'GLD.US': 0.3810367514048179,
        'Mean return': 0.10000000151051025,
        'CAGR': 0.09370688842211439,
        'Risk': 0.11725067815643951,
        'Diversification ratio': 1.4419864802150442}
        """
        if (not monthly_return) and (target_return is not None):
            target_return = helpers.Float.get_monthly_return_from_annual(target_return)
        ror = self.assets_ror
        n = self.assets_ror.shape[1]
        init_guess = np.repeat(1 / n, n)

        assets_mean_return = ror.mean()
        assets_annualized_risk = helpers.Float.annualize_risk(ror.std(), assets_mean_return)

        def objective_function(w: np.ndarray) -> float:
            weights = np.asarray(w)
            assets_sigma_weighted_sum = weights.T @ assets_annualized_risk

            portfolio_ror = helpers.Frame.get_portfolio_return_ts(w, ror)
            portfolio_mean_return_monthly = weights.T @ assets_mean_return
            portfolio_risk_monthly = portfolio_ror.std()

            objective_function.annual_risk = helpers.Float.annualize_risk(
                portfolio_risk_monthly, portfolio_mean_return_monthly
            )
            objective_function.annual_mean_return = helpers.Float.annualize_return(portfolio_mean_return_monthly)
            return -assets_sigma_weighted_sum / objective_function.annual_risk

        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        return_is_target = {
            "type": "eq",
            "fun": lambda weights: target_return - weights.T @ assets_mean_return,
        }
        constraints = (weights_sum_to_1,) if target_return is None else (weights_sum_to_1, return_is_target)

        # set optimizer
        weights = minimize(
            objective_function,
            init_guess,
            method="SLSQP",
            options={"disp": False},
            constraints=constraints,
            bounds=self.bounds,
        )
        if weights.success:
            # CAGR calculation
            portfolio_return_ts = helpers.Frame.get_portfolio_return_ts(weights.x, ror)
            cagr = helpers.Frame.get_cagr(portfolio_return_ts)
            asset_labels = self.get_assets_tickers()
            point = dict(zip(asset_labels, weights.x))  # noqa: B905
            point["Mean return"] = objective_function.annual_mean_return
            point["CAGR"] = cagr
            point["Risk"] = objective_function.annual_risk
            point["Diversification ratio"] = -weights.fun
            return point
        else:
            raise RuntimeError("No solutions were found")

    def optimize_return(self, option: str = "max") -> dict:
        """
        Find a portfolio with global max or min for the rate of return within given bounds.

        The objective function is an arithmetic mean of monthly Rate of return.

        Bounds are defined with 'bounds' property.

        Returns
        -------
        dict
            Weights of assets, risk and return of the portfolio.

        Parameters
        ----------
        option : {'max', 'min'}, default 'max'
            Find objective function global maximun if 'max' or global minimum if 'min'.

        Examples
        --------
        >>> ef = ok.EfficientFrontierSingle(["SPY.US", "AGG.US", "GLD.US"])
        >>> ef.optimize_return(option="max")
        {'Weights': array([1.00000000e+00, 1.94289029e-16, 1.11022302e-16]), 'Mean_return_monthly': 0.009144, 'Risk_monthly': 0.041956276163975015}

        The global maximum can be found with constrained optimization using bounds.

        >>> ef.bounds = ((0, 1.0), (0, 1.0), (0.20, 1.0))  # The portfolio should have at least 20% of GLD
        >>> ef.optimize_return(option="max")
        {'Weights': array([8.00000000e-01, 5.48172618e-16, 2.00000000e-01]), 'Mean_return_monthly': 0.008894299999999997, 'Risk_monthly': 0.035570987973869726}
        """
        ror = self.assets_ror
        n = self.assets_ror.shape[1]  # Number of assets
        init_guess = np.repeat(1 / n, n)
        # Set the objective function
        if option == "max":

            def objective_function(w: np.ndarray) -> float:
                month_return_value = w.T @ mean_returns
                return -month_return_value

        elif option == "min":

            def objective_function(w: np.ndarray) -> float:
                month_return_value = w.T @ mean_returns
                return month_return_value

        else:
            raise ValueError('option should be "max" or "min"')
        # construct the constraints
        mean_returns = ror.mean()
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        weights = minimize(
            objective_function,
            init_guess,
            method="SLSQP",
            constraints=(weights_sum_to_1,),
            bounds=self.bounds,
            options={
                "disp": False,
                "ftol": 1e-08,
            },  # 1e-06 is not enough to optimize monthly returns
        )
        if weights.success:
            portfolio_risk = helpers.Frame.get_portfolio_risk(weights.x, ror)
            if option.lower() == "max":
                optimized_return = -weights.fun
            else:
                optimized_return = weights.fun
            point = {
                "Weights": weights.x,
                "Mean_return_monthly": optimized_return,
                "Risk_monthly": portfolio_risk,
            }
            return point
        else:
            raise RuntimeError("No solutions were found")

    def minimize_risk(
        self,
        target_return: float,
        monthly_return: bool = False,
        tolerance: float = 1e-08,
    ) -> dict[str, float]:
        """
        Find minimal risk given the target return within given bounds.

        In Mean-Variance optimization the objective function is risk (standard deviation of return time series).

        Optimization returns a "point" on the Efficient Frontier with annualized values:

        - weights of assets
        - annualized mean rate of return
        - Compound annual growth rate (CAGR)
        - annualized risk (annualized value of standard deviation)

        Target return can have a monthly or annual value.

        Bounds are defined with 'bounds' property.

        Returns
        -------
        dict
            Point on the Efficient Frontier with assets weights and annualized values for mean return, CAGR, risk.

        Parameters
        ----------
        target_return : float
            Rate of return value. The optimization process looks for a portfolio with the target_return
            and minimum risk.
            Target return value can be in monthly or annual values depending on 'monthly_return' option.
        monthly_return : bool, default False
            Defines whether to use rate of return monthly (True) or annual (False) values.
        tolerance : float, default 1e-08
            Sets the accuracy for the solver.

        Examples
        --------
        >>> ef = ok.EfficientFrontierSingle(["SPY.US", "AGG.US", "GLD.US"], last_date="2021-07")
        >>> ef.minimize_risk(target_return=0.044, monthly_return=False)
        {'SPY.US': 0.03817252986735185,
        'AGG.US': 0.9618274701326482,
        'GLD.US': 0.0,
        'Mean return': 0.04400000000000004,
        'CAGR': 0.04335075344214023,
        'Risk': 0.037003608635098856}
        """
        if not monthly_return:
            target_return = helpers.Float.get_monthly_return_from_annual(target_return)
        ror = self.assets_ror
        return self._minimize_monthly_risk(target_return, tolerance, ror, ror.cov(), ror.mean())

    def _minimize_monthly_risk(
        self,
        target_return: float,
        tolerance: float,
        ror: pd.DataFrame,
        covariance: pd.DataFrame,
        mean_returns: pd.Series,
    ) -> dict[str, float]:
        n = ror.shape[1]
        init_guess = np.repeat(1 / n, n)

        def objective_function(w: np.ndarray) -> float:
            return math.sqrt(w.T @ covariance @ w)

        # construct the constraints
        weights_sum_to_1 = {"type": "eq", "fun": lambda weights: np.sum(weights) - 1}
        return_is_target = {
            "type": "eq",
            "fun": lambda weights: target_return - (weights.T @ mean_returns),
        }
        weights = minimize(
            objective_function,
            init_guess,
            method="SLSQP",
            constraints=(weights_sum_to_1, return_is_target),
            bounds=self.bounds,
            options={"disp": False, "ftol": tolerance},
        )
        best_x = weights.x if weights.success else None
        best_risk = weights.fun if weights.success else None

        # Corner guard: when the target return equals a single asset's own mean return
        # (e.g. the max-return frontier point), the 100% single-asset portfolio is feasible
        # and is a valid minimum-risk candidate, while SLSQP from the single equal-weights
        # start can fail to converge to that vertex of the bounds (scipy 1.18 reports
        # "Inequality constraints incompatible" there). Mirrors the guard in the rebalanced
        # EfficientFrontier.minimize_risk.
        corner_x = (
            self._single_asset_corner_weights(target_return, mean_returns)
            if type(self) is EfficientFrontierSingle
            else self._single_asset_corner_weights(target_return)
        )
        if corner_x is not None:
            corner_risk = objective_function(corner_x)
            if best_x is None or corner_risk < best_risk:
                best_x, best_risk = corner_x, corner_risk

        if best_x is None:
            raise RuntimeError("No solutions were found")

        # Calculate point of EF given optimal weights
        a_r = helpers.Float.annualize_return(target_return)
        a_risk = helpers.Float.annualize_risk(risk=best_risk, mean_return=target_return)
        # CAGR calculation
        portfolio_return_ts = helpers.Frame.get_portfolio_return_ts(best_x, ror)
        cagr = helpers.Frame.get_cagr(portfolio_return_ts)
        asset_labels = self.get_assets_tickers()
        point = dict(zip(asset_labels, best_x, strict=True))
        point["Mean return"] = a_r
        point["CAGR"] = cagr
        point["Risk"] = a_risk
        return point

    def _single_asset_corner_weights(self, target_return: float, means: pd.Series | None = None) -> np.ndarray | None:
        """
        Return the 100% single-asset weights whose monthly mean return equals target_return.

        The 100% single-asset portfolio is always feasible at its own mean return (when
        allowed by the bounds), so it is a deterministic candidate for the frontier corner
        points (e.g. the maximum-return point) where SLSQP started at the equal-weights
        vertex of the bounds can fail to converge. Returns None when no asset's mean return
        matches the target or the single-asset portfolio is outside the bounds.
        """
        ror = self.assets_ror
        if means is None:
            means = ror.mean()
        bounds = self.bounds
        for position, ticker in enumerate(ror.columns):
            if not np.isclose(means[ticker], target_return, rtol=0, atol=1e-12):
                continue
            weights = np.zeros(ror.shape[1])
            weights[position] = 1.0
            if bounds:
                lows = np.array([lo for lo, _ in bounds])
                highs = np.array([hi for _, hi in bounds])
                if np.any(weights < lows - 1e-12) or np.any(weights > highs + 1e-12):
                    continue  # the single-asset portfolio is not allowed by the bounds
            return weights
        return None

    def get_assets_tickers(self) -> list:
        return self._asset_labels(self._labels_mode)

    @property
    def mean_return_range(self) -> np.ndarray:
        """
        Calculate the range of mean monthly returns (from min to max).

        Number of values in the range is defined by 'n_points'.

        Returns
        -------
        numpy.ndarray
            Monthly rate of return values from min to max.

        Examples
        --------
        >>> ef = ok.EfficientFrontierSingle(["SPY.US", "AGG.US", "GLD.US"], last_date="2021-07")
        >>> ef.mean_return_range
        array([0.0033745 , 0.00367816, 0.00398182, 0.00428547, 0.00458913,
        0.00489279, 0.00519645, 0.00550011, 0.00580376, 0.00610742,
        0.00641108, 0.00671474, 0.00701839, 0.00732205, 0.00762571,
        0.00792937, 0.00823303, 0.00853668, 0.00884034, 0.009144  ])
        """
        if self.full_frontier:
            if self.bounds:
                min_return = self.optimize_return(option="min")["Mean_return_monthly"]
                max_return = self.optimize_return(option="max")["Mean_return_monthly"]
            else:
                er = self.assets_ror.mean()
                min_return = er.min()
                max_return = er.max()
        else:
            min_return = self.gmv_monthly[1]
            if self.bounds:
                max_return = self.optimize_return(option="max")["Mean_return_monthly"]
            else:
                er = self.assets_ror.mean()
                max_return = er.max()
        return np.linspace(min_return, max_return, self.n_points)

    @property
    def ef_points(self) -> pd.DataFrame:
        """
        Generate single period Efficient Frontier.

        Each point on the Efficient Frontier is a portfolio with optimized risk for a given return.

        The points are obtained through the constrained optimization process (optimization with bounds).
        Bounds are defined with 'bounds' property.

        Returns
        -------
        DataFrame
            Table of weights and risk/return values for the Efficient Frontier.
            The columns:

            - assets weights
            - CAGR (geometric mean)
            - Mean return (arithmetic mean)
            - Risk (standard deviation)

            All the values are annualized.

        Examples
        --------
        >>> assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> last_date = "2021-07"
        >>> y = ok.EfficientFrontierSingle(assets, last_date=last_date)
        >>> y.ef_points
                Risk  Mean return      CAGR        AGG.US        GLD.US        SPY.US
        0   0.037707     0.041254  0.040579  1.000000e+00  9.278755e-09  2.220446e-16
        1   0.036979     0.045042  0.044394  9.473684e-01  0.000000e+00  5.263158e-02
        2   0.038027     0.048842  0.048157  8.947368e-01  0.000000e+00  1.052632e-01
        3   0.040517     0.052655  0.051879  8.376442e-01  2.061543e-02  1.417404e-01
        4   0.043944     0.056481  0.055569  7.801725e-01  4.298194e-02  1.768455e-01
        5   0.048125     0.060320  0.059229  7.227015e-01  6.534570e-02  2.119528e-01
        6   0.052902     0.064171  0.062856  6.652318e-01  8.770367e-02  2.470646e-01
        7   0.058144     0.068035  0.066451  6.077632e-01  1.100558e-01  2.821809e-01
        8   0.063753     0.071912  0.070014  5.502956e-01  1.324040e-01  3.173004e-01
        9   0.069655     0.075802  0.073543  4.928283e-01  1.547504e-01  3.524213e-01
        10  0.075796     0.079704  0.077039  4.353613e-01  1.770958e-01  3.875429e-01
        11  0.082136     0.083620  0.080501  3.778987e-01  1.994207e-01  4.226806e-01
        12  0.088645     0.087549  0.083928  3.204253e-01  2.217953e-01  4.577794e-01
        13  0.095300     0.091491  0.087321  2.629559e-01  2.441514e-01  4.928926e-01
        14  0.102084     0.095446  0.090678  2.054869e-01  2.665062e-01  5.280069e-01
        15  0.108984     0.099414  0.093999  1.480175e-01  2.888623e-01  5.631202e-01
        16  0.115991     0.103395  0.097284  9.054789e-02  3.112196e-01  5.982325e-01
        17  0.123096     0.107389  0.100533  3.307805e-02  3.335779e-01  6.333441e-01
        18  0.132674     0.111397  0.103452  0.000000e+00  2.432182e-01  7.567818e-01
        19  0.161413     0.115418  0.103704  1.110223e-16  1.036379e-09  1.000000e+00

        To plot the Efficient Frontier use the DataFrame with the points data. Additionaly 'Plot.plot_assets()'
        can be used to show the assets in the chart.

        >>> import matplotlib.pyplot as plt

        >>> fig = plt.figure()
        >>> # Plot the assets points
        >>> y.plot_assets(kind="cagr")  # kind should be set to "cagr" as we take "CAGR" column from the ef_points.
        >>> ax = plt.gca()
        >>> # Plot the Efficient Frontier
        >>> df = y.ef_points
        >>> ax.plot(df["Risk"], df["CAGR"])  # we chose to plot CAGR which is geometric mean of return series
        >>> # Set the axis labels and the title
        >>> ax.set_title("Single period Efficient Frontier")
        >>> ax.set_xlabel("Risk (Standard Deviation)")
        >>> ax.set_ylabel("Return (CAGR)")
        >>> ax.legend()
        >>> plt.show()
        """
        self._sync_member_history()
        if self._ef_points.empty:
            target_rs = self.mean_return_range
            if type(self) is EfficientFrontierSingle and "minimize_risk" not in vars(self):
                ror = self.assets_ror
                covariance, means = ror.cov(), ror.mean()
                rows_list = [self._minimize_monthly_risk(x, 1e-8, ror, covariance, means) for x in target_rs]
            else:
                rows_list = [self.minimize_risk(x, monthly_return=True) for x in target_rs]
            df = pd.DataFrame.from_records(rows_list)
            df = helpers.Frame.change_columns_order(df, ["Risk", "Mean return", "CAGR"])
            self._ef_points = df
        return self._ef_points

    @property
    def mdp_points(self) -> pd.DataFrame:
        """
        Generate Most diversified portfolios frontier.

        Each point on the Most diversified portfolios frontier is a portfolio with optimized
        Diversification ratio for a given return.

        The points are obtained through the constrained optimization process (optimization with bounds).
        Bounds are defined with 'bounds' property.

        Returns
        -------
        DataFrame
            Table of weights and risk/return values for the Efficient Frontier.
            The columns:

            - assets weights
            - CAGR (geometric mean)
            - Mean return (arithmetic mean)
            - Risk (standard deviation)
            - Diversification ratio

            All the values are annualized.

        Examples
        --------
        >>> ls4 = ["SP500TR.INDX", "MCFTR.INDX", "RGBITR.INDX", "GC.COMM"]
        >>> y = ok.EfficientFrontierSingle(assets=ls4, ccy="RUB", last_date="2021-12", n_points=100)
        >>> y.mdp_points  # print mdp weights, risk, mean return, CAGR and Diversification ratio
                Risk  Mean return      CAGR  ...    MCFTR.INDX   RGBITR.INDX  SP500TR.INDX
        0   0.066040     0.094216  0.092220  ...  2.081668e-16  1.000000e+00  0.000000e+00
        1   0.064299     0.095342  0.093451  ...  0.000000e+00  9.844942e-01  5.828671e-16
        2   0.062761     0.096468  0.094670  ...  0.000000e+00  9.689885e-01  1.110223e-16
        3   0.061445     0.097595  0.095874  ...  5.828671e-16  9.534827e-01  0.000000e+00
        4   0.060364     0.098724  0.097065  ...  3.191891e-16  9.379769e-01  0.000000e+00
        ..       ...          ...       ...  ...           ...           ...           ...
        95  0.258857     0.205984  0.178346  ...  8.840844e-01  1.387779e-17  0.000000e+00
        96  0.266583     0.207214  0.177941  ...  9.130633e-01  3.469447e-18  0.000000e+00
        97  0.274594     0.208446  0.177432  ...  9.420422e-01  0.000000e+00  1.075529e-16
        98  0.282873     0.209678  0.176820  ...  9.710211e-01  2.428613e-17  6.938894e-18
        99  0.291402     0.210912  0.176103  ...  1.000000e+00  2.775558e-16  3.951094e-09
        [100 rows x 8 columns]

        To plot the Most diversification portfolios line use the DataFrame with the points data.
        Additionaly 'Plot.plot_assets()' can be used to show the assets in the chart.

        >>> import matplotlib.pyplot as plt

        >>> fig = plt.figure()
        >>> # Plot the assets points
        >>> y.plot_assets(kind="cagr")  # kind should be set to "cagr" as we take "CAGR" column from the ef_points.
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
            target_rs = self.mean_return_range
            rows_list = []  # Collect all rows to concatenate once at the end
            for x in target_rs:
                row = self.get_most_diversified_portfolio(target_return=x, monthly_return=True)
                rows_list.append(row)
            df = pd.DataFrame.from_records(rows_list)
            df = helpers.Frame.change_columns_order(df, ["Risk", "Mean return", "CAGR"])
            self._mdp_points = df
        return self._mdp_points

    def get_monte_carlo(self, n: int = 100, kind: str = "mean") -> pd.DataFrame:
        """
        Generate N random portfolios with Monte Carlo simulation.

        Risk (annualized standard deviation) and Return (CAGR) are calculated for a set of random weights.

        Returns
        -------
        DataFrame
            Table with Return, Risk and weights values for random portfolios.

        Parameters
        ----------
        n : int, default 100
            Number of random portfolios to generate with Monte Carlo simulation.
        kind : {'mean','cagr'}, default 'mean'
            Use CAGR for return if kind='cagr', or annualized arithmetic mean if kind='mean'.

        Notes
        -----
        Covariance and mean returns are prepared once per call. Portfolio metrics
        use float64 NumPy batches of at most 4096 weight vectors; the returned
        table and generated weights still scale with the number of portfolios.

        Examples
        --------
        >>> assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> last_date = "2021-07"
        >>> base_currency = "EUR"
        >>> y = ok.EfficientFrontierSingle(assets, ccy=base_currency, last_date=last_date)
        >>> y.get_monte_carlo(n=10)  # generate 10 random portfolios
               Risk    Return    SPY.US    AGG.US    GLD.US
        0  0.099168  0.101667  0.470953  0.205227  0.323819
        1  0.099790  0.076282  0.070792  0.558928  0.370280
        2  0.129312  0.106620  0.274261  0.050524  0.675215
        3  0.102031  0.083311  0.129375  0.443444  0.427182
        4  0.102956  0.105136  0.489213  0.146174  0.364614
        5  0.095690  0.091834  0.297122  0.335066  0.367812
        6  0.103747  0.090285  0.203408  0.334694  0.461898
        7  0.148311  0.099617  0.082660  0.120871  0.796470
        8  0.115780  0.082983  0.042871  0.422335  0.534794
        9  0.093903  0.088553  0.266303  0.387332  0.346365

        To plot Monte Carlo simulation result it's useful to combine in with the Efficien Frontier chart.
        Additionaly assets points could be plotted with 'Plot.plot_assets()'.

        >>> import matplotlib.pyplot as plt

        >>> fig = plt.figure()
        >>> # Plot the assets points (optional).
        >>> # The same first and last dates, base currency and return type should be used.
        >>> y.plot_assets(kind="cagr")
        >>> ax = plt.gca()
        >>> # Plot random portfolios risk-return points.
        >>> mc = y.get_monte_carlo(n=1000, kind="cagr")
        >>> ax.scatter(mc.Risk, mc.CAGR, linewidth=0, color="green")
        >>> # Plot the Efficient (optional)
        >>> df = y.ef_points
        >>> ax.plot(df["Risk"], df["CAGR"], color="black", linestyle="dashed", linewidth=3)
        >>> # Set the title and axis labels
        >>> ax.set_title("Single period Efficient Frontier & Monte Carlo simulation")
        >>> ax.set_xlabel("Risk (Standard Deviation)")
        >>> ax.set_ylabel("CAGR")
        >>> ax.legend()
        >>> plt.show()
        """
        weights_series = helpers.Float.get_random_weights(n, self.assets_ror.shape[1], self.bounds)

        return self._get_portfolio_points(weights_series, kind)

    def get_grid_portfolios(self, step: float = 0.10, kind: str = "mean", max_points: int = 100_000) -> pd.DataFrame:
        """
        Generate portfolios for all weight combinations on a grid.

        Weights are enumerated with a fixed step that must divide 1.0 evenly
        (e.g. 0.05, 0.10, 0.20, 0.25, 0.50). Per-asset ``bounds`` are respected.

        Parameters
        ----------
        step : float, default 0.10
            Weight increment (e.g. 0.10 for 10 %).
        kind : {'mean', 'cagr'}, default 'mean'
            Use CAGR if kind='cagr', or annualized arithmetic mean if kind='mean'.
        max_points : int, default 100_000
            Guardrail on the number of grid portfolios. The point count grows
            combinatorially with the number of assets and ``1 / step``; an
            oversized request raises ``ValueError`` before enumeration instead
            of hanging. Raise it to allow larger grids at the cost of runtime.

        Returns
        -------
        DataFrame
            Table with Risk, Return (or CAGR) and asset weights for every grid portfolio.

        Notes
        -----
        Covariance and mean returns are prepared once per call. Portfolio metrics
        use float64 NumPy batches of at most 4096 weight vectors; the returned
        table and generated weights still scale with the number of portfolios.

        Examples
        --------
        >>> assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> y = ok.EfficientFrontierSingle(assets, ccy="USD", last_date="2021-07")
        >>> y.get_grid_portfolios(step=0.25)
               Risk    Return    SPY.US    AGG.US    GLD.US
        0  ...       ...       ...       ...       ...
        """
        weights_series = helpers.Float.get_grid_weights(
            w_shape=self.assets_ror.shape[1], step=step, bounds=self.bounds, max_points=max_points
        )
        return self._get_portfolio_points(weights_series, kind)

    # Limit temporary weight/covariance products independently of portfolio count.
    _BATCH_SIZE = 4096

    def _get_portfolio_points(self, weights_series: pd.Series, kind: str) -> pd.DataFrame:
        """Evaluate single-period weights in float64 chunks, preparing statistics once."""
        second_column = "Return" if kind == "mean" else "CAGR"
        if weights_series.empty:
            # Retain the existing empty-request validation in change_columns_order.
            return helpers.Frame.change_columns_order(pd.DataFrame(), ["Risk", second_column])

        covariance = self.assets_ror.cov().to_numpy(dtype=np.float64)
        means = self.assets_ror.mean().to_numpy(dtype=np.float64)
        asset_labels = self.get_assets_tickers()
        chunks = []
        for start in range(0, len(weights_series), self._BATCH_SIZE):
            weights = np.stack(weights_series.iloc[start : start + self._BATCH_SIZE]).astype(np.float64, copy=False)
            variance = np.sum((weights @ covariance) * weights, axis=1)
            if np.any(variance < 0):
                # Pairwise covariance with missing observations can be indefinite.
                # Match math.sqrt in the scalar helper instead of emitting NaNs.
                raise ValueError("math domain error")
            monthly_risk = np.sqrt(variance)
            monthly_mean = weights @ means
            risk = helpers.Float.annualize_risk(monthly_risk, monthly_mean)
            mean_return = helpers.Float.annualize_return(monthly_mean)
            # A dict retains the scalar path's last-weight-wins duplicate labels.
            columns = dict(zip(asset_labels, weights.T))  # noqa: B905
            columns["Risk"] = risk
            if kind.lower() == "cagr":
                columns["CAGR"] = helpers.Float.approx_return_risk_adjusted(mean_return, risk)
            elif kind.lower() == "mean":
                columns["Return"] = mean_return
            else:
                raise ValueError('kind should be "mean" or "cagr"')
            chunks.append(pd.DataFrame(columns))
        result = pd.concat(chunks, ignore_index=True)
        return helpers.Frame.change_columns_order(result, ["Risk", second_column])

    def plot_transition_map(self, x_axe: str = "risk", figsize: tuple | None = None) -> Axes:
        """
        Plot Transition Map for optimized portfolios on the single period Efficient Frontier.

        Transition Map shows the relation between asset weights and optimized portfolios properties:

        - CAGR (Compound annual growth rate)
        - Risk (annualized standard deviation of return)

        Wights are displayed on the y-axis.
        CAGR or Risk - on the x-axis.

        Constrained optimization with weights bounds is available.

        Returns
        -------
        Axes : 'matplotlib.axes._subplots.AxesSubplot'

        Parameters
        ----------
        x_axe : {'risk', 'cagr'}, default 'risk'
            Show the relation between weights and CAGR (if 'cagr') or between weights and Risk (if 'risk').
            CAGR or Risk are displayed on the x-axis.

        figsize : (float, float), optional
            Figure size: width, height in inches.
            If None default matplotlib size is taken: [6.4, 4.8]

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> x = ok.EfficientFrontierSingle(["SPY.US", "AGG.US", "GLD.US"], ccy="USD", inflation=False)
        >>> x.plot_transition_map()
        >>> plt.show()

        Transition Map with default setting show the relation between Risk (stanrd deviation) and assets weights for
        optimized portfolios.
        The same relation for CAGR can be shown setting x_axe='cagr'.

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
            ):  # select only columns with tickers
                ax.plot(ef[x_axe], ef.loc[:, i], linestyle=next(linestyle), label=i)
        ax.set_xlim(ef[x_axe].min(), ef[x_axe].max())
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Weights of assets")
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        return ax

    def plot_pair_ef(self, tickers="tickers", figsize: tuple | None = None) -> Axes:
        """
        Plot Efficient Frontier of every pair of assets.

        Efficient Frontier is a set of portfolios which satisfy the condition that no other portfolio exists
        with a higher expected return but with the same risk (standard deviation of return).

        Arithmetic mean (expected return) is used for optimized portfolios.

        Returns
        -------
        Axes : 'matplotlib.axes._subplots.AxesSubplot'

        Parameters
        ----------
        tickers : {'tickers', 'names', 'local_names'} or list of str, default 'tickers'
            Annotation type for assets.
            'tickers' - assets symbols are shown in form of 'SPY.US'
            'names' - assets names are used like - 'SPDR S&P 500 ETF Trust'
            'local_names' - native-language names (e.g. 'Сбербанк' / '贵州茅台')
            To show custom annotations for each asset pass the list of names.

        figsize: (float, float), optional
            Figure size: width, height in inches.
            If None default matplotlib size is taken: [6.4, 4.8]

        Notes
        -----
        It should be at least 3 assets.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> ls4 = ["SPY.US", "BND.US", "GLD.US", "VNQ.US"]
        >>> curr = "USD"
        >>> last_date = "2021-07"
        >>> ef = ok.EfficientFrontierSingle(ls4, ccy=curr, last_date=last_date)
        >>> ef.plot_pair_ef()
        >>> plt.show()

        It can be useful to plot the full Efficent Frontier (EF) with optimized 4 assets portfolios
        together with the EFs for each pair of assets.

        >>> ef4 = ok.EfficientFrontierSingle(assets=ls4, ccy=curr, n_points=100)
        >>> df4 = ef4.ef_points
        >>> fig = plt.figure()
        >>> # Plot Efficient Frontier of every pair of assets. Optimized portfolios will have 2 assets.
        >>> ef4.plot_pair_ef()  # mean return is used for optimized portfolios.
        >>> ax = plt.gca()
        >>> # Plot the full Efficient Frontier for 4 asset portfolios.
        >>> ax.plot(df4["Risk"], df4["Mean return"], color="black", linestyle="--")
        >>> plt.show()
        """
        if len(self.symbols) < 3:
            raise ValueError("The number of symbols cannot be less than 3")
        # self._verify_axes()
        bool_inflation = hasattr(self, "inflation")
        fig, ax = plt.subplots(figsize=figsize)
        for i in itertools.combinations(self.asset_obj_dict.values(), 2):
            sym_pair = list(i)
            index0 = self.symbols.index(sym_pair[0].symbol)
            index1 = self.symbols.index(sym_pair[1].symbol)
            bounds_pair = (self.bounds[index0], self.bounds[index1])
            ef = EfficientFrontierSingle(
                assets=sym_pair,
                ccy=self.currency,
                first_date=self.first_date,
                last_date=self.last_date,
                inflation=bool_inflation,
                full_frontier=True,
                bounds=bounds_pair,
                n_points=self.n_points,
            ).ef_points
            ax.plot(ef["Risk"], ef["Mean return"])
        self.plot_assets(kind="mean", tickers=tickers)
        return ax

    def plot_cml(self, rf_return: float = 0, y_axe: str = "cagr", figsize: tuple | None = None) -> Axes:
        """
        Plot Capital Market Line (CML).

        The Capital Market Line (CML) is the tangent line drawn from the point of the risk-free asset (volatility is
        zero) to the point of tangency portfolio or Maximum Sharpe Ratio (MSR) point.

        The slope of the CML is the Sharpe ratio of the tangency portfolio.

        Parameters
        ----------
        rf_return : float, default 0
            Risk-free rate of return.

        y_axe : {'cagr', 'mean_return'}, default 'cagr'
            Show the relation between Risk and CAGR (if 'cagr') or
            between Risk and Mean rate of return (if 'mean_return').
            CAGR or Mean Rate of Return are displayed on the y-axis.

        figsize : (float, float), optional
            Figure size: width, height in inches.
            If None default matplotlib size is taken: [6.4, 4.8]

        Returns
        -------
        Axes : 'matplotlib.axes._subplots.AxesSubplot'

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> three_assets = ["SPY.US", "AGG.US", "GLD.US"]
        >>> ef = ok.EfficientFrontierSingle(assets=three_assets, ccy="USD", full_frontier=True)
        >>> ef.plot_cml(rf_return=0.05, y_axe="cagr")  # Risk-Free return is 5%
        >>> plt.show()
        """
        if y_axe.lower() not in {"cagr", "mean_return"}:
            raise ValueError("rate_of_return must be 'cagr' or 'mean_return'")
        y_axe = y_axe.lower()
        y_axe_annotation = "CAGR" if y_axe == "cagr" else "Mean return"

        ef = self.ef_points
        tg = self.get_tangency_portfolio(rf_return=rf_return, rate_of_return=y_axe)
        fig, ax = plt.subplots(figsize=figsize)

        ax.plot(ef.Risk, ef[y_axe_annotation], color="black")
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
        returns = helpers.Float.annualize_return(self.assets_ror.mean())
        ax.set_ylim(0, max(returns) * 1.1)  # height is 10% more than max return
        ax.set_xlim(0, max(risks) * 1.1)  # width is 10% more than max risk
        # plot the assets
        self.plot_assets(kind="mean" if y_axe == "mean_return" else "cagr")
        return ax
