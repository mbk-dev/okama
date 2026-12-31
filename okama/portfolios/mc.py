from __future__ import annotations  # noqa: I001

import logging
import math
import re

import pandas as pd
import numpy as np
import scipy
import statsmodels.api as sm
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from okama import settings
from okama.common import validators
from okama.portfolios import dcf as dcf
from okama.common.helpers import tails, helpers

# Module-level logger
logger = logging.getLogger(__name__)


def _current_month() -> pd.Period:
    return pd.Period.now("M")


def _monthly_parameters(distribution: str, parameters: tuple | None, annual: bool) -> tuple | None:
    """Convert explicit annual simple return moments once, before updating a model."""
    if not isinstance(annual, bool):
        raise TypeError("annual must be a bool.")
    if not annual:
        return parameters

    values = validators.validate_annual_parameters(distribution, parameters)
    mean, risk = values[-2:]
    # For independent gross returns, E[G²] / E[G]² compounds over months.
    # log1p and expm1 preserve small risks when the ratio is close to one.
    months = settings._MONTHS_PER_YEAR
    log_mean = math.log1p(mean) / months
    relative_risk = risk / (1 + mean)
    log_ratio = math.log1p(relative_risk * relative_risk) / months
    if not math.isfinite(log_ratio) or (risk > 0 and log_ratio == 0):
        raise ValueError("Annual risk is outside the supported range for monthly conversion.")
    if distribution == "lognorm":
        return math.sqrt(log_ratio), -1.0, math.exp(log_mean - log_ratio / 2)
    monthly_mean = math.expm1(log_mean)
    sigma = math.exp(log_mean) * math.sqrt(math.expm1(log_ratio))
    if distribution == "t":
        df = values[0]
        return df, monthly_mean, sigma * math.sqrt((df - 2) / df)
    return monthly_mean, sigma


def _bootstrap_tail_statistics(samples: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute bootstrap quantiles and inclusive lower-tail means in one batch."""
    quantiles = np.quantile(samples, alpha, axis=1)
    selected = samples <= quantiles[:, None]
    counts = selected.sum(axis=1)
    sums = np.sum(samples, axis=1, where=selected)
    means = np.full(quantiles.shape, np.nan)
    np.divide(sums, counts, out=means, where=counts > 0)
    return quantiles, means


def _resolve_params_for_t(ror: pd.Series, parameters: tuple | None) -> tuple[float, float, float]:
    """Resolve (df, loc, scale) for Student's t, fitting whatever is not given."""
    if parameters is None or all(x is None for x in parameters):
        v, loc, scale = scipy.stats.t.fit(ror)
    else:
        if None in parameters:
            v, loc, scale = scipy.stats.t.fit(ror)
            v = parameters[0] if parameters[0] is not None else v
            loc = parameters[1] if parameters[1] is not None else loc
            scale = parameters[2] if parameters[2] is not None else scale
        else:
            v, loc, scale = parameters
    return float(v), float(loc), float(scale)


def _resolve_params_for_lognormal(ror: pd.Series, parameters: tuple | None) -> tuple[float, float, float]:
    """Resolve (shape, loc, scale) for the lognormal, with loc fixed at -1."""
    if parameters is None or all(x is None for x in parameters):
        # Fit lognormal to r with loc fixed at -1 so support is (-1, infinity)
        shape, _, scale = scipy.stats.lognorm.fit(ror, floc=-1.0)
    else:
        if None in parameters:
            shape, _, scale = scipy.stats.lognorm.fit(ror, floc=-1.0)
            shape = parameters[0] if parameters[0] is not None else shape
            scale = parameters[2] if parameters[2] is not None else scale
        else:
            shape, loc, scale = parameters
    return float(shape), -1.0, float(scale)


def _resolve_params_for_normal(ror: pd.Series, parameters: tuple | None) -> tuple[float, float]:
    """Resolve (mu, sigma) for the normal distribution."""
    if parameters is None or all(x is None for x in parameters):
        mu, std = ror.mean(), ror.std()
    else:
        if None in parameters:
            mu, std = ror.mean(), ror.std()
            mu = parameters[0] if parameters[0] is not None else mu
            std = parameters[1] if parameters[1] is not None else std
        else:
            mu, std = parameters
    return float(mu), float(std)


def resolve_distribution_parameters(
    ror: pd.Series | None,
    distribution: str,
    distribution_parameters: tuple | None,
) -> tuple[float, ...]:
    """Resolve a fully specified parameter tuple for `distribution`.

    Without `ror`, every parameter is required. Otherwise, missing values
    are estimated from the historical series.
    This is the pure counterpart of `MonteCarlo.get_parameters_for_distribution`
    and reads nothing but the three arguments, which is what lets `FinPlan`
    resolve parameters per stage without touching a portfolio's `dcf.mc`.
    """
    if ror is None:
        return validators.validate_standalone_parameters(distribution, distribution_parameters)
    match distribution:
        case "norm":
            return _resolve_params_for_normal(ror, distribution_parameters)
        case "lognorm":
            return _resolve_params_for_lognormal(ror, distribution_parameters)
        case "t":
            return _resolve_params_for_t(ror, distribution_parameters)
        case _:
            raise ValueError("Unknown distribution: " + distribution)


def generate_returns_ts(
    ror: pd.Series | None,
    distribution: str,
    distribution_parameters: tuple | None,
    n_paths: int,
    index: pd.PeriodIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Draw a Monte Carlo monthly return matrix of shape (len(index), n_paths).

    Supply complete monthly parameters when `ror` is None. With historical
    returns, missing distribution parameters are estimated from `ror`.
    The caller owns the random generator, so a plan can give each stage its own
    stream while keeping one plan-level seed.
    """
    parameters = resolve_distribution_parameters(ror, distribution, distribution_parameters)
    n_rows = len(index)
    match distribution:
        case "norm":
            random_returns = rng.normal(parameters[0], parameters[1], (n_rows, n_paths))
        case "lognorm" | "t" if (
            type(rng) is np.random.Generator
            and type(n_paths) is int
            and parameters[0] > 0
            and parameters[2] > 0
            and np.isfinite(parameters).all()
        ):
            # Preserve the distribution's draw order and transform the owned sample in place.
            shape, loc, scale = parameters
            if distribution == "t":
                random_returns = rng.standard_t(shape, size=(n_rows, n_paths))
            else:
                random_returns = rng.standard_normal((n_rows, n_paths))
                random_returns *= shape
                np.exp(random_returns, out=random_returns)
            random_returns *= scale
            random_returns += loc
        case "lognorm":
            random_returns = scipy.stats.lognorm(parameters[0], loc=parameters[1], scale=parameters[2]).rvs(
                size=[n_rows, n_paths], random_state=rng
            )
        case "t":
            random_returns = scipy.stats.t(df=parameters[0], loc=parameters[1], scale=parameters[2]).rvs(
                size=[n_rows, n_paths], random_state=rng
            )
        case _:
            raise ValueError("Unknown distribution type.")
    return pd.DataFrame(data=random_returns, index=index, copy=False)


class MonteCarlo:
    """
    Simulate monthly simple returns from explicit parameters or portfolio history.

    Parameters
    ----------
    parent : PortfolioDCF or None, default None
        Omit for an offline simulation. A portfolio supplies its historical
        returns for fitting and diagnostics through ``portfolio.dcf.mc``.
    distribution : {'norm', 'lognorm', 't'}, default 'norm'
        Distribution of monthly returns.
    distribution_parameters : tuple or None, default None
        Supply finite monthly parameters without a portfolio when using the default annual=False.

        - 'norm' takes (mean, sigma) with nonnegative standard deviation.
        - 'lognorm' takes (shape, -1, scale) with positive shape and scale.
        - 't' takes (df, loc, scale) with df above 2 and positive scale.

        With a portfolio, missing parameters are estimated from historical
        returns. For example, ``(3, None, None)`` fixes the degrees of freedom
        of Student's t and estimates the location and scale.
    period : int, default 25
        Forecast horizon in whole years.
    mc_number : int, default 100
        Number of simulated paths.
    seed : int or None, default None
        Nonnegative random seed for reproducible draws.
    start : str or None, default None
        First simulated month (``YYYY-MM``). Defaults to the current month
        at construction. A portfolio always uses its last month instead.

    annual : bool, default False
        With True, supply the mean and standard deviation of the one-year
        simple return as decimals, (mean, risk) for norm and lognorm or
        (df, mean, risk) for t. The mean must exceed -1. Risk must be
        positive except that norm allows zero. All values are required.
        Assuming independent months, the model matches the first two
        compounded moments. The mean is not a target CAGR.
        Conversion happens once. The distribution_parameters property
        always reads and accepts monthly parameters. Draws remain monthly.

    Examples
    --------
    >>> annual_mc = ok.MonteCarlo(distribution="lognorm", distribution_parameters=(0.07, 0.15), annual=True,
    ...                          period=1, mc_number=3, seed=42)
    >>> annual_mc.monte_carlo_returns_ts.shape
    (12, 3)
    >>> mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03), period=1, mc_number=3, seed=42)
    >>> mc.monte_carlo_returns_ts.shape
    (12, 3)
    >>> pf = ok.Portfolio(first_date="2015-01", last_date="2024-10")
    >>> pf.dcf.set_mc_parameters(distribution="t", period=10, mc_number=100)
    >>> pf.dcf.mc.monte_carlo_returns_ts.shape
    (120, 100)
    """

    def __init__(
        self,
        parent: dcf.PortfolioDCF | None = None,
        distribution: str = "norm",
        distribution_parameters: tuple | None = None,
        period: int = 25,
        mc_number: int = 100,
        seed: int | None = None,
        *,
        start: str | None = None,
        annual: bool = False,
    ) -> None:
        distribution_parameters = _monthly_parameters(distribution, distribution_parameters, annual)
        self.parent = parent
        self._returns_revision = 0
        if parent is None:
            if start is not None and (
                not isinstance(start, str) or not re.fullmatch(r"[0-9]{4}-(0[1-9]|1[0-2])", start)
            ):
                raise ValueError("start must be a month in YYYY-MM format.")
            self._start = _current_month() if start is None else pd.Period(start, freq="M")
            self.ror = None
            self._set_standalone_parameters(distribution, distribution_parameters, period, mc_number, seed)
        else:
            if start is not None:
                raise ValueError("A portfolio supplies the start month from its history.")
            if parent.parent is None:
                raise ValueError("A standalone DCF cannot supply portfolio history.")
            self.ror = parent.parent.ror
            self._distribution = distribution
            self._distribution_parameters = distribution_parameters
            self._period = period
            self._mc_number = mc_number
            self._seed = seed
            self._reset_draw()

    @property
    def ror(self) -> pd.Series | None:
        self._sync_history()
        return self.__dict__["ror"]

    @ror.setter
    def ror(self, value: pd.Series | None) -> None:
        self.__dict__["ror"] = value
        if self.parent is not None:
            self._history_revision = self.parent.parent._history_revision

    def _sync_history(self) -> None:
        if self.parent is None:
            return
        portfolio = self.parent.parent
        portfolio._sync_member_history()
        # A separate simulation is not updated by the portfolio's own DCF.
        if getattr(self, "_history_revision", None) != portfolio._history_revision:
            self.ror = portfolio.ror
            self._reset_draw()

    def _set_standalone_parameters(
        self, distribution: str, distribution_parameters: tuple | None, period: int, mc_number: int, seed: int | None
    ) -> None:
        """Validate a complete model before replacing the settings of a shared draw."""
        parameters = validators.validate_standalone_parameters(distribution, distribution_parameters)
        self._validate_integer("period", period)
        self._validate_integer("mc_number", mc_number)
        if seed is not None:
            self._validate_integer("seed", seed, minimum=0)
        self._distribution = distribution
        self._distribution_parameters = parameters
        self._period = period
        self._mc_number = mc_number
        self._seed = seed
        self._reset_draw()

    def _validate_integer(self, name: str, value: int, minimum: int = 1) -> None:
        if self.parent is None and isinstance(value, bool):
            raise TypeError(f"{name} must be an integer.")
        validators.validate_integer(
            name,
            value,
            min_value=minimum if self.parent is None else None,
            inclusive=True,
            custom_min_message=f"{name} must be at least {minimum}.",
        )

    def __repr__(self) -> str:
        source = (
            {"First return month": self._start}
            if self.parent is None
            else {"Portfolio symbol": self.parent.parent.symbol}
        )
        resolved_params = tuple(round(p, 2) for p in self.get_parameters_for_distribution())
        dic = {
            **source,
            "Monte Carlo distribution": self.distribution,
            "Distribution parameters": self.distribution_parameters,
            "Distribution parameters after resolving": resolved_params,
            "Monte Carlo period": self.period,
            "Monte Carlo number": self.mc_number,
        }
        return repr(pd.Series(dic))

    @property
    def distribution(self) -> str:
        """Monthly return distribution, one of ``norm``, ``lognorm`` and ``t``."""
        return self._distribution

    @distribution.setter
    def distribution(self, distribution: str) -> None:
        validators.validate_distribution(distribution)
        if self.parent is None and distribution != self.distribution:
            raise ValueError(
                "To change the standalone distribution, supply all parameters via "
                "PortfolioDCF.set_mc_parameters() or create a new MonteCarlo."
            )
        self._clear_cf_cache()
        self._distribution = distribution

    @property
    def distribution_parameters(self) -> tuple | None:
        """Monthly distribution parameters. Missing values require portfolio history."""
        return self._distribution_parameters

    @distribution_parameters.setter
    def distribution_parameters(self, parameters: tuple | None) -> None:
        if self.parent is None:
            parameters = validators.validate_standalone_parameters(self.distribution, parameters)
        else:
            validators.validate_distribution_parameters(self.distribution, parameters)
        self._clear_cf_cache()
        self._distribution_parameters = parameters

    @property
    def period(self) -> int:
        """Forecast horizon in whole years."""
        return self._period

    @period.setter
    def period(self, period: int) -> None:
        self._validate_integer("period", period)
        self._clear_cf_cache()
        self._period = period

    @property
    def mc_number(self) -> int:
        """Number of simulated paths."""
        return self._mc_number

    @mc_number.setter
    def mc_number(self, mc_number: int) -> None:
        self._validate_integer("mc_number", mc_number)
        self._clear_cf_cache()
        self._mc_number = mc_number

    @property
    def seed(self) -> int | None:
        """
        Random seed for Monte Carlo return generation.

        If `None`, each regeneration draws fresh randomness. Set an integer for
        reproducible scenarios. Changing the seed (or any other Monte Carlo
        parameter) invalidates the cached return draw.

        Returns
        -------
        int or None
            The configured random seed.
        """
        return self._seed

    @seed.setter
    def seed(self, seed: int | None) -> None:
        if seed is not None:
            self._validate_integer("seed", seed, minimum=0)
        self._clear_cf_cache()
        self._seed = seed

    def _clear_cf_cache(self) -> None:
        if self.parent is not None:
            self.parent._monte_carlo_wealth_fv = pd.DataFrame(dtype=float)
            self.parent._monte_carlo_cash_flow_fv = pd.DataFrame(dtype=float)
        self._reset_draw()

    def _reset_draw(self) -> None:
        """Discard cached data while keeping the revision monotonic for every consumer."""
        self._returns_ts_cache: pd.DataFrame | None = None
        self._returns_snapshot: np.ndarray | None = None
        self._returns_snapshot_index: pd.Index | None = None
        self._returns_snapshot_columns: pd.Index | None = None
        self._returns_snapshot_nan = False
        self._cagr_cache: pd.Series | None = None
        self._cagr_revision: int | None = None

    def _returns_state(self) -> int | None:
        """Observe the latest mutable draw once for all derived result caches."""
        returns = self.monte_carlo_returns_ts
        if type(returns) is not pd.DataFrame:
            return None
        values = returns.to_numpy(copy=False)
        if values.dtype != np.dtype("float64") or not returns.dtypes.eq(np.dtype("float64")).all():
            self._returns_snapshot = None
            return None
        same_axes = (
            self._returns_snapshot_index is not None
            and self._returns_snapshot_columns is not None
            and returns.index.identical(self._returns_snapshot_index)
            and returns.columns.identical(self._returns_snapshot_columns)
        )
        same = (
            same_axes
            and self._returns_snapshot is not None
            and np.array_equal(values, self._returns_snapshot, equal_nan=self._returns_snapshot_nan)
        )
        if not same:
            self._returns_snapshot = np.array(values, copy=True, order="K")
            self._returns_snapshot_index = returns.index.copy(deep=True)
            self._returns_snapshot_columns = returns.columns.copy(deep=True)
            self._returns_snapshot_nan = bool(np.isnan(values).any())
            self._returns_revision += 1
        return self._returns_revision

    def _require_history(self) -> pd.Series:
        if self.ror is None:
            raise ValueError("This operation requires historical portfolio returns.")
        return self.ror

    def backtesting_error(self, var_level: int = 5) -> dict:
        """
        Calculate Backtesting Error as the difference between empirical and theoretical
        risk measures (VaR, CVaR) and arithmetic mean.

        Parameters
        ----------
        var_level : int, default 5
            Confidence level in percent for Value-at-Risk (VaR) and Conditional
            Value-at-Risk (CVaR). For example, 5 corresponds to 5% left tail.

        Returns
        -------
        dict
            Dictionary with the following keys:

            - 'delta_arithmetic_mean': float
                Difference between the theoretical and empirical arithmetic mean
                of returns.
            - 'delta_var': float
                Difference between empirical and theoretical Value-at-Risk at the
                specified level.
            - 'delta_cvar': float
                Difference between empirical and theoretical Conditional
                Value-at-Risk at the specified level.
        """
        history = self._require_history()
        parameters = self.get_parameters_for_distribution()
        # Var CVaR
        var_theor = tails.var_theoretical(distr=self.distribution, alpha=var_level / 100, args=parameters)
        cvar_theor = tails.cvar_theoretical(distr=self.distribution, alpha=var_level / 100, args=parameters)
        var_emp = -helpers.Frame.get_var_historic(ror=history, level=var_level)
        cvar_emp = -helpers.Frame.get_cvar_historic(ror=history, level=var_level)
        delta_var = var_emp - var_theor
        delta_cvar = cvar_emp - cvar_theor
        # Arithmetic mean
        match self.distribution:
            case "norm":
                mean_t = parameters[0]
            case "lognorm":
                mean_t = scipy.stats.lognorm.mean(*parameters)
            case "t":
                mean_t = parameters[1]
            case _:
                raise ValueError("Unknown distribution: " + self.distribution)
        delta_arithmetic_mean = mean_t - history.mean()
        return {
            "delta_arithmetic_mean": float(delta_arithmetic_mean),
            "delta_var": float(delta_var),
            "delta_cvar": float(delta_cvar),
        }

    def optimize_df_for_students(self, var_level: int) -> float:
        """
        Find degrees of freedom for the t-distribution that best match empirical VaR and CVaR.

        The method minimizes the squared error between theoretical and empirical VaR/CVaR
        using `scipy.optimize.minimize_scalar` with bounds (2.1, 50).

        Parameters
        ----------
        var_level : int
            Confidence level in percent for Value-at-Risk (VaR) and Conditional Value-at-Risk
            (CVaR). Must be in [1, 99].

        Returns
        -------
        float
            Estimated degrees of freedom for Student's t-distribution.

        Raises
        ------
        ValueError
            If `var_level` is outside [1, 99].

        """
        if var_level not in range(1, 100):
            raise ValueError("var_level must be in [1, 99]")
        history = self._require_history()
        _, loc, scale = self._get_params_for_t()
        var_emp = -helpers.Frame.get_var_historic(ror=history, level=var_level)
        cvar_emp = -helpers.Frame.get_cvar_historic(ror=history, level=var_level)

        def loss(df):
            var_theor = tails.var_t(alpha=var_level / 100, v=df, loc=loc, scale=scale)
            cvar_theor = tails.cvar_t(alpha=var_level / 100, v=df, loc=loc, scale=scale)
            return (var_theor - var_emp) ** 2 + (cvar_theor - cvar_emp) ** 2

        res = scipy.optimize.minimize_scalar(loss, bounds=(2.1, 50), method="bounded")
        return float(res.x)

    def _get_params_for_t(self) -> tuple[float, float, float]:
        return _resolve_params_for_t(self.ror, self.distribution_parameters)

    def _get_params_for_lognormal(self) -> tuple[float, float, float]:
        return _resolve_params_for_lognormal(self.ror, self.distribution_parameters)

    def _get_params_for_normal(self) -> tuple[float, float]:
        return _resolve_params_for_normal(self.ror, self.distribution_parameters)

    def get_parameters_for_distribution(self) -> tuple[float, ...]:
        """
        Resolve and return fully specified parameters for the current distribution.

        Standalone simulations return their explicit monthly parameters.
        With a portfolio, historical returns supply any missing values.

        Returns
        -------
        tuple
            A tuple of finalized parameters suitable for random variate generation
            and density/quantile calculations. The structure depends on the
            distribution:

            - 'norm': (mu, sigma)
            - 'lognorm': (shape, loc, scale) where loc is fixed at -1
            - 't': (df, loc, scale)

        Raises
        ------
        ValueError
            If the distribution is unknown.
        """
        return resolve_distribution_parameters(self.ror, self.distribution, self.distribution_parameters)

    @property
    def monte_carlo_returns_ts(self) -> pd.DataFrame:
        """
        Monthly simple returns with one column per simulated path.

        The first month is ``start`` for a standalone simulation or the last
        month of the portfolio history. Repeated reads return the same mutable
        DataFrame until a simulation setting changes. DCFs sharing this instance
        use the same paths, even with ``seed=None``. In-place edits are reflected
        in CAGR and cash-flow results on their next read.

        Examples
        --------
        >>> pf = ok.Portfolio(["SPY.US", "AGG.US", "GLD.US"], weights=[0.60, 0.35, 0.05])
        >>> pf.dcf.set_mc_parameters(period=8, mc_number=5000, seed=0)
        >>> pf.dcf.mc.monte_carlo_returns_ts.shape
        (96, 5000)
        """
        self._sync_history()
        if self._returns_ts_cache is None:
            self._returns_ts_cache = self._generate_returns_ts()
        return self._returns_ts_cache

    def _generate_returns_ts(self) -> pd.DataFrame:
        """Draw one Monte Carlo return matrix using ``np.random.default_rng(self.seed)``."""
        _, ts_index = self._forecast_preparation()
        return generate_returns_ts(
            ror=self.ror,
            distribution=self.distribution,
            distribution_parameters=self.distribution_parameters,
            n_paths=self.mc_number,
            index=ts_index,
            rng=np.random.default_rng(self.seed),
        )

    def _forecast_preparation(self) -> tuple[int, pd.PeriodIndex]:
        period_months = self.period * settings._MONTHS_PER_YEAR
        start = self._start if self.parent is None else self.parent.parent.last_date.to_period("M")
        return period_months, pd.period_range(start, periods=period_months, freq="M")

    def _get_cagr_distribution(self) -> pd.Series:
        """
        Generate CAGR distribution for the rate of return distribution.

        CAGR is calculated for each of n random returns time series.
        """
        revision = self._returns_state()
        if revision is None:
            return helpers.Frame.get_cagr(self.monte_carlo_returns_ts)
        if self._cagr_cache is None or self._cagr_revision != revision:
            self._cagr_cache = helpers.Frame.get_cagr(self.monte_carlo_returns_ts)
            self._cagr_revision = revision
        return self._cagr_cache.copy()

    def percentile_distribution_cagr(
        self,
        percentiles: list[int] = [10, 50, 90],  # noqa: B006
    ) -> dict[int, float]:
        """
        Calculate percentiles for the simulated CAGR distribution.

        CAGR (Compound Annual Growth Rate) is calculated for each Monte Carlo return path.

        Parameters
        ----------
        percentiles : list[int], default [10, 50, 90]
            Percentiles to compute (0-100).

        Returns
        -------
        dict[int, float]
            Mapping `{percentile: value}`.

        Examples
        --------
        >>> pf = ok.Portfolio(
        ...     ["SPY.US", "AGG.US", "GLD.US"],
        ...     weights=[0.60, 0.35, 0.05],
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ... )
        >>> pf.dcf.set_mc_parameters(distribution="norm", period=1)
        >>> pf.dcf.mc.percentile_distribution_cagr()
        {10: ..., 50: ..., 90: ...}
        >>> pf.dcf.set_mc_parameters(period=5)
        >>> pf.dcf.mc.percentile_distribution_cagr([5, 10, 20])
        {5: ..., 10: ..., 20: ...}
        """
        cagr_distr = self._get_cagr_distribution()
        percentiles = list(percentiles)
        if not percentiles:
            return {}
        values = cagr_distr.quantile(np.asarray(percentiles) / 100)
        return dict(zip(percentiles, values, strict=True))

    def percentile_inverse_cagr(
        self,
        score: float = 0,
    ) -> float:
        """
        Compute the percentile rank of a CAGR value within the simulated distribution.

        The percentile rank is calculated from the Monte Carlo CAGR distribution produced by
        the current Monte Carlo settings.

        For example, if the percentile rank for `score=0` is 8 for a 1-year horizon, it means
        that 8% of simulated CAGR values are negative over 1-year periods.

        Parameters
        ----------
        score : float, default 0
            CAGR value to evaluate.

        Returns
        -------
        float
            Percentile rank (0-100).

        Examples
        --------
        >>> pf = ok.Portfolio(
        ...     ["SPY.US", "AGG.US", "GLD.US"],
        ...     weights=[0.60, 0.35, 0.05],
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ... )
        >>> pf.dcf.set_mc_parameters(distribution="lognorm", period=1, mc_number=5000)
        >>> pf.dcf.mc.percentile_inverse_cagr(score=0)
        ...
        The probability of getting negative result (score=0) in 1 year period for lognormal distribution.
        """
        cagr_distr = self._get_cagr_distribution()
        return scipy.stats.percentileofscore(cagr_distr, score, kind="rank")

    # historical distribution properties
    @property
    def skewness(self) -> pd.Series:
        """
        Compute expanding skewness time series for portfolio rate of return.

        For normally distributed data, the skewness should be about zero.
        A skewness value greater than zero means that there is more weight in the right tail of the distribution.

        Returns
        -------
        Series
            Rolling skewness time series.

        Examples
        --------
        >>> pf = ok.Portfolio(["BND.US"])
        >>> pf.dcf.mc.skewness
        Date
        2008-05   -0.134193
        2008-06   -0.022349
        2008-07    0.081412
        2008-08   -0.020978
                    ...
        2021-04    0.441430
        2021-05    0.445772
        2021-06    0.437383
        2021-07    0.425247
        Freq: M, Name: portfolio_8378.PF, Length: 159, dtype: float64

        >>> import matplotlib.pyplot as plt

        >>> pf.dcf.mc.skewness.plot()
        >>> plt.show()
        """
        return helpers.Frame.skewness(self._require_history())

    def skewness_rolling(self, window: int = 60):
        """
        Compute rolling skewness of the return time series.

        For normally distributed rate of return, the skewness should be about zero.
        A skewness value greater than zero means that there is more weight in the right tail of the distribution.

        Parameters
        ----------
        window : int, default 60
            Size of the moving window in months.
            The window size should be at least 12 months.

        Returns
        -------
        Series
            Expanding skewness time series

        Examples
        --------
        >>> pf = ok.Portfolio(["BND.US"])
        >>> pf.dcf.mc.skewness_rolling(window=12 * 10)
        Date
        2017-04    0.464916
        2017-05    0.446095
        2017-06    0.441211
        2017-07    0.453947
        2017-08    0.464805
        ...
        2021-02    0.007622
        2021-03    0.000775
        2021-04    0.002308
        2021-05    0.022543
        2021-06   -0.006534
        2021-07   -0.012192
        Freq: M, Name: portfolio_8378.PF, dtype: float64

        >>> import matplotlib.pyplot as plt

        >>> pf.dcf.mc.skewness_rolling(window=12 * 10).plot()
        >>> plt.show()
        """
        return helpers.Frame.skewness_rolling(self._require_history(), window=window)

    @property
    def kurtosis(self):
        """
        Calculate expanding Fisher (normalized) kurtosis time series for portfolio rate of return.

        Kurtosis is a measure of whether the rate of return are heavy-tailed or light-tailed
        relative to a normal distribution.
        It should be close to zero for normally distributed rate of return.
        Kurtosis is the fourth central moment divided by the square of the variance.

        Returns
        -------
        Series
            Expanding kurtosis time series

        Examples
        --------
        >>> pf = ok.Portfolio(["BND.US"])
        >>> pf.dcf.mc.kurtosis
        Date
        2008-05   -0.815206
        2008-06   -0.718330
        2008-07   -0.610741
        2008-08   -0.534105
                    ...
        2021-04    2.821322
        2021-05    2.855267
        2021-06    2.864717
        2021-07    2.850407
        Freq: M, Name: portfolio_4411.PF, Length: 159, dtype: float64

        >>> import matplotlib.pyplot as plt

        >>> pf.dcf.mc.kurtosis.plot()
        >>> plt.show()
        """
        return helpers.Frame.kurtosis(self._require_history())

    def kurtosis_rolling(self, window: int = 60):
        """
        Calculate rolling Fisher (normalized) kurtosis time series for portfolio rate of return.

        Kurtosis is a measure of whether the rate of return are heavy-tailed or light-tailed
        relative to a normal distribution.
        It should be close to zero for normally distributed rate of return.
        Kurtosis is the fourth central moment divided by the square of the variance.

        Parameters
        ----------
        window : int, default 60
            Size of the moving window in months.
            The window size should be at least 12 months.

        Returns
        -------
        Series
            Rolling kurtosis time series.

        Examples
        --------
        >>> pf = ok.Portfolio(["BND.US"])
        >>> pf.dcf.mc.kurtosis_rolling(window=12 * 10)
        Date
        2017-04    4.041599
        2017-05    4.133518
        2017-06    4.165099
        2017-07    4.205125
        2017-08    4.313773
        ...
        2021-03    0.362184
        2021-04    0.409680
        2021-05    0.455760
        2021-06    0.457315
        2021-07    0.496168
        Freq: M, Name: portfolio_4411.PF, dtype: float64

        >>> import matplotlib.pyplot as plt

        >>> pf.dcf.mc.kurtosis_rolling(window=12 * 10).plot()
        >>> plt.show()
        """
        return helpers.Frame.kurtosis_rolling(self._require_history(), window=window)

    @property
    def jarque_bera(self) -> dict[str, float]:
        """
        Perform Jarque-Bera test for normality of portfolio returns time series.

        Jarque-Bera shows whether the returns have the skewness and kurtosis
        matching a normal distribution (null hypothesis or H0).

        Returns
        -------
        dict
            Jarque-Bera test statistics and p-value.

        Notes
        -----
        Test returns statistics (first row) and p-value (second row).
        p-value is the probability of obtaining test results, under the assumption that the null hypothesis is correct.
        In general, a large Jarque-Bera statistics and tiny p-value indicate that null hypothesis is rejected
        and the time series are not normally distributed.

        Examples
        --------
        >>> pf = ok.Portfolio(["BND.US"])
        >>> pf.dcf.mc.jarque_bera
        {'statistic': 58.27670538027455, 'p-value': 2.2148949341271873e-13}
        """
        return helpers.Frame.jarque_bera_series(self._require_history())

    @property
    def kstest(self) -> dict[str, float]:
        """
        Perform one sample Kolmogorov-Smirnov test on portfolio returns and evaluate goodness of fit
        for a given distribution.

        The one-sample Kolmogorov-Smirnov test compares the rate of return time series against a given distribution.

        Returns
        -------
        dict
            Kolmogorov-Smirnov test statistics and p-value.

        Notes
        -----
        Like in Jarque-Bera test returns statistic (first row) and p-value (second row).
        Null hypotesis (two distributions are similar) is not rejected when p-value is high enough.
        5% threshold can be used.

        Examples
        --------
        >>> pf = ok.Portfolio(["GLD.US"])
        >>> pf.dcf.set_mc_parameters(distribution="lognorm")
        >>> pf.dcf.mc.kstest
        {'statistic': 0.05001344986084533, 'p-value': 0.6799422889377373}

        >>> pf.dcf.set_mc_parameters(distribution="norm")
        >>> pf.dcf.mc.kstest
        {'statistic': 0.09528000069992831, 'p-value': 0.047761781235967415}

        Kolmogorov-Smirnov test shows that GLD rate of return time series fits lognormal distribution
        better than normal one.
        """
        return helpers.Frame.kstest_series(self._require_history(), distr=self.distribution)

    @property
    def kstest_for_all_distributions(self) -> pd.DataFrame:
        """
        Run Kolmogorov-Smirnov goodness-of-fit tests for all configured distributions.

        This property evaluates the KS test of the instance's return series against
        each distribution defined in the project's configured list of distributions
        and aggregates the results into a single DataFrame.

        Returns
        -------
        pandas.DataFrame
            A DataFrame where the index contains distribution names and each row
            holds the KS test results for that distribution (e.g., test statistic
            and p-value). The exact column labels depend on the underlying test
            implementation.

        See Also
        --------
        kstest : Run the KS test for a single distribution.
        """
        history = self._require_history()
        ks_results = [helpers.Frame.kstest_series(history, distr=d) for d in settings.distributions]
        return pd.DataFrame(ks_results, index=settings.distributions)

    # Plots
    def plot_qq(
        self,
        var_level: int = 5,
        bootstrap_size_var: int = 2000,
        zoom_to_left_tail: int = 20,
        figsize: tuple | None = None,
    ) -> Axes:
        """
        Generate a quantile-quantile (Q-Q) plot of portfolio monthly rate of return against quantiles of a given
        theoretical distribution.

        A q-q plot is a plot of the quantiles of the portfolio rate of return historical data
        against the quantiles of a given theoretical distribution.

        Bootstrap bands in a Q–Q plot are bootstrap-based confidence envelopes around quantiles that show
        the amount of random sample-to-sample variation one would expect. They bands built by repeatedly resampling
        dataset of a given size and recomputing the Q–Q points.

        Parameters
        ----------
        var_level : int, default 5
            Confidence level in percent for VaR and CVaR.

        bootstrap_size_var : int, default 2000
            Number of bootstrap resamples used to compute confidence intervals for empirical
            VaR and CVaR. If 0, the bootstrap stripe is not drawn. A larger number provides a
            smoother estimate of the confidence bands at the cost of computation time.

        zoom_to_left_tail : int or None, default 20
            Zoom the plot to the left tail by limiting the view to the
            [0.1%, `zoom_to_left_tail`%] percentile range. Must be in [1, 98]. Use `None`
            to show the full range.

        figsize : tuple[float, float], default None
            Figure size in inches (width, height). If `None`, matplotlib default is used.

        Returns
        -------
        Axes
            Matplotlib axes object.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(
        ...     ["SPY.US", "AGG.US", "GLD.US"],
        ...     weights=[0.60, 0.35, 0.05],
        ...     rebalancing_strategy=ok.Rebalance(period="year"),
        ... )
        >>> pf.dcf.set_mc_parameters(distribution="t")
        >>> pf.dcf.mc.plot_qq(bootstrap_size_var=2000, zoom_to_left_tail=50, figsize=(10, 10))
        >>> plt.show()
        """
        history = self._require_history()
        distr = self.distribution
        parameters = self.get_parameters_for_distribution()
        _, ax = plt.subplots(figsize=figsize)
        alpha = var_level / 100
        if zoom_to_left_tail in range(1, 99):
            p_zoom = zoom_to_left_tail / 100
        elif zoom_to_left_tail is None:
            p_zoom = 1
        else:
            raise ValueError("Zoom level must be between 1 and 99 (or None).")
        var_emp = -helpers.Frame.get_var_historic(ror=history, level=int(alpha * 100))
        cvar_emp = -helpers.Frame.get_cvar_historic(ror=history, level=int(alpha * 100))
        if distr == "norm":
            distargs = ()
            distribution = scipy.stats.norm
            x10_theor = scipy.stats.norm.ppf(p_zoom, loc=parameters[0], scale=parameters[1])
            x001_theor = scipy.stats.norm.ppf(0.001, loc=parameters[0], scale=parameters[1])
            title = f"QQ-plot: Normal mu={parameters[0]:.3f}, sigma={parameters[1]:.3f}"
        elif distr == "lognorm":
            distargs = (parameters[0],)
            distribution = scipy.stats.lognorm
            x10_theor = scipy.stats.lognorm.ppf(p_zoom, s=parameters[0], loc=parameters[1], scale=parameters[2])
            x001_theor = scipy.stats.lognorm.ppf(0.001, s=parameters[0], loc=parameters[1], scale=parameters[2])
            title = f"QQ-plot: Lognormal shape={parameters[0]:.3f}, loc={parameters[1]:.3f}, scale={parameters[2]:.3f}"
        elif distr == "t":
            distargs = (parameters[0],)
            distribution = scipy.stats.t
            x10_theor = scipy.stats.t.ppf(p_zoom, df=parameters[0], loc=parameters[1], scale=parameters[2])
            x001_theor = scipy.stats.t.ppf(0.001, df=parameters[0], loc=parameters[1], scale=parameters[2])
            title = f"QQ-plot: Student's t df={parameters[0]:.3f}, loc={parameters[1]:.3f}, scale={parameters[2]:.3f}"
        else:
            raise ValueError('distr should be "norm" (default), "lognorm" or "t".')
        var_theor = tails.var_theoretical(distr=distr, alpha=alpha, args=parameters)
        cvar_theor = tails.cvar_theoretical(distr=distr, alpha=alpha, args=parameters)
        delta_var = var_emp - var_theor
        delta_cvar = cvar_emp - cvar_theor

        # VaR points
        ax.scatter([var_theor], [var_emp], color="tab:red", s=40, zorder=3, label=f"VaR {alpha:.0%}")
        ax.axvline(var_theor, color="tab:red", ls=":", lw=1.2)
        ax.axhline(var_emp, color="tab:red", ls="--", lw=1.2)

        ax.annotate(
            f"delta var={delta_var:.4f}",
            xy=(var_theor, var_emp),
            xytext=(10, -15),
            textcoords="offset points",
            color="tab:red",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "tab:red", "alpha": 0.7},
        )

        # CVAR points
        ax.scatter([cvar_theor], [cvar_emp], color="yellow", s=40, zorder=3, label=f"CVAR {alpha:.0%}")
        ax.axvline(cvar_theor, color="tab:blue", ls=":", lw=1.2)
        ax.axhline(cvar_emp, color="tab:blue", ls="--", lw=1.2)

        ax.annotate(
            f"delta cvar={delta_cvar:.4f}",
            xy=(cvar_theor, cvar_emp),
            xytext=(10, -15),
            textcoords="offset points",
            color="tab:red",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "tab:red", "alpha": 0.7},
        )

        sm.qqplot(
            history,
            dist=distribution,
            distargs=distargs,
            loc=parameters[0] if distr == "norm" else parameters[1],
            scale=parameters[1] if distr == "norm" else parameters[2],
            fit=False,
            line="45",
            markersize=3,
            alpha=0.7,
            ax=ax,
        )
        # BOOTSTRAP VaR & CVaR
        if bootstrap_size_var:
            bootsrap_number = bootstrap_size_var
            rng = np.random.default_rng(seed=11)
            samples = rng.choice(history, size=(bootsrap_number, history.size), replace=True)
            boot_var, boot_cvar = _bootstrap_tail_statistics(samples, alpha)
            var_ci = np.quantile(boot_var, [0.025, 0.975])
            cvar_ci = np.quantile(boot_cvar, [0.025, 0.975])
            # Stripe 95% CI emp VaR & CVar
            ax.axhspan(var_ci[0], var_ci[1], color="tab:blue", alpha=0.08, label="95% CI Emp-VaR (bootstrap)")
            ax.axhspan(cvar_ci[0], cvar_ci[1], color="tab:green", alpha=0.08, label="95% CI Emp-CVaR (bootstrap)")

        # Zoom to the left tail (large drawdowns)
        if zoom_to_left_tail:
            y10_emp = float(np.quantile(history, p_zoom))
            y001_emp = float(np.quantile(history, 0.001))
            ax.set_xlim(x001_theor, x10_theor)
            ax.set_ylim(y001_emp, y10_emp)

        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right", fontsize=8)
        ax.set_title(title)
        ax.figure.tight_layout()
        # Log metrics using f-strings
        logger.info(
            f"VaR  {alpha:.0%}: theor={var_theor:.6f}, emp={var_emp:.6f}, delta(emp-theor)={(var_emp - var_theor):.6f}"
        )
        logger.info(
            f"CVAR {alpha:.0%}: theor={cvar_theor:.6f}, emp={cvar_emp:.6f}, delta(emp-theor)={(cvar_emp - cvar_theor):.6f}"
        )
        # Log bootstrap confidence intervals only if they were computed
        if bootstrap_size_var:
            logger.info(f"95% CI empiric VaR (bootstrap): [{var_ci[0]:.6f}, {var_ci[1]:.6f}]")
            logger.info(f"95% CI empiric CVaR (bootstrap): [{cvar_ci[0]:.6f}, {cvar_ci[1]:.6f}]")
        return ax

    def plot_hist_fit(self, bins: int = None) -> Axes:
        """
        Plot a histogram of historical monthly returns and overlay the fitted theoretical PDF.

        Uses the currently selected distribution (self.distribution) and its resolved
        parameters to draw the probability density function.

        Parameters
        ----------
        bins : int, default None
            Number of histogram bins. If None, matplotlib will choose automatically.

        Returns
        -------
        Axes
            Matplotlib axes object.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> pf = ok.Portfolio(["SP500TR.INDX"])
        >>> pf.dcf.set_mc_parameters(distribution="norm")
        >>> pf.dcf.mc.plot_hist_fit()
        >>> plt.show()
        """
        data = self._require_history()
        _, ax = plt.subplots()
        # Plot the histogram
        ax.hist(data, bins=bins, density=True, alpha=0.6, color="g")
        # Plot the PDF.Probability Density Function
        xmin, xmax = ax.get_xlim()
        x = np.linspace(xmin, xmax, 100)
        distr = self.distribution
        if distr == "norm":  # Generate PDF
            mu, std = self.get_parameters_for_distribution()
            p = scipy.stats.norm.pdf(x, loc=mu, scale=std)
            title = f"Fit results: mu = {mu:.3f}, std = {std:.3f}"
        elif distr == "lognorm":
            shape, loc, scale = self.get_parameters_for_distribution()  # shape, loc, scale
            mu = np.log(scale)
            p = scipy.stats.lognorm.pdf(x, shape, loc=loc, scale=scale)
            title = f"Fit results: shape = {shape:.3f}, mu = {mu:.3f}, loc = {loc:.3f}"
        elif distr == "t":
            df, loc, scale = self.get_parameters_for_distribution()
            p = scipy.stats.t.pdf(x, loc=loc, scale=scale, df=df)
            title = f"Fit results: df = {df:.3f}, loc = {loc:.3f}, scale = {scale:.3f}"
        else:
            raise ValueError('distr must be "norm" (default) or "lognorm".')
        ax.plot(x, p, "k", linewidth=2)
        ax.set_title(title)
        return ax
