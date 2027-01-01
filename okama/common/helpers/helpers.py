import math
from typing import Literal
from collections.abc import Callable
from functools import singledispatchmethod

import pandas as pd
import numpy as np
import scipy.stats

from okama.common.validators import validate_integer, validate_distribution
from okama.common.error import (
    LongRollingWindowLengthError,
    RollingWindowLengthBelowOneYearError,
    ShortPeriodLengthError,
)
from okama import settings


def check_rolling_window(window: int, ror: pd.Series | pd.DataFrame, window_below_year: bool = False):
    validate_integer(arg_name="window", arg_value=window, min_value=0, inclusive=False)
    if not window_below_year and window < settings._MONTHS_PER_YEAR:
        raise RollingWindowLengthBelowOneYearError("window size must be at least 1 year")
    if window > ror.shape[0]:
        raise LongRollingWindowLengthError("window size is more than data history depth: 13 months")


class Float:
    """
    Group of methods using float values inputs.
    Some of them can take DataFrame.
    """

    @staticmethod
    def get_monthly_return_from_annual(annual_return: float | pd.Series) -> float | pd.Series:
        """
        Gets value of monthly return for a given annual return.
        """
        return (1.0 + annual_return) ** (1 / settings._MONTHS_PER_YEAR) - 1.0

    @staticmethod
    def annualize_return(
        rate_of_return: float | pd.Series,
        periods_per_year: int = settings._MONTHS_PER_YEAR,
    ) -> float | pd.Series:
        """
        Annualizes a return.
        Default annualization is from month to year.
        """
        return (rate_of_return + 1.0) ** periods_per_year - 1.0

    @staticmethod
    def annualize_risk(
        risk: float | pd.Series | pd.DataFrame,
        mean_return: float | pd.Series | pd.DataFrame,
    ) -> float | pd.Series | pd.DataFrame:
        """
        Annualizes Risk.
        Annualization from month to year (from standard deviation) is by default. Monthly mean return is also required.
        Works with DataFrame inputs (in math.sqrt is not used).
        """
        return (
            (risk**2 + (1 + mean_return) ** 2) ** settings._MONTHS_PER_YEAR
            - (1 + mean_return) ** (settings._MONTHS_PER_YEAR * 2)
        ) ** 0.5

    @staticmethod
    def approx_return_risk_adjusted(mean_return: float, std: float) -> float:
        """
        Approximates geometric mean return given mean return and std.
        """
        return np.exp(np.log(1.0 + mean_return) - 0.5 * std**2 / (1.0 + mean_return) ** 2) - 1.0

    @staticmethod
    def get_random_weights(n: int, w_shape: int, bounds: tuple[tuple[float, float], ...] | None = None) -> pd.Series:
        """
        Produce N random normalized weights of a given shape using sequential generation.
        bounds : tuple of tuples, optional.
        Constraints for each asset's weight, e.g., ((0, 1), (0, 0.5), (0.5, 1), ...).
        If None, default constraints are applied.
        """
        # Case 1: default bounds
        if bounds is None:
            random_numbers = np.random.rand(n, w_shape)
            # keepdims instead of transpose
            weights = random_numbers / random_numbers.sum(axis=1, keepdims=True)

        # Case 2: custom bounds
        else:
            bounds_arr = np.array(bounds)
            mins = bounds_arr[:, 0]
            maxs = bounds_arr[:, 1]

            weights = []
            batch_size = min(1000, n)

            while len(weights) < n:
                remaining = np.ones(batch_size)
                indices = np.arange(w_shape)
                batch_w = np.zeros((batch_size, w_shape))
                valid_mask = np.ones(batch_size, dtype=bool)

                shuffled_indices = np.tile(indices, (batch_size, 1))
                for i in range(batch_size):
                    np.random.shuffle(shuffled_indices[i])

                for i in range(w_shape - 1):
                    idx = shuffled_indices[:, i]
                    low = mins[idx]
                    high = maxs[idx]

                    future_mins = np.sum(mins[shuffled_indices[:, i + 1 :]], axis=1)
                    future_maxs = np.sum(maxs[shuffled_indices[:, i + 1 :]], axis=1)

                    adjusted_low = np.maximum(low, remaining - future_maxs)
                    adjusted_high = np.minimum(high, remaining - future_mins)

                    rand_vals = np.random.uniform(adjusted_low, adjusted_high)

                    batch_w[np.arange(batch_size), idx] = rand_vals
                    remaining -= rand_vals

                    valid_mask &= adjusted_low <= adjusted_high

                last_idx = shuffled_indices[:, -1]
                batch_w[np.arange(batch_size), last_idx] = remaining
                valid_mask &= (mins[last_idx] <= remaining) & (remaining <= maxs[last_idx])
                valid_mask &= np.all(batch_w >= 0, axis=1)

                valid_weights = batch_w[valid_mask]
                weights.extend(valid_weights.tolist())

                if len(weights) >= n:
                    break

        return pd.Series([np.array(w) for w in weights[:n]])

    @staticmethod
    def get_grid_weights(
        w_shape: int,
        step: float,
        bounds: tuple[tuple[float, float], ...] | None = None,
        max_points: int = 100_000,
    ) -> pd.Series:
        """
        Generate all weight combinations that sum to 1.0 with a fixed step.

        Parameters
        ----------
        w_shape : int
            Number of assets (dimension of each weight vector).
        step : float
            Weight increment, must divide 1.0 evenly (e.g. 0.10, 0.25, 0.50).
        bounds : tuple of (min, max) tuples, optional
            Per-asset weight constraints. Defaults to (0.0, 1.0) for each asset.
        max_points : int, default 100_000
            Guardrail on the number of generated grid points. The number of
            valid weight vectors grows combinatorially with ``w_shape`` and
            ``1 / step``; if the (upper-bound) count exceeds ``max_points`` a
            ``ValueError`` is raised before any enumeration, so an oversized
            request fails fast instead of hanging. Raise it to allow larger
            grids at the cost of runtime.

        Returns
        -------
        pd.Series
            Series of numpy arrays, each summing to 1.0.
        """
        if step < 0.01 or step > 1.0:
            raise ValueError(f"step must be in [0.01, 1.0], got {step}")
        n_steps = 1.0 / step
        if abs(n_steps - round(n_steps)) > 1e-9:
            raise ValueError(f"step {step} does not divide 1.0 evenly")
        n_steps = int(round(n_steps))

        # Upper bound on the number of valid weight vectors (exact for default
        # bounds; bounds only shrink the count). Reject oversized grids early.
        predicted_max = math.comb(n_steps + w_shape - 1, w_shape - 1)
        if predicted_max > max_points:
            raise ValueError(
                f"Grid would generate up to {predicted_max:,} portfolios (> max_points={max_points:,}). "
                f"Increase `step`, tighten `bounds`, or raise `max_points`."
            )

        if bounds is None:
            bounds = tuple((0.0, 1.0) for _ in range(w_shape))

        # Per-asset bounds expressed in integer "step units".
        lo_idx = [int(math.ceil(lo / step - 1e-9)) for lo, _ in bounds]
        hi_idx = [int(math.floor(hi / step + 1e-9)) for _, hi in bounds]

        # Suffix sums of the remaining assets' reachable min/max units, used to
        # prune any branch whose remaining budget can no longer be satisfied.
        suffix_min = [0] * (w_shape + 1)
        suffix_max = [0] * (w_shape + 1)
        for i in range(w_shape - 1, -1, -1):
            suffix_min[i] = suffix_min[i + 1] + lo_idx[i]
            suffix_max[i] = suffix_max[i + 1] + hi_idx[i]

        weights: list[np.ndarray] = []
        combo = [0] * w_shape

        def _enumerate(i: int, remaining: int) -> None:
            # Enumerate bounded weak compositions of ``n_steps`` units into
            # ``w_shape`` parts. Only feasible nodes are visited, so the cost is
            # O(valid points * w_shape), not O((n_steps + 1) ** w_shape).
            if i == w_shape - 1:
                if lo_idx[i] <= remaining <= hi_idx[i]:
                    combo[i] = remaining
                    weights.append(np.array([c * step for c in combo]))
                return
            low = max(lo_idx[i], remaining - suffix_max[i + 1])
            high = min(hi_idx[i], remaining - suffix_min[i + 1])
            for value in range(low, high + 1):
                combo[i] = value
                _enumerate(i + 1, remaining - value)

        _enumerate(0, n_steps)
        return pd.Series(weights)

    @staticmethod
    def get_purchasing_power(inflation: float, value: float = 1000.0):
        return value / (1.0 + inflation)


class Frame:
    """
    Group of methods using DataFrame (or Series) inputs.
    """

    # Rate of return metrics

    @staticmethod
    def weights_sum_is_one(weights: list) -> None:
        if np.around(np.sum(weights), decimals=3) != 1.0:
            raise ValueError("Weights sum is not equal to one.")
        if any(x < 0 for x in weights):
            raise ValueError("Negative weights are not allowed.")

    @staticmethod
    def change_period_to_month(ts: pd.Series) -> pd.Series:
        """
        Change time series period from day to month.
        """
        return ts.resample("M").last()

    @classmethod
    def get_portfolio_return_ts(cls, weights: list, ror: pd.DataFrame) -> pd.Series:
        # sourcery skip: assign-if-exp, reintroduce-else
        """
        Returns the mean return time series given portfolio weights and the DataFrame of assets mean returns.
        """
        # cls.weights_sum_is_one(weights)
        if isinstance(ror, pd.Series):  # required for a single asset portfolio
            return ror
        return ror @ weights

    @classmethod
    def get_portfolio_mean_return(cls, weights: list | np.ndarray, ror: pd.DataFrame) -> float:
        """
        Computes arithmetic mean return of a portfolio return (monthly as ROR time series are monthly in okama).

        WARNING: This function is correct only for monthly rebalancing strategy (or for single asset portfolio)..
        """
        weights = np.asarray(weights)
        if isinstance(ror.mean(), float):  # required for a single asset portfolio
            return ror.mean()
        return weights.T @ ror.mean()

    @staticmethod
    def get_cagr(ror: pd.DataFrame | pd.Series) -> pd.Series | float:
        """
        Return Compound Annual Rate of Return (CAGR) for each asset given returns time series DataFrame.
        """
        if ror.shape[0] < 12:
            # CAGR is not defined for periods < 1 year. Return None or Series with NaNs.
            return pd.Series(dict.fromkeys(ror.columns, np.nan)) if isinstance(ror, pd.DataFrame) else None
        return ((ror + 1.0).prod()) ** (settings._MONTHS_PER_YEAR / ror.shape[0]) - 1.0

    @staticmethod
    def get_cumulative_return(ror: pd.DataFrame | pd.Series) -> pd.Series | float:
        """
        Return Compound Return for time series of return (one or several).
        """
        return (ror + 1.0).prod() - 1.0

    @staticmethod
    def get_rolling_cagr(ror: pd.DataFrame | pd.Series, window: int) -> pd.DataFrame | pd.Series:
        """Calculate rolling CAGR, retaining product semantics for exceptional inputs."""
        check_rolling_window(window=window, ror=ror)
        dtypes = ror.dtypes if isinstance(ror, pd.DataFrame) else [ror.dtype]
        if all(isinstance(dtype, np.dtype) and dtype == np.dtype("float64") for dtype in dtypes):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                growth = 1.0 + ror
                values = growth.to_numpy()
                finite = values[np.isfinite(values)]
                if finite.size and not np.isinf(values).any() and np.all(finite > 0):
                    # Bound every intermediate product, including prefixes that
                    # would overflow before later factors offset their growth.
                    if np.max(np.abs(np.log(finite))) * window < 600:
                        logs = np.log(growth)
                        return np.expm1(logs.rolling(window).sum() * (settings._MONTHS_PER_YEAR / window)).dropna()
        return Frame.get_rolling_fn(ror, window=window, fn=Frame.get_cagr)

    @staticmethod
    def get_rolling_fn(
        ror: pd.DataFrame | pd.Series,
        window: int,
        fn: Callable,
        window_below_year: bool = False,
    ) -> pd.DataFrame | pd.Series:
        """
        Calculate rolling function with a given window.

        'window_below_year' allows to use window size below 12 monthes (periods).
        """
        check_rolling_window(window=window, ror=ror, window_below_year=window_below_year)
        x = ror.rolling(window).apply(fn)
        return x.dropna()

    @staticmethod
    def get_annual_return_ts_from_monthly(
        ror_monthly: pd.DataFrame | pd.Series,
        return_type: Literal["cagr", "arithmetic_mean"] = "cagr",
    ) -> pd.DataFrame | pd.Series:
        """
        Annual Rate of Returns time series from monthly data.
        """
        if return_type.lower() == "cagr":
            ts = ror_monthly.resample("Y").apply(lambda x: np.prod(x + 1.0) - 1)
        elif return_type.lower() == "arithmetic_mean":
            ts = ror_monthly.resample("Y").sum()
        else:
            raise ValueError("Return type must be either cagr or arithmetic_mean.")
        if isinstance(ts, pd.Series):
            ts = ts.rename(ror_monthly.name)
        return ts

    @staticmethod
    def get_wealth_indexes(
        ror: pd.Series | pd.DataFrame,
        initial_amount: float = 1000.0,
    ) -> pd.Series | pd.DataFrame:
        """
        Returns wealth indexes for a list of assets (or for portfolio).
        Works also with pd.Series inputs.

        The values of the wealth index correspond to the begin of the month.
        """
        initial_investments = initial_amount
        first_date = ror.index[0]
        wealth_index = initial_investments * (ror + 1).cumprod()
        first_wealth_index_date = first_date - 1  # set 1000 to one month earlie
        wealth_index.loc[first_wealth_index_date] = initial_investments
        wealth_index = wealth_index.sort_index(ascending=True)
        return wealth_index

    @singledispatchmethod
    @staticmethod
    def get_survival_date(wealth_series, discount_rate: float, threshold: float = 0):
        raise TypeError("wealth_series must be a pd.Series or pd.DataFrame.")

    @get_survival_date.register
    def _(wealth_series: pd.Series, discount_rate: float, threshold: float) -> pd.Timestamp:
        if threshold > 1 or threshold < 0:
            raise ValueError("threshold must be in range from 0 to 1.")
        if threshold:
            monthly_factor = (1 + discount_rate) ** (1 / settings._MONTHS_PER_YEAR)
            fv = wealth_series.iloc[0] * monthly_factor ** np.arange(len(wealth_series))
            condition = wealth_series <= fv * threshold
        else:
            condition = wealth_series <= 0
        try:
            survival_date = wealth_series[condition].index[0]
        except IndexError:
            survival_date = wealth_series.index[-1]
        return survival_date.to_timestamp(freq="M")

    @get_survival_date.register
    def _(wealth: pd.DataFrame, discount_rate: float, threshold: float = 0) -> pd.Series:
        """Return the survival date of every column as a Series of Timestamps."""
        if threshold > 1 or threshold < 0:
            raise ValueError("threshold must be in range from 0 to 1.")
        if wealth.shape[0] == 0:
            raise ValueError("wealth must contain at least one row.")
        values = wealth.to_numpy(dtype=float)
        n_rows = values.shape[0]
        if threshold:
            monthly_factor = (1 + discount_rate) ** (1 / settings._MONTHS_PER_YEAR)
            factors = monthly_factor ** np.arange(n_rows)
            voided = values <= values[0] * factors[:, None] * threshold
        else:
            voided = values <= 0
        has_void = voided.any(axis=0)
        first_void = voided.argmax(axis=0)
        positions = np.where(has_void, first_void, n_rows - 1)
        dates = wealth.index[positions].to_timestamp(freq="M")
        return pd.Series(dates, index=wealth.columns)

    # Risk metrics

    @classmethod
    def get_portfolio_risk(cls, weights: list | np.ndarray, assets_ror: pd.DataFrame) -> float:
        """
        Compute the standard deviation of return for monthly rebalanced portfolio.
        """
        if isinstance(assets_ror, pd.Series):  # required for a single asset portfolio
            return assets_ror.std()
        weights = np.array(weights)
        if (
            isinstance(assets_ror, pd.DataFrame)
            and len(assets_ror) > 1
            and weights.shape == (assets_ror.shape[1],)
            and weights.dtype == np.float64
            and weights.size
            and weights.min() >= 0
            and weights.max() <= 1
        ):
            values = assets_ror.to_numpy()
            if values.dtype == np.float64:
                # Both reductions propagate NaN. Keep pairwise covariance for incomplete histories.
                scale = max(-values.min(), values.max())
                if scale <= 1:
                    risk = float(np.std(values @ weights, ddof=1))
                    # Retain covariance rounding for near hedges below 1% of the input scale.
                    if risk > 0.01 * scale:
                        return risk
        covmat = assets_ror.cov()
        return math.sqrt(weights.T @ covmat @ weights)

    @staticmethod
    def get_semideviation(ror: pd.DataFrame | pd.Series) -> pd.Series | float:
        """
        Return semi-deviation (downside deviation below the sample mean).

        Semi-deviation measures the dispersion of returns that fall below the sample mean
        of the same series — the threshold is data-driven and recomputed for each input.

        For *target-based* downside deviation — where the threshold is an externally chosen
        reference such as 0, the risk-free rate, or a minimum acceptable return — use
        :func:`get_below_target_semideviation` and pass the target via the ``t_return``
        parameter.
        """
        below_mean = ror < ror.mean()
        return ror[below_mean].std(ddof=0)

    @staticmethod
    def get_below_target_semideviation(
        ror: pd.DataFrame | pd.Series,
        t_return: float = 0,
    ) -> pd.Series | float:
        """
        Returns below target semideviation.
        """
        below_target = ror < t_return
        return ror[below_target].std(ddof=0)

    @staticmethod
    def get_var_historic(ror: pd.DataFrame | pd.Series, level: int = 5) -> pd.Series | float:
        """
        Compute monthly historic Value at Risk (VaR) at a specified level.
        """
        s = -ror.quantile(level / 100)
        if isinstance(s, pd.Series):
            s.name = "VaR"
        return s

    @staticmethod
    def get_cvar_historic(ror: pd.DataFrame | pd.Series, level: int = 5) -> pd.Series | float:
        """
        Compute the Conditional VaR (CVaR) at a specified level.
        """
        is_beyond = ror <= ror.quantile(level / 100)  # mask: return is less than quantile
        s = -ror[is_beyond].mean()
        if isinstance(s, pd.Series):
            s.name = "CVaR"
        return s

    @staticmethod
    def get_drawdowns(ror: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """
        Get drawdowns from return time series.
        """
        wealth_index = 1000 * (1 + ror).cumprod()
        peaks = wealth_index.cummax().clip(lower=1000)
        return (wealth_index - peaks) / peaks

    @staticmethod
    def get_drawdowns_from_wealth(wealth: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """
        Get drawdowns from wealth index (or price) time series.
        """
        previous_peaks = wealth.cummax()
        return (wealth - previous_peaks) / previous_peaks

    @staticmethod
    def change_columns_order(df: pd.DataFrame, selected_columns: list, position: str = "first") -> pd.DataFrame:
        """
        Places selected_columns on the first position (position='first') or last position (position='last').
        """
        cols = list(df.columns.values)  # Make a list of all columns in the df

        def condition(y):
            return y in selected_columns

        cols = [x for x in cols if not condition(x)]  # Remove from list
        # Create new DataFrame with columns in the right order
        if position == "first":
            df = df[selected_columns + cols]
        elif position == "last":
            df = df[cols + selected_columns]
        return df

    @staticmethod
    def skewness(ror: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
        """
        Calculate expanding skewness.
        The shape of time series should be at least 12. In the opposite case empty time series is returned.
        """
        sk = ror.expanding(min_periods=12).skew()
        sk = sk.dropna()
        return sk

    @staticmethod
    def skewness_rolling(ror: pd.DataFrame | pd.Series, window: int = 60) -> pd.Series | float:
        """
        Calculate rolling skewness.
        Window size should be at least 12 months.
        """
        check_rolling_window(window, ror)
        sk = ror.rolling(window=window).skew()
        sk = sk.dropna()
        return sk

    @staticmethod
    def kurtosis(ror: pd.Series | pd.DataFrame):
        """
        Calculate expanding Fisher (normalized) kurtosis time series.
        Kurtosis should be close to zero for normal distribution.
        """
        kt = ror.expanding(min_periods=12).kurt()
        kt = kt.dropna()
        return kt

    @staticmethod
    def kurtosis_rolling(ror: pd.Series | pd.DataFrame, window: int = 60):
        """
        Calculate rolling Fisher (normalized) kurtosis time series.
        Kurtosis should be close to zero for normal distribution.
        Window should be at least 12 months.
        """
        check_rolling_window(window, ror)
        kt = ror.rolling(window=window).kurt()
        return kt.dropna()

    @staticmethod
    def jarque_bera_series(ror: pd.Series) -> dict:
        """
        Jarque-Bera goodness of fit test on a single time series (Pandas Series).
        The Jarque-Bera test shows whether the returns have the skewness and kurtosis matching a normal distribution.

        Returns:
            (The test statistic, The p-value for the hypothesis test)
            Low statistic numbers correspond to normal distribution.
        """
        result_tuple = scipy.stats.jarque_bera(ror)[0], scipy.stats.jarque_bera(ror)[1]
        return {"statistic": result_tuple[0], "p-value": result_tuple[1]}

    @staticmethod
    def jarque_bera_dataframe(ror: pd.DataFrame) -> pd.DataFrame:
        """
        Jarque-Bera goodness of fit test on time series in form of Pandas DataFrame.
        The Jarque-Bera test shows whether the returns have the skewness and kurtosis matching a normal distribution.

        Returns:
            (The test statistic, The p-value for the hypothesis test)
            Low statistic numbers correspond to normal distribution.
        """
        result = ror.apply(scipy.stats.jarque_bera, axis=0)
        return result.set_index(pd.Index(["statistic", "p-value"]))

    @staticmethod
    def kstest_series(ror: pd.Series, distr: str = "norm") -> dict:
        """
        Kolmogorov-Smirnov test goodness of fit test on a single time series (Pandas Series).

        Returns:
            {'statistics': The test statistic, 'p-value': The p-value for the hypothesis test}
        """
        # Pass a frozen-distribution CDF instead of the (distribution name, args=...)
        # form: scipy 1.18 routes the named-distribution + args path through the
        # `ndtr` ufunc for the normal distribution, which rejects the (loc, scale)
        # positional arguments and raises TypeError. The frozen CDF is numerically
        # equivalent and works across scipy versions.
        if distr == "norm":
            loc, scale = scipy.stats.norm.fit(ror)
            kstest = scipy.stats.kstest(ror, scipy.stats.norm(loc=loc, scale=scale).cdf)
        elif distr == "lognorm":
            # For lognormal distribution we must use strictly positive data.
            # Apply the test to gross returns (growth factors): R = 1 + r, and fit with floc=0.
            gross = ror + 1.0
            shape, loc, scale = scipy.stats.lognorm.fit(gross, floc=0)
            kstest = scipy.stats.kstest(gross, scipy.stats.lognorm(shape, loc=loc, scale=scale).cdf)
        elif distr == "t":
            df, loc, scale = scipy.stats.t.fit(ror)
            kstest = scipy.stats.kstest(ror, scipy.stats.t(df, loc=loc, scale=scale).cdf)
        else:
            raise ValueError('distr should be "norm" (default), "lognormal" or "t".')
        return {"statistic": kstest[0], "p-value": kstest[1]}

    @staticmethod
    def kstest_dataframe(ror: pd.DataFrame, distr: str = "norm") -> pd.DataFrame:
        """
        Kolmogorov-Smirnov test for goodness of fit test on time series in form of Pandas DataFrame.

        Returns:
            (The test statistic, The p-value for the hypothesis test)
        """
        validate_distribution(distr)
        test_dict = {}
        for label, content in ror.items():
            test_values = Frame.kstest_series(content, distr=distr)
            test_dict[label] = test_values
        return pd.DataFrame.from_dict(test_dict, orient="columns")


class Date:
    @staticmethod
    def subtract_years(dt: pd.Timestamp, years: int) -> pd.Timestamp:
        """
        Subtract N years (integer) from a date. Used for time series.
        First month is +1 (if today is August the series should start at September to give 12 months).
        """
        if not isinstance(years, int):
            raise TypeError("The period should be integer")
        return (
            dt.replace(year=dt.year - years + 1, month=1)
            if dt.month == 12
            else dt.replace(year=dt.year - years, month=dt.month + 1)
        )

    @staticmethod
    def subtract_months(dt: pd.Timestamp, months: int) -> pd.Timestamp:
        """
        Subtract N months (integer) from a date. Used for time series.
        First month is +1 (if today is August the series should start at September to give 12 months).
        """
        if not isinstance(months, int):
            raise TypeError("The period should be integer")
        return (
            dt.replace(year=dt.year, month=dt.month - months)
            if dt.month > months
            else dt.replace(year=dt.year - 1, month=12 - (months - dt.month))
        )

    @staticmethod
    def get_difference_in_months(last_day: pd.Timestamp, first_day: pd.Timestamp) -> pd.DateOffset:
        return last_day.to_period("M") - first_day.to_period("M")

    @staticmethod
    def get_period_length(last_date: pd.Timestamp, first_date: pd.Timestamp) -> float:
        return round((last_date - first_date) / np.timedelta64(365, "D"), ndigits=1)


class Index:
    @staticmethod
    def tracking_difference(accumulated_return: pd.DataFrame) -> pd.DataFrame:
        """
        Returns tracking difference for a rate of return time series.
        Assets are compared with the index or another benchmark.
        Index should be in the first position (first column).
        """
        if accumulated_return.shape[1] < 2:
            raise ValueError("At least 2 symbols must be provided to calculate Tracking Difference.")
        initial_value = accumulated_return.iloc[0]
        difference = accumulated_return.subtract(accumulated_return.iloc[:, 0], axis=0) / initial_value
        difference = difference.drop(difference.columns[0], axis=1)  # drop the first column (stock index data)
        return difference

    @staticmethod
    def tracking_difference_annualized(tracking_diff: pd.DataFrame) -> pd.DataFrame:
        """
        Annualize the values of tracking difference time series.
        Annual values are available for periods of more than 12 months.
        Returns for less than 12 months can't be annualized.
        """
        pwr = 12 / (1.0 + np.arange(tracking_diff.shape[0]))
        y = abs(tracking_diff)
        diff = (y + 1.0).pow(pwr, axis=0) - 1.0
        diff = np.sign(tracking_diff) * diff
        return diff.iloc[settings._MONTHS_PER_YEAR - 1 :]  # returns for the first 11 months can't be annualized

    @staticmethod
    def tracking_error(ror: pd.DataFrame) -> pd.DataFrame:
        """
        Return expanding tracking error time series for a rate of return time series.

        Assets are compared with the index or another benchmark.
        Index should be in the first position (first column).

        Tracking error is an ex-post measure: it is computed from the realized (historical)
        monthly return differences `d` between each asset and the benchmark as the expanding
        sample standard deviation of those differences with Bessel's correction,
        sqrt(sum((d - mean(d))²) / (n - 1)).

        The differences are centered around their mean, so a systematic lag behind the
        benchmark does not inflate the result: how far an asset falls behind is tracking
        difference (`Index.tracking_difference`), how unstable that gap is, is tracking
        error (CFA Level II, 2019, V6, eq. 8). The first expanding point is dropped
        (a single observation has no standard deviation).

        The result is annualized for monthly time series (multiplied by sqrt(12)).
        """
        if ror.shape[1] < 2:
            raise ValueError("At least 2 symbols should be provided to calculate Tracking Error.")
        if ror.shape[0] < 12:
            raise ShortPeriodLengthError("Tracking Error is not defined for time periods < 1 year")
        difference = ror.subtract(ror.iloc[:, 0], axis=0)
        difference = difference.drop(difference.columns[0], axis=1)  # drop the first column (stock index data)
        tracking_error = difference.expanding().std().dropna(how="all")
        return tracking_error * np.sqrt(settings._MONTHS_PER_YEAR)

    @staticmethod
    def expanding_cov_cor(ror: pd.DataFrame, fn: str) -> pd.DataFrame:
        """
        Returns the accumulated expanding correlation or covariance time series.
        The period should be at least 12 months.
        """
        if ror.shape[1] < 2:
            raise ValueError("At least 2 symbols should be provided.")
        if fn not in ["cov", "corr"]:
            raise ValueError("fn should be corr or cov")
        cov_matrix_ts = getattr(ror.expanding(), fn)()
        cov_matrix_ts = cov_matrix_ts.drop(index=ror.columns[1:], level=1).droplevel(1)
        cov_matrix_ts = cov_matrix_ts.drop(columns=ror.columns[0])
        return cov_matrix_ts.iloc[settings._MONTHS_PER_YEAR :]

    @staticmethod
    def rolling_cov_cor(ror: pd.DataFrame, window: int = 60, fn: str = "corr") -> pd.DataFrame:
        """
        Returns the rolling correlation (or covariance) time series.
        The history period should be at least 12 months.
        """
        if ror.shape[1] < 2:
            raise ValueError("At least 2 symbols should be provided.")
        if fn not in ["cov", "corr"]:
            raise ValueError("fn should be corr or cov")
        check_rolling_window(window=window, ror=ror, window_below_year=False)
        cov_matrix_ts = getattr(ror.rolling(window=window), fn)()
        cov_matrix_ts = cov_matrix_ts.drop(index=ror.columns[1:], level=1).droplevel(1)
        cov_matrix_ts = cov_matrix_ts.drop(columns=ror.columns[0])
        cov_matrix_ts = cov_matrix_ts.dropna()
        return cov_matrix_ts

    @staticmethod
    def beta(ror: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate beta coefficient time series.
        Index (or benchmark) should be in the first position (first column).
        The period should be at least 12 months.
        """
        if ror.shape[1] < 2:
            raise ValueError("At least 2 symbols should be provided to calculate beta coefficient.")
        if ror.shape[0] < 12:
            raise ShortPeriodLengthError("Beta coefficient is not defined for time periods < 1 year")
        cov = Index.expanding_cov_cor(ror, fn="cov")
        benchmark_var = ror.loc[:, ror.columns[0]].expanding().var()
        benchmark_var = benchmark_var.iloc[settings._MONTHS_PER_YEAR :]
        return cov.divide(benchmark_var, axis=0)

    @staticmethod
    def rolling_fn(df: pd.DataFrame, window: int, fn: Callable, window_below_year: bool = False) -> pd.DataFrame:
        """
        Calculate the rolling custom function.

        Apply a function to time series DataFrame with the rolling window.
        The window should be in months.
        """
        check_rolling_window(window=window, ror=df, window_below_year=window_below_year)
        results_list = []  # Collect all results to concatenate once at the end
        for start_date in df.index:
            end_date = start_date + window
            df_window = df.loc[start_date:end_date, :]
            end_date = df_window.index[-1]
            period_length = end_date - start_date
            if period_length.n < window:
                break
            windows_result = fn(df_window).iloc[-1, :]
            results_list.append(windows_result.to_frame().T)
        output = pd.concat(results_list) if results_list else pd.DataFrame()
        return output
