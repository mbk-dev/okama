"""Local asset histories with monthly total returns."""

from itertools import combinations

import numpy as np
import pandas as pd

from okama import settings


def _history(field: str, values: pd.Series) -> pd.Series:
    """Copy and validate an input before calendar or share-basis conversion."""
    if not isinstance(values, pd.Series) or not isinstance(values.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        raise TypeError(f"{field} requires a Series with a DatetimeIndex or PeriodIndex.")
    index = values.index
    if values.empty or index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"{field} requires nonempty, unique, increasing dates.")
    if isinstance(index, pd.PeriodIndex) and index.freqstr not in {"M", "D"}:
        raise ValueError(f"{field} requires daily or monthly periods.")
    if not pd.api.types.is_numeric_dtype(values) or values.dtype.kind in "bc":
        raise TypeError(f"{field} must contain real numbers.")
    result = values.astype(float)
    if not np.isfinite(result).all():
        raise ValueError(f"{field} must contain finite values.")
    if field in {"close", "adj_close", "splits"} and (result <= 0).any():
        raise ValueError(f"{field} must be positive.")
    if field == "dividends" and (result < 0).any():
        raise ValueError("dividends cannot be negative.")
    if field == "ror" and (result <= -1).any():
        raise ValueError("ror must exceed -100% for a positive adjusted price history.")
    return result


def _dates(index: pd.Index) -> pd.DatetimeIndex:
    if isinstance(index, pd.PeriodIndex):
        return index.to_timestamp(how="end").normalize()
    return index.tz_localize(None).normalize()


def _monthly(field: str, values: pd.Series) -> pd.Series:
    series = _history(field, values)
    series.index = _dates(series.index).to_period("M")
    if field == "ror" and not series.index.is_unique:
        raise ValueError("ror must have one observation per month.")
    series = series.groupby(level=0).last()
    if len(series) != series.index[-1].ordinal - series.index[0].ordinal + 1:
        raise ValueError(f"{field} contains missing months.")
    return series


def _split_events(splits: pd.Series, close: pd.Series) -> pd.Series:
    factors = _history("splits", splits)
    if isinstance(factors.index, pd.PeriodIndex) and factors.index.freqstr == "M":
        raise ValueError("splits require exact effective dates.")
    factors.index = _dates(factors.index)
    dates = _dates(close.index)
    first_month_end = dates[0].to_period("M").end_time.normalize()
    if not factors.index.is_unique or factors.index[0] <= first_month_end or factors.index[-1] > dates[-1]:
        raise ValueError("splits require unique dates within the return history.")
    return factors


def _on_final_basis(values: pd.Series, factors: pd.Series | None) -> pd.Series:
    """Divide by all split factors strictly after the observation date."""
    if factors is None:
        return values
    future = factors.iloc[::-1].cumprod().to_numpy()[::-1]
    positions = factors.index.searchsorted(_dates(values.index), side="right")
    return values / np.append(future, 1.0)[positions]


def _payments(values: pd.Series, months: pd.PeriodIndex, factors: pd.Series | None) -> pd.Series:
    cash = _history("dividends", values)
    if isinstance(cash.index, pd.PeriodIndex) and cash.index.freqstr == "M":
        if cash.index[0] == months[0] - 1 and cash.iloc[0] == 0:
            cash = cash.iloc[1:]
        if not cash.index.equals(months):
            raise ValueError("Monthly dividends must cover all return months.")
        if factors is not None and cash.reindex(factors[factors != 1].index.to_period("M")).ne(0).any():
            raise ValueError("Supply dated dividends for payments in split months.")
    else:
        cash.index = _dates(cash.index)
        cash = cash.loc[~((cash.index.to_period("M") == months[0] - 1) & (cash == 0))]
        if not cash.index.to_period("M").isin(months).all():
            raise ValueError("dividends outside the return history.")
    cash = _on_final_basis(cash, factors)
    return cash.groupby(_dates(cash.index).to_period("M")).sum().reindex(months, fill_value=0.0)


def _check_sources(symbol: str, sources: dict[str, pd.Series]) -> None:
    for (left, x), (right, y) in combinations(sources.items(), 2):
        conflicts = (x - y).abs() > 1e-8 + 1e-6 * np.maximum(x.abs(), y.abs())
        if conflicts.any():
            month = conflicts.idxmax()
            raise ValueError(f"{symbol} {month}: {left} gives {x[month]}, {right} gives {y[month]}.")


def _adjusted(returns: pd.Series, prices: pd.Series | None) -> pd.Series:
    growth = np.insert((1 + returns).cumprod().to_numpy(), 0, 1.0)
    if prices is None:
        growth *= 100
    else:
        growth *= prices.iloc[-1] / growth[-1]
    return pd.Series(growth, index=pd.period_range(returns.index[0] - 1, returns.index[-1], freq="M"))


class CustomAsset:
    """Create an asset from local pandas Series without querying the data API.

    Parameters
    ----------
    symbol : str
        Unique identifier within the asset list.
    currency : str
        Currency of the supplied histories.
    name : str, optional
        Display name. Defaults to the symbol.
    ror : pandas.Series, optional
        Monthly total returns in decimal units, including cash distributions.
    close : pandas.Series, optional
        Daily or monthly closing prices before dividend adjustment.
    adj_close : pandas.Series, optional
        Daily or monthly total-return prices. Generated when omitted.
    dividends : pandas.Series, optional
        Cash per share by payment date or complete monthly PeriodIndex.
    splits : pandas.Series, optional
        New shares per old share by effective date. Requires unadjusted close prices.

    Notes
    -----
    Supply ror, adj_close, or both close and dividends. Redundant histories
    must agree. See :doc:`/custom_asset` for conventions and examples.
    """

    def __init__(
        self,
        symbol: str,
        currency: str,
        *,
        name: str | None = None,
        ror: pd.Series | None = None,
        close: pd.Series | None = None,
        adj_close: pd.Series | None = None,
        dividends: pd.Series | None = None,
        splits: pd.Series | None = None,
    ) -> None:
        for field, value in (("symbol", symbol), ("currency", currency)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field} must be a nonempty string.")
        self.symbol = symbol.strip()
        self.ticker = self.symbol.split(".", 1)[0]
        self.name = name or self.symbol
        self.currency = currency.strip()
        if splits is not None and close is None:
            raise ValueError("splits require close prices.")
        if ror is None and adj_close is None and (close is None or dividends is None):
            raise ValueError("Supply ror, adj_close, or close with dividends.")

        prices = _monthly("close", close) if close is not None else None
        adjusted = _monthly("adj_close", adj_close) if adj_close is not None else None
        returns = _monthly("ror", ror) if ror is not None else None
        months = self._return_months(returns, prices, adjusted)
        self.splits = _split_events(splits, close) if splits is not None else None
        self.close = close.copy() if close is not None else None
        self._prices = prices
        if self.splits is not None:
            self._prices = _monthly("close", _on_final_basis(close, self.splits))
        self._cash = _payments(dividends, months, self.splits) if dividends is not None else None
        self.dividend_events = dividends.copy() if dividends is not None else None
        sources = {}
        if returns is not None:
            sources["ror"] = returns
        if adjusted is not None:
            sources["adj_close"] = adjusted.pct_change().iloc[1:]
        if self._prices is not None and self._cash is not None:
            sources["close + dividends"] = (self._prices.iloc[1:] + self._cash) / self._prices.shift().iloc[1:] - 1
        _check_sources(self.symbol, sources)
        self.ror = next(iter(sources.values())).rename(self.symbol)
        if adjusted is None:
            adjusted = _adjusted(self.ror, self._prices)
        self.adj_close = adjusted.rename(self.symbol)
        self.first_date = months[0].to_timestamp()
        self.last_date = months[-1].to_timestamp()
        self.pl = settings.PeriodLength(*divmod(len(months), 12))

    @staticmethod
    def _return_months(
        returns: pd.Series | None, prices: pd.Series | None, adjusted: pd.Series | None
    ) -> pd.PeriodIndex:
        months = returns.index if returns is not None else None
        for field, series in (("close", prices), ("adj_close", adjusted)):
            if series is None:
                continue
            if len(series) < 2 or (months is not None and not series.index[1:].equals(months)):
                raise ValueError(f"{field} must include a baseline and match the return months.")
            months = series.index[1:]
        return months

    @property
    def close_monthly(self) -> pd.Series:
        """Return monthly prices on the final share basis, before dividend adjustment."""
        if self._prices is None:
            raise ValueError(f"{self.symbol} requires close prices for this calculation.")
        return self._prices.rename(self.symbol)

    @property
    def dividends(self) -> pd.Series:
        """Return monthly cash per share on the final share basis."""
        if self._cash is None:
            raise ValueError(f"{self.symbol} requires dividends for this calculation.")
        return self._cash.rename(self.symbol)
