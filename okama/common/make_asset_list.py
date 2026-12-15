from typing import Any  # noqa: I001
from abc import ABC, abstractmethod
import warnings
from joblib import Parallel, delayed

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.axes import Axes

from okama import macro, asset, settings
from okama.api.data_queries import QueryData
from okama.api.request_scope import data_request_scope, _bind_request_scope, _get_request_scope
from okama.common import validators
from okama.common.helpers import helpers
from okama.common.error import ShortPeriodLengthError, SymbolNotFoundError


class ListMaker(ABC):
    """
    Abstract base class for building an asset list.

    Parameters
    ----------
    assets : list, default None
        List of assets. Could include tickers or asset-like objects (`Asset`, `Portfolio`).
        If None, a single-asset list with a default ticker is used.
    first_date : str, default None
        First date of monthly return time series.
        If None, the first date is calculated automatically as the oldest available date for the listed assets.
    last_date : str, default None
        Last date of monthly return time series.
        If None, the last date is calculated automatically as the newest available date for the listed assets.
        With inflation=True, the common history can end earlier than this requested
        month; a warning is emitted if inflation shortens an explicit last_date.
        Use inflation=False to retain the available nominal asset window.
    ccy : str, default 'USD'
        Base currency for the list of assets. All risk metrics and returns are adjusted to the base currency.
    inflation : bool, default True
        Defines whether to take inflation data into account in the calculations.
        Including inflation could limit available data (`first_date`, `last_date`)
        as the inflation data is usually published with a one-month delay.
        With `inflation=False`, some properties like real return are not available.
    """

    @data_request_scope()
    def __init__(
        self,
        assets: list[str | type] | None = None,
        *,
        first_date: str | None = None,
        last_date: str | None = None,
        ccy: str = "USD",
        inflation: bool = True,
    ):
        self._assets = list(dict.fromkeys(assets)) if assets else [settings.default_ticker]
        self._currency = asset.Asset(symbol=f"{ccy}.FX", first_date=first_date, last_date=last_date)
        self.asset_obj_dict = ListMaker._get_asset_obj_dict(
            self._list_of_asset_like_objects,
            first_date=first_date,
            last_date=last_date,
        )
        (
            self._history_start,
            self._history_end,
            self.names,
            self.local_names,
            self.currencies,
            self._assets_first_dates,
            self._assets_last_dates,
            self._assets_ror,
        ) = self._make_list(first_date=first_date, last_date=last_date).values()
        self._requested_first_date = first_date
        self._requested_last_date = last_date
        self._dates_loaded = False
        if first_date:
            self._history_start = max(self._history_start, pd.to_datetime(first_date))
        self._assets_ror = self._assets_ror[self._history_start :]
        if last_date:
            self._history_end = min(self._history_end, pd.to_datetime(last_date))
        if inflation:
            self.inflation: str = f"{ccy}.INFL"
            self._inflation_instance = macro.Inflation(self.inflation, first_date, last_date)
            self.inflation_first_date: pd.Timestamp = self._inflation_instance.first_date
            self.inflation_last_date: pd.Timestamp = self._inflation_instance.last_date
            self._history_start = max(self._history_start, self.inflation_first_date)
            if last_date and self.inflation_last_date.to_period("M") < self._history_end.to_period("M"):
                warnings.warn(
                    f"Requested last_date {pd.to_datetime(last_date):%Y-%m} is shortened by "
                    f"{self.inflation} data ending at {self.inflation_last_date:%Y-%m}. "
                    "Use inflation=False to retain the available nominal asset window.",
                    UserWarning,
                    stacklevel=2,
                )
            self._history_end = min(self._history_end, self.inflation_last_date)
            self.inflation_ts: pd.Series = self._inflation_instance.values_monthly.loc[
                self._history_start : self._history_end
            ]
            # Add inflation to the date range dict
            self._assets_first_dates.update({self.inflation: self.inflation_first_date})
            self._assets_last_dates.update({self.inflation: self.inflation_last_date})
        self._assets_ror: pd.DataFrame = self._assets_ror[self._history_start : self._history_end]
        self.period_length: float = round(
            (self._history_end - self._history_start) / np.timedelta64(365, "D"), ndigits=2
        )
        self.pl = settings.PeriodLength(
            self._assets_ror.shape[0] // settings._MONTHS_PER_YEAR,
            self._assets_ror.shape[0] % settings._MONTHS_PER_YEAR,
        )
        self._pl_txt = f"{self.pl.years} years, {self.pl.months} months"
        self._dividend_yield: pd.DataFrame = pd.DataFrame(dtype=float)
        self._assets_dividends_ts: pd.DataFrame = pd.DataFrame(dtype=float)

    @property
    def first_date(self) -> pd.Timestamp:
        return self._history_start

    @first_date.setter
    def first_date(self, value: pd.Timestamp) -> None:
        self._history_start = value

    @property
    def last_date(self) -> pd.Timestamp:
        return self._history_end

    @last_date.setter
    def last_date(self, value: pd.Timestamp) -> None:
        self._history_end = value

    def _load_history_dates(self) -> None:
        if self._dates_loaded:
            return
        for symbol, item in [*self.asset_obj_dict.items(), (self._currency.ticker, self._currency)]:
            if getattr(item, "_first_date", None) or getattr(item, "_last_date", None):
                history = QueryData.get_ror(item.symbol)
                self._assets_first_dates[symbol] = history.index[0].to_timestamp()
                self._assets_last_dates[symbol] = history.index[-1].to_timestamp()
        if hasattr(self, "inflation") and (self._requested_first_date or self._requested_last_date):
            inflation = QueryData.get_macro_ts(self.inflation, None, None)
            self._assets_first_dates[self.inflation] = inflation.index[0].to_timestamp()
            self._assets_last_dates[self.inflation] = inflation.index[-1].to_timestamp()
        self._assets_first_dates = dict(sorted(self._assets_first_dates.items(), key=lambda pair: pair[1]))
        self._assets_last_dates = dict(sorted(self._assets_last_dates.items(), key=lambda pair: pair[1]))
        self._dates_loaded = True

    @property
    def newest_asset(self) -> str:
        """Asset or base currency with the latest first return."""
        return next(key for key in reversed(self.assets_first_dates) if key != getattr(self, "inflation", None))

    @property
    def eldest_asset(self) -> str:
        """Asset or base currency with the earliest first return."""
        return next(key for key in self.assets_first_dates if key != getattr(self, "inflation", None))

    @property
    def assets_first_dates(self) -> dict[str, pd.Timestamp]:
        """First available monthly returns, independent of the selected window."""
        self._load_history_dates()
        return self._assets_first_dates

    @property
    def assets_last_dates(self) -> dict[str, pd.Timestamp]:
        """Last available monthly returns, independent of the selected window."""
        self._load_history_dates()
        return self._assets_last_dates

    def __iter__(self):
        return iter(self.asset_obj_dict.values())

    @abstractmethod
    def __repr__(self):
        pass

    def __len__(self):
        """
        Return the number of assets in the list.

        Returns
        -------
        int
            Number of assets.
        """
        return len(self.symbols)

    def __getitem__(self, item):
        """
        Return an asset object by index.

        Parameters
        ----------
        item : int
            Index of the asset.

        Returns
        -------
        Asset
            Asset object.
        """
        return list(self.asset_obj_dict.values())[item]

    def _asset_labels(self, mode: str = "ticker") -> list[str]:
        """Return asset labels aligned with self.symbols for the given label mode."""
        if mode == "ticker":
            return list(self.symbols)
        if mode == "name":
            return list(self.names.values())
        if mode == "local_name":
            return list(self.local_names.values())
        raise ValueError(f"Unknown label mode: {mode!r}. Use 'ticker', 'name' or 'local_name'.")

    @staticmethod
    def _labels_mode_from_bool(ticker_names: bool) -> str:
        """Map the legacy ticker_names bool to a label mode ('ticker'/'name')."""
        return "ticker" if ticker_names else "name"

    @staticmethod
    def _get_asset_obj_dict(
        ls: list,
        first_date: str | None = None,
        last_date: str | None = None,
    ) -> dict:
        """
        Create a dictionary of Asset objects from a list of symbols or Asset-like objects.

        Parameters
        ----------
        ls : list
            List of symbols or Asset-like objects.
        first_date : str, optional
            First date for the assets.
        last_date : str, optional
            Last date for the assets.

        Returns
        -------
        dict
            Dictionary of Asset objects with symbols as keys.

        Raises
        ------
        ShortPeriodLengthError
            If an asset's historical data period is too short (less than 3 months).
        """

        def get_item(symbol):
            asset_item = (
                symbol
                if hasattr(symbol, "symbol") and hasattr(symbol, "ror")
                else asset.Asset(symbol, first_date=first_date, last_date=last_date)
            )
            # Primary guard: use asset_item.pl when available
            try:
                if asset_item.pl.years == 0 and asset_item.pl.months <= 2:
                    raise ShortPeriodLengthError(
                        f"{asset_item.symbol} period length is {asset_item.pl.months}. It should be at least 3 months."
                    )
            except AttributeError:
                # Fallback guard: if pl is missing or malformed, use the length of ror series
                pass

            # Additional robust guard: ensure at least 3 monthly observations in ror
            try:
                ror_len = len(asset_item.ror)
            except Exception:
                ror_len = 0
            # Only enforce if pl did not already trigger; allow both to be consistent
            if ror_len < 3:
                # Try to provide a meaningful months value in the message
                months_msg = getattr(getattr(asset_item, "pl", None), "months", ror_len)
                raise ShortPeriodLengthError(
                    f"{asset_item.symbol} period length is {months_msg}. It should be at least 3 months."
                )
            return asset_item

        # For a single item avoid parallel overhead and ensure exceptions propagate directly
        if len(ls) == 1:
            obj = get_item(ls[0])
            return {obj.symbol: obj}
        if all(hasattr(item, "symbol") and hasattr(item, "ror") for item in ls):
            # Ready objects only need validation; keep threading for symbol I/O.
            asset_obj_list = [get_item(item) for item in ls]
        else:
            scope = _get_request_scope()

            def scoped_get_item(symbol: str | type) -> Any:
                with _bind_request_scope(scope):
                    return get_item(symbol)

            asset_obj_list = Parallel(n_jobs=-1, backend="threading")(delayed(scoped_get_item)(s) for s in ls)
        return {obj.symbol: obj for obj in asset_obj_list}

    def _make_list(self, first_date: str | None, last_date: str | None) -> dict:
        """
        Make an asset list from a list of symbols.

        Parameters
        ----------
        first_date : str, optional
            First date of monthly return time series.
        last_date : str, optional
            Last date of monthly return time series.

        Returns
        -------
        dict
            Dictionary containing various properties of the asset list,
            such as first_date, last_date, asset names, currencies, etc.
        """
        base_currency_ticker: str = self._currency.ticker
        currency_first_date: pd.Timestamp = self._currency.first_date
        currency_last_date: pd.Timestamp = self._currency.last_date

        own_first_dates: dict[str, pd.Timestamp] = {}
        own_last_dates: dict[str, pd.Timestamp] = {}
        first_dates: dict[str, pd.Timestamp] = {}
        last_dates: dict[str, pd.Timestamp] = {}
        names: dict[str, str] = {}
        local_names: dict[str, str] = {}
        currencies: dict[str, str] = {}
        input_first_date = pd.to_datetime(first_date) if first_date else None
        input_last_date = pd.to_datetime(last_date) if last_date else None

        # Collect all rate of return series first, then concatenate once (more efficient)
        fx_cache: dict[tuple[str, pd.Timestamp, pd.Timestamp], asset.Asset] = {}
        ror_series_list: list[pd.Series] = []
        for asset_item in self.asset_obj_dict.values():
            # get asset own first and last dates
            asset_own_first_date = asset_item.first_date
            asset_own_last_date = asset_item.last_date

            ror_series = self._make_ror(asset_item, base_currency_ticker, fx_cache)
            if ror_series.empty:
                raise ShortPeriodLengthError(f"No monthly returns in {base_currency_ticker} for {asset_item.symbol}.")
            ror_series_list.append(ror_series)

            # get asset first and last dates after adjusting to the currency
            asset_first_date = ror_series.index[0].to_timestamp(how="start")
            asset_last_date = ror_series.index[-1].to_timestamp(how="start")

            # check first and last dates
            fd_max = max(x for x in [asset_first_date, input_first_date] if x is not None)
            ld_min = min(x for x in [asset_last_date, input_last_date] if x is not None)
            if helpers.Date.get_difference_in_months(ld_min, fd_max).n < 2:
                raise ShortPeriodLengthError(
                    f"{asset_item.symbol} historical data period length is too short. It must be at least 3 months."
                )

            # append data to dictionaries
            currencies[asset_item.symbol] = asset_item.currency
            names[asset_item.symbol] = asset_item.name
            local_names[asset_item.symbol] = getattr(asset_item, "local_name", None) or asset_item.name
            first_dates[asset_item.symbol] = asset_first_date
            last_dates[asset_item.symbol] = asset_last_date
            own_first_dates[asset_item.symbol] = asset_own_first_date
            own_last_dates[asset_item.symbol] = asset_own_last_date

        # Concatenate all series at once (more efficient than repeated pd.concat in loop)
        df = pd.concat(ror_series_list, axis=1, join="inner")

        first_dates[base_currency_ticker] = currency_first_date
        last_dates[base_currency_ticker] = currency_last_date
        own_last_dates[base_currency_ticker] = currency_last_date
        own_first_dates[base_currency_ticker] = currency_first_date
        currencies["asset list"] = base_currency_ticker

        # get first and last dates
        first_date_list = list(first_dates.values()) + [input_first_date]
        last_date_list = list(last_dates.values()) + [input_last_date]
        list_first_date = max(x for x in first_date_list if x is not None)
        list_last_date = min(x for x in last_date_list if x is not None)

        if isinstance(df, pd.Series):
            # required to convert Series to DataFrame for single asset list
            df = df.to_frame()
        df.columns.name = "Symbols"  # required for Plotly charts

        return {
            "first_date": list_first_date,
            "last_date": list_last_date,
            "names_dict": names,
            "local_names_dict": local_names,
            "currencies_dict": currencies,
            "own_first_dates": own_first_dates,
            "own_last_dates": own_last_dates,
            "ror": df,
        }

    def _make_ror(
        self,
        list_asset: asset.Asset,
        base_currency_name: str,
        fx_cache: dict[tuple[str, pd.Timestamp, pd.Timestamp], asset.Asset],
    ) -> pd.Series:
        """
        Make asset rate of return time series.

        Parameters
        ----------
        list_asset : asset.Asset
            Asset object.
        base_currency_name : str
            Name of the base currency.
        fx_cache : dict
            Exchange rates for identical windows within this construction.

        Returns
        -------
        pd.Series
            Rate of return monthly time series for the asset.
        """
        asset_currency_name = list_asset.currency
        if asset_currency_name == base_currency_name:
            ror = list_asset.ror
        else:
            symbol = f"{asset_currency_name}{base_currency_name}.FX"
            key = (symbol, list_asset.first_date, list_asset.last_date)
            if key not in fx_cache:
                try:
                    fx_cache[key] = asset.Asset(symbol=symbol, first_date=key[1], last_date=key[2])
                except SymbolNotFoundError as error:
                    error.asset_symbol = list_asset.symbol
                    error.target_currency = base_currency_name
                    raise
            asset_currency = fx_cache[key]
            ror = self._adjust_ror_to_currency(returns=list_asset.ror, asset_currency=asset_currency)
        return ror

    @classmethod
    def _adjust_ror_to_currency(cls, returns: pd.Series, asset_currency: asset.Asset) -> pd.Series:
        """
        Adjust returns time series to a certain currency.

        Parameters
        ----------
        returns : pd.Series
            Rate of return time series.
        asset_currency : asset.Asset
            Currency asset object.

        Returns
        -------
        pd.Series
            Adjusted rate of return time series.
        """
        asset_mult = returns + 1.0
        currency_mult = asset_currency.ror + 1.0
        # join dataframes to have the same Time Series Index
        df = pd.concat([asset_mult, currency_mult], axis=1, join="inner")
        currency_mult = df.iloc[:, -1]
        asset_mult = df.iloc[:, 0]
        x = asset_mult * currency_mult - 1.0
        x = x.rename(returns.name)
        return x

    def _adjust_price_to_currency_monthly(self, price: pd.Series, asset_currency: str) -> pd.Series:
        """
        Adjust monthly time series of dividends or close values to a base currency.

        Parameters
        ----------
        price : pd.Series
            Price time series.
        asset_currency : str
            Currency of the asset.

        Returns
        -------
        pd.Series
            Adjusted price time series.
        """
        ccy_symbol = f"{asset_currency}{self.currency}.FX"
        currency_rate = asset.Asset(
            ccy_symbol, first_date=self.first_date, last_date=self.last_date
        ).close_monthly.to_frame()
        merged = price.to_frame().join(currency_rate, how="left")
        if merged.isnull().values.any():
            # can happen if the first value is missing
            merged = merged.bfill()
        return merged.iloc[:, 0].multiply(merged[ccy_symbol], axis=0)

    @staticmethod
    def _define_symbol_list(assets: list[str | type]) -> list[str]:
        """
        Extract symbols from a list of assets.

        Parameters
        ----------
        assets : list
            List of assets (can be strings or Asset-like objects).

        Returns
        -------
        list of str
            List of symbols.
        """
        return [asset.symbol if hasattr(asset, "symbol") else asset for asset in assets]

    def _add_inflation(self) -> pd.DataFrame:
        """
        Add inflation column to returns DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame with assets' rate of return and inflation.
        """
        if hasattr(self, "inflation"):
            return pd.concat([self._assets_ror, self.inflation_ts], axis=1, join="inner")
        else:
            return self._assets_ror

    def _validate_period(self, period: Any) -> None:
        """
        Validate trailing period.

        Parameters
        ----------
        period : int
            Trailing period in years.

        Raises
        ------
        ValueError
            If `period` is not positive or exceeds the available history.
        TypeError
            If `period` is not an integer.
        """
        validators.validate_integer("period", period, min_value=0, inclusive=False)
        if period > self.pl.years:
            raise ValueError(f"'period' ({period}) is beyond historical data range ({self.period_length}).")

    def _get_single_asset_dividends(self, tick: str, remove_forecast: bool = True) -> pd.Series:
        """
        Get monthly dividend time series for a single symbol and adjust to the currency.

        Parameters
        ----------
        tick : str
            Asset symbol.
        remove_forecast : bool, default True
            If True, remove forecasted (future) data.

        Returns
        -------
        pd.Series
            Monthly dividend time series.
        """
        asset = self.asset_obj_dict[tick]
        s = asset.dividends[self.first_date : self.last_date]
        if asset.currency != self.currency:
            s = self._adjust_price_to_currency_monthly(s, asset.currency)
        if remove_forecast:
            s = s[: pd.Period.now("M")]
        # Create time series with zeros to pad the empty spaces in dividends time series
        index = pd.date_range(start=self.first_date, end=self.last_date, freq="MS")  # 'MS' to include the last period
        period = index.to_period("M")
        pad_s = pd.Series(data=0, index=period)
        return s.add(pad_s, fill_value=0)

    def _get_assets_dividends(self, remove_forecast=True) -> pd.DataFrame:
        """
        Get monthly dividend time series for all assets. Dividend values are adjusted to base currency.

        Parameters
        ----------
        remove_forecast : bool, default True
            If True, all forecasted (future) data is removed from the time series.

        Returns
        -------
        pd.DataFrame
            Monthly dividend time series for all assets.
        """
        if self._assets_dividends_ts.empty:
            dic = {}
            for tick in self.symbols:
                s = self._get_single_asset_dividends(tick, remove_forecast=remove_forecast)
                dic[tick] = s
            self._assets_dividends_ts = pd.DataFrame(dic)
        return self._assets_dividends_ts

    def _make_real_return_time_series(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate real monthly return time series.

        Rate of return monthly data is adjusted for inflation.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame of monthly returns.

        Returns
        -------
        pd.DataFrame
            DataFrame of real monthly returns.

        Raises
        ------
        ValueError
            If inflation data is not available.
        """
        if not hasattr(self, "inflation"):
            raise ValueError("Real Return is not defined. Set inflation=True when initiating the class.")
        df = (1.0 + df).divide(1.0 + self.inflation_ts, axis=0) - 1.0
        df = df.drop(columns=[self.inflation])
        return df

    @property
    def _assets_dividend_yield(self) -> pd.DataFrame:
        """
        Calculate last twelve months (LTM) dividend yield time series (monthly) for each asset.

        LTM dividend yield is the sum trailing twelve months of common dividends per share divided by
        the current price per share.

        All yields are calculated in the asset list base currency after adjusting the dividends and price time series.
        Forecasted (future) dividends are removed.
        Zero value time series are created for assets without dividends.

        Returns
        -------
        pd.DataFrame
            Monthly time series of LTM dividend yield for each asset.
        """
        if self._dividend_yield.empty:
            frame = {}
            df = self._get_assets_dividends(remove_forecast=True)
            for tick in self.symbols:
                div_monthly = df[tick]
                if div_monthly.sum() != 0:
                    asset = self.asset_obj_dict[tick]
                    price_monthly_ts = asset.close_monthly.loc[self.first_date : self.last_date]
                    if asset.currency != self.currency:
                        price_monthly_ts = self._adjust_price_to_currency_monthly(price_monthly_ts, asset.currency)
                else:
                    # skipping prices if no dividends
                    div_yield = div_monthly
                    frame[tick] = div_yield
                    continue
                frame[tick] = self._get_ltm_dividend_yield(div_monthly, price_monthly_ts)
            self._dividend_yield = pd.DataFrame(frame)
        return self._dividend_yield

    @staticmethod
    def _get_ltm_dividend_yield(dividends: pd.Series, prices: pd.Series) -> pd.Series:
        """Calculate monthly calendar windows, retaining scalar handling of unusual inputs."""
        if (
            not dividends.empty
            and not prices.empty
            and all(
                isinstance(series.index, pd.PeriodIndex)
                and series.index.freqstr == "M"
                and series.index.is_monotonic_increasing
                and series.index.is_unique
                and isinstance(series.dtype, np.dtype)
                and series.dtype.kind in "biuf"
                for series in (dividends, prices)
            )
            and dividends.dtype == np.dtype("float64")
            and not np.isinf(dividends.to_numpy()).any()
        ):
            # Include missing calendar months before rolling; price gaps must not
            # expand a twelve-month window to twelve price observations.
            index = pd.period_range(
                min(dividends.index[0], prices.index[0]),
                max(dividends.index[-1], prices.index[-1]),
                freq="M",
            )
            monthly = dividends.reindex(index).fillna(0.0)
            trailing = monthly.rolling(12, min_periods=1).sum()
            return (trailing.reindex(prices.index) / prices).rename(None).rename_axis(None)

        # Keep the original date-slice semantics for nonstandard or duplicate indexes.
        monthly = dividends.copy()
        monthly.index = monthly.index.to_timestamp(how="start")
        result = pd.Series(dtype=float)
        for date in prices.index.to_timestamp(how="end"):
            # Preserve nanoseconds while avoiding pandas 2.x DateOffset conversion warnings.
            submicrosecond = pd.Timedelta(date.nanosecond, unit="ns")
            lower = date.floor("us") - pd.DateOffset(months=12) + submicrosecond
            result.loc[date] = monthly[lower:date].sum() / prices.loc[:date].iloc[-1]
        result.index = result.index.to_period("M")
        return result

    @property
    def _list_of_asset_like_objects(self) -> list[str | type]:
        """
        Return list which may include tickers or asset like objects (Portfolio, Asset).

        Returns
        -------
        list
        """
        assets = self._assets
        if not isinstance(assets, list):
            raise ValueError("Assets must be a list.")
        return assets

    @property
    def assets_ror(self) -> pd.DataFrame:
        """
        Rate of return monthly time series for all assets.

        Returns
        -------
        DataFrame
            Rate of return monthly data.
        """
        return self._assets_ror

    @property
    def assets_close_monthly(self) -> pd.DataFrame:
        """
        Show assets monthly close time series adjusted to the base currency.

        Returns
        -------
        DataFrame
            Assets monthly close time series adjusted to the base currency.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> al = ok.AssetList(["SPY.US", "BND.US"], ccy="USD")
        >>> al.assets_close_monthly.plot()
        >>> plt.show()
        """
        series_list = []  # Collect all series to concatenate once at the end
        for x in self.asset_obj_dict.values():
            series = (
                x.close_monthly
                if x.currency == self.currency
                else self._adjust_price_to_currency_monthly(x.close_monthly, x.currency)
            )
            series = series.rename(x.symbol)
            series_list.append(series)
        if len(series_list) == 1:
            assets_close_monthly = series_list[0].to_frame()
        else:
            assets_close_monthly = pd.concat(series_list, axis=1, join="inner")
        assets_close_monthly = assets_close_monthly[self.first_date : self.last_date]
        return assets_close_monthly

    @property
    def symbols(self) -> list[str]:
        """
        Return a list of used financial symbols.

        Symbols are similar to tickers but have a namespace information:

        * SPY.US is a symbol
        * SPY is a ticker

        Returns
        -------
        list of str
            List of used symbols.
        """
        return self._define_symbol_list(self._list_of_asset_like_objects)

    @property
    def tickers(self) -> list[str]:
        """
        Return a list of used tickers (symbols without a namespace).

        Tickers are similar to symbols but do not have namespace information:

        * SPY is a ticker
        * SPY.US is a symbol

        Returns
        -------
        list of str
            List of used tickers.
        """
        return [x.split(".", 1)[0] for x in self.symbols]

    @property
    def currency(self) -> str:
        """
        Return the base currency.

        Such properties as rate of return and risk are adjusted to the base currency.

        Returns
        -------
        str
            Base currency.
        """
        return self._currency.currency

    def plot_assets(
        self,
        kind: str = "mean",
        tickers: str | list = "tickers",
        pct_values: bool = False,
        xy_text: tuple = (0, 10),
        **kwargs,
    ) -> Axes:
        """
        Plot asset points on the risk-return chart with annotations.

        Annualized values for risk and return are used.
        Risk is the standard deviation of monthly rate of return time series.
        Return can be an annualized mean return (expected return) or CAGR (compound annual growth rate).

        Parameters
        ----------
        kind : {'mean', 'cagr'}, default 'mean'
            Type of return: annualized mean return (expected return) or CAGR (compound annual growth rate).

        tickers : {'tickers', 'names', 'local_names'} or list of str, default 'tickers'
            Annotation type for assets.

            - 'tickers': asset symbols are shown in the form 'SPY.US'.
            - 'names': asset names are shown (for example, 'SPDR S&P 500 ETF Trust').
            - 'local_names': native-language names (e.g. 'Сбербанк' / '贵州茅台').
            - list of str: custom annotations for each asset.

            .. note::
                Rendering native ('local_names') labels written in CJK scripts
                (Chinese, Japanese, Korean) requires a CJK-capable matplotlib
                font; with the default fonts such glyphs appear as tofu boxes.

        pct_values : bool, default False
            If True, show risk and return values in percent.
            If False, show values as decimals.

        xy_text : tuple, default (0, 10)
            The shift of the annotation text (x, y) from the point.

        **kwargs
            Arbitrary keyword arguments passed to matplotlib.pyplot.scatter.

        Returns
        -------
        Axes
            Matplotlib axes object.

        Examples
        --------
        >>> import matplotlib.pyplot as plt

        >>> al = ok.AssetList(["SPY.US", "AGG.US"], ccy="USD", inflation=False)
        >>> al.plot_assets()
        >>> plt.show()

        Plotting with default parameters values shows expected return, ticker annotations and algebraic values
        for risk and return.
        To use CAGR instead of expected return use kind='cagr'.

        >>> al.plot_assets(
        ...     kind="cagr",
        ...     tickers=["US Stocks", "US Bonds"],  # use custom annotations for the assets
        ...     pct_values=True,  # risk and return values are in percents
        ... )
        >>> plt.show()
        """
        risk_monthly = self._assets_ror.std()
        mean_return_monthly = self._assets_ror.mean()
        risks = helpers.Float.annualize_risk(risk_monthly, mean_return_monthly)
        if kind == "mean":
            returns = helpers.Float.annualize_return(self._assets_ror.mean())
        elif kind == "cagr":
            returns = helpers.Frame.get_cagr(self._assets_ror).loc[self.symbols]
        else:
            raise ValueError('kind should be "mean" or "cagr".')
        # set lists for single point scatter
        if len(self.symbols) < 2:
            risks = [risks]
            returns = [returns]
        # set the plot
        ax = plt.gca()
        plt.autoscale(enable=True, axis="both", tight=False)
        ax.margins(0.05, 0.1)  # increase margins on Y-axis from 5% to 10% as `annotate` moves text upwards
        m = 100 if pct_values else 1
        ax.scatter(risks * m, returns * m, zorder=10, **(kwargs or {}))
        # Set the labels
        if tickers == "tickers":
            asset_labels = self._asset_labels("ticker")
        elif tickers == "names":
            asset_labels = self._asset_labels("name")
        elif tickers == "local_names":
            asset_labels = self._asset_labels("local_name")
        else:
            if not isinstance(tickers, list):
                raise ValueError("tickers parameter should be a list of string labels.")
            if len(tickers) != len(self.symbols):
                raise ValueError("labels and tickers must be of the same length")
            asset_labels = tickers
        # draw the points and print the labels
        for label, x, y in zip(asset_labels, risks, returns):  # noqa: B905
            ax.annotate(
                label,  # this is the text
                (x * m, y * m),  # this is the point to label
                textcoords="offset points",  # how to position the text
                xytext=(xy_text),  # distance from text to points (x,y)
                ha="center",  # horizontal alignment can be left, right or center
            )
        return ax
