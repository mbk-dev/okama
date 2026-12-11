import pandas as pd
import requests

from okama import settings
from okama.api.request_scope import data_request_scope
from okama.common.error import SymbolNotFoundError


class API:
    """
    Set of methods to get data from API.
    """

    api_url = settings.api_url
    default_timeout = settings.api_default_timeout  # seconds

    endpoint_ror = "/api/ts/ror/"
    endpoint_symbol = "/api/symbol/"
    endpoint_search = "/api/search/"
    endpoint_live_price = "/api/live_price/"
    endpoint_adjusted_close = "/api/ts/adjusted_close/"
    endpoint_close = "/api/ts/close/"
    endpoint_dividends = "/api/ts/dividends/"
    endpoint_nav = "/api/ts/nav/"
    endpoint_macro = "/api/ts/macro/"
    # namespaces endpoints
    endpoint_namespaces = "/api/namespaces/"
    endpoint_assets_namespaces = "/api/assets_namespaces/"
    endpoint_macro_namespaces = "/api/macro_namespaces/"
    endpoint_no_dividends_namespaces = "/api/no_dividends_namespaces/"

    @classmethod
    def connect(
        cls,
        endpoint: str = endpoint_ror,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
        period: str = "d",
    ) -> str:
        with data_request_scope() as scope:
            if isinstance(first_date, pd.Timestamp):
                first_date = first_date.strftime("%Y-%m-%d")
            if isinstance(last_date, pd.Timestamp):
                last_date = last_date.strftime("%Y-%m-%d")
            key = (cls, cls.api_url, endpoint, symbol, first_date, last_date, period)
            if endpoint == cls.endpoint_symbol:
                cached = scope.metadata(key)
                if cached is not None:
                    return cached
            session = scope.session()
            request_url = cls.api_url + endpoint + symbol
            params = {"first_date": first_date, "last_date": last_date, "period": period}
            try:
                r = session.get(request_url, params=params, verify=True, timeout=cls.default_timeout)
                r.raise_for_status()
            except requests.exceptions.ConnectionError as errc:
                raise requests.exceptions.ConnectionError(
                    f"Failed to connect to {cls.api_url}. The server may be temporarily unavailable."
                ) from errc
            except requests.exceptions.HTTPError as errh:
                raise cls._http_error(r, endpoint, symbol, request_url) from errh
            text = r.text
            if endpoint == cls.endpoint_symbol:
                scope.remember_metadata(key, text)
            return text

    @classmethod
    def _http_error(
        cls, response: requests.Response, endpoint: str, symbol: str, request_url: str
    ) -> requests.HTTPError:
        status = response.status_code
        if status == 404:
            message = f"{symbol} is not found in the database."
            if endpoint == cls.endpoint_symbol:
                error = SymbolNotFoundError(message, status, response=response)
                error.symbol = symbol
                return error
            return requests.HTTPError(message, status)
        if status == 400:
            return requests.HTTPError(f"Bad request for {symbol}: {response.text}", status, request_url)
        return requests.HTTPError(
            f"HTTP error fetching data for {symbol}:", status, response.reason, response.text, request_url
        )

    @classmethod
    def get_ror(
        cls,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
        period: str = "m",
    ):
        return cls.connect(
            endpoint=cls.endpoint_ror,
            symbol=symbol,
            first_date=first_date,
            last_date=last_date,
            period=period,
        )

    @classmethod
    def get_adjusted_close(
        cls,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
        period: str = "m",
    ):
        return cls.connect(
            endpoint=cls.endpoint_adjusted_close,
            symbol=symbol,
            first_date=first_date,
            last_date=last_date,
            period=period,
        )

    @classmethod
    def get_close(
        cls,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
        period: str = "m",
    ):
        return cls.connect(
            endpoint=cls.endpoint_close,
            symbol=symbol,
            first_date=first_date,
            last_date=last_date,
            period=period,
        )

    @classmethod
    def get_dividends(
        cls,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
    ):
        return cls.connect(
            endpoint=cls.endpoint_dividends,
            symbol=symbol,
            first_date=first_date,
            last_date=last_date,
        )

    @classmethod
    def get_nav(
        cls,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
        period: str = "m",
    ):
        return cls.connect(
            endpoint=cls.endpoint_nav,
            symbol=symbol,
            first_date=first_date,
            last_date=last_date,
            period=period,
        )

    @classmethod
    def get_macro(
        cls,
        symbol: str = settings.default_ticker,
        first_date: str | pd.Timestamp | None = None,
        last_date: str | pd.Timestamp | None = None,
        period: str = "m",
    ):
        """
        Get macro time series (monthly).
        """
        return cls.connect(
            endpoint=cls.endpoint_macro,
            symbol=symbol,
            first_date=first_date,
            last_date=last_date,
            period=period,
        )

    @classmethod
    def get_namespaces(cls):
        return cls.connect(endpoint=cls.endpoint_namespaces, symbol="")

    @classmethod
    def get_symbols_in_namespace(cls, namespace: str = settings.default_namespace):
        return cls.connect(endpoint=cls.endpoint_namespaces, symbol=namespace)

    @classmethod
    def get_assets_namespaces(cls):
        return cls.connect(endpoint=cls.endpoint_assets_namespaces, symbol="")

    @classmethod
    def get_macro_namespaces(cls):
        return cls.connect(endpoint=cls.endpoint_macro_namespaces, symbol="")

    @classmethod
    def get_no_dividends_namespaces(cls):
        return cls.connect(endpoint=cls.endpoint_no_dividends_namespaces, symbol="")

    @classmethod
    def get_symbol_info(cls, symbol: str):
        return cls.connect(endpoint=cls.endpoint_symbol, symbol=symbol)

    @classmethod
    def search(cls, search_string: str):
        return cls.connect(endpoint=cls.endpoint_search, symbol=search_string)

    @classmethod
    def get_live_price(cls, symbol: str):
        return cls.connect(endpoint=cls.endpoint_live_price, symbol=symbol)
