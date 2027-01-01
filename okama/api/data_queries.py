from collections.abc import Iterator
from io import StringIO
import json
import re

import pandas as pd
import numpy as np

from okama.api import api_methods, namespaces


# Keep integer tokens on the Python engine for signed zero and pandas 2.x precision.
_NUMERIC_HISTORY = re.compile(
    r"[^,\r\n\"\x00]*,[^,\r\n\"\x00]+\r?\n"
    r"(?:[0-9]{4}-[0-9]{2}-[0-9]{2},(?![+-]?[0-9]+(?:\r?\n|\Z))[+-]?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?(?:\r?\n|\Z))+"
)


class QueryData:
    """
    Set of methods to get symbols data from api_methods.API.
    """

    @staticmethod
    def get_symbol_info(symbol: str) -> dict[str, str]:
        json_input = api_methods.API.get_symbol_info(symbol)
        return json.loads(json_input)

    @staticmethod
    def csv_to_series(csv_input: str, period: str) -> pd.Series:
        return QueryData._read_history(csv_input, period, "c" if _NUMERIC_HISTORY.fullmatch(csv_input) else "python")

    @staticmethod
    def _read_history(csv_input: str, period: str, engine: str) -> pd.Series:
        ts = pd.read_csv(
            StringIO(csv_input),
            delimiter=",",
            index_col=0,
            parse_dates=[0],
            dayfirst=False,
            date_format="mixed",
            dtype={1: np.float64},
            engine=engine,
        )
        if not ts.empty:
            ts.index = ts.index.to_period(period.upper())
            ts = ts.squeeze("columns")
        return ts

    @staticmethod
    def _monthly_histories(payloads: list[str]) -> Iterator[pd.Series]:
        """Keep each combined parser input to at most eight 32 KiB ASCII histories."""
        for start in range(0, len(payloads), 8):
            yield from QueryData._monthly_batch(payloads[start : start + 8])

    @staticmethod
    def _monthly_batch(payloads: list[str]) -> Iterator[pd.Series]:
        """Parse a bounded group of plain returns, preserving each history's own dates."""

        def independent() -> Iterator[pd.Series]:
            # Validate each asset before parsing the next potentially malformed response.
            return (QueryData.csv_to_series(text, "M") for text in payloads)

        if len(payloads) < 2:
            return independent()
        bodies = []
        labels = []
        for text in payloads:
            if len(text) > 32 * 1024 or not text.isascii() or not _NUMERIC_HISTORY.fullmatch(text):
                return independent()
            header, body = text.split("\n", 1)
            date, name = header.rstrip("\r").split(",")
            # Leave pandas' header normalization (e.g. duplicate names) to the original reader.
            if date not in ("Date", "") or name == date or not re.fullmatch(r"[\w.-]+", name):
                return independent()
            bodies.append(body if body.endswith("\n") else body + "\n")
            labels.append((date or None, name))

        try:
            combined = QueryData._read_history("Date,value\n" + "".join(bodies), "M", "c")
        except (AttributeError, ValueError, OverflowError):
            # A syntactically numeric response can still have an invalid date or exponent.
            return independent()
        result = []
        start = 0
        for body, (date, name) in zip(bodies, labels, strict=True):
            end = start + body.count("\n")
            history = combined.iloc[start:end].copy()
            history.index.name = date
            history.name = name
            result.append(history)
            start = end
        return iter(result)

    @staticmethod
    def get_macro_ts(
        symbol: str,
        first_date: str | None = None,
        last_date: str | None = None,
        period: str = "M",
    ) -> pd.Series:
        """
        Requests api_methods.API for Macroeconomic indicators time series (monthly data).
        - Inflation time series
        - Bank rates time series
        """
        csv_input = api_methods.API.get_macro(symbol=symbol, first_date=first_date, last_date=last_date, period=period)
        return QueryData.csv_to_series(csv_input, period=period)

    @staticmethod
    def get_ror(
        symbol: str,
        first_date: str = "1913-01-01",
        last_date: str = "2100-01-01",
        period="M",
    ) -> pd.Series:
        """
        Requests api_methods.API for rate of return time series.
        """
        csv_input = api_methods.API.get_ror(symbol=symbol, first_date=first_date, last_date=last_date, period=period)
        return QueryData.csv_to_series(csv_input, period)

    @staticmethod
    def get_nav(
        symbol: str,
        first_date: str = "1913-01-01",
        last_date: str = "2100-01-01",
        period="M",
    ) -> pd.Series:
        """
        NAV time series for funds (works for PIF namespace only).
        """
        csv_input = api_methods.API.get_nav(symbol=symbol, first_date=first_date, last_date=last_date, period=period)
        return QueryData.csv_to_series(csv_input, period=period)

    @staticmethod
    def get_close(
        symbol: str,
        first_date: str = "1913-01-01",
        last_date: str = "2100-01-01",
        period="M",
    ) -> pd.Series:
        """
        Gets 'close' time series for a ticker.
        """
        csv_input = api_methods.API.get_close(symbol=symbol, first_date=first_date, last_date=last_date, period=period)
        return QueryData.csv_to_series(csv_input, period)

    @staticmethod
    def get_adj_close(
        symbol: str,
        first_date: str = "1913-01-01",
        last_date: str = "2100-01-01",
        period="M",
    ) -> pd.Series:
        """
        Gets 'adjusted close' time series for a ticker.
        """
        csv_input = api_methods.API.get_adjusted_close(
            symbol=symbol, first_date=first_date, last_date=last_date, period=period
        )
        return QueryData.csv_to_series(csv_input, period)

    @staticmethod
    def get_dividends(
        symbol: str,
        first_date: str = "1913-01-01",
        last_date: str = "2100-01-01",
    ) -> pd.Series:
        """
        Dividends time series daily data (dividend payment day should be considered).
        """
        if symbol.split(".", 1)[-1] not in namespaces.no_dividends_namespaces():
            csv_input = api_methods.API.get_dividends(symbol, first_date=first_date, last_date=last_date)
            ts = QueryData.csv_to_series(csv_input, period="D")
        else:
            # make empty time series when no dividends
            ts = pd.Series(dtype=float)
            ts = ts.rename(symbol)
        return ts

    @staticmethod
    def get_live_price(symbol: str) -> float:
        price = api_methods.API.get_live_price(symbol)
        return float(price)
