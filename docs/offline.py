"""Synthetic inputs for the executable plots in the API reference."""

from contextlib import ExitStack
import json
import random
import re
from typing import TYPE_CHECKING
from unittest.mock import patch
from zlib import crc32

import numpy as np
import pandas as pd

from okama.api import namespaces
from okama.api.api_methods import API

if TYPE_CHECKING:
    from sphinx.application import Sphinx


# Keep the inputs explicit so a typo in a plot fails the build.
CURRENCIES = {
    **dict.fromkeys(
        "AGG.US BND.US GLD.US PGJ.US SPY.US T.US VBMFX.US VFINX.US VNQ.US VOO.US XOM.US "
        "FNER.INDX SP500TR.INDX GC.COMM SPXS.LSE USD.FX USD.INFL".split(),
        "USD",
    ),
    **dict.fromkeys(["MCFTR.INDX", "RGBITR.INDX", "RUB.FX", "USDRUB.FX", "RUB.INFL"], "RUB"),
    **dict.fromkeys(["EUR.FX", "USDEUR.FX", "EUR.INFL"], "EUR"),
    "ILS.INFL": "ILS",
}


def connect(
    endpoint: str,
    symbol: str,
    first_date: str | pd.Timestamp | None = None,
    last_date: str | pd.Timestamp | None = None,
    period: str = "d",
) -> str:
    """Serve the JSON and CSV consumed by okama's normal query and calculation code."""
    if endpoint == API.endpoint_assets_namespaces:
        return json.dumps(["US", "INDX", "COMM", "LSE", "FX"])
    if endpoint == API.endpoint_no_dividends_namespaces:
        return json.dumps(["INDX", "COMM", "FX"])
    if symbol not in CURRENCIES:
        raise ValueError(f"No documentation input for {symbol} at {endpoint}")
    ticker, exchange = symbol.split(".")
    if endpoint == API.endpoint_symbol:
        return json.dumps(
            {
                "code": ticker,
                "name": f"Example {ticker}",
                "exchange": exchange,
                "currency": CURRENCIES[symbol],
                "country": "",
                "isin": "",
                "type": exchange,
            }
        )

    # Generate the whole history before slicing so overlapping windows agree.
    months = pd.period_range("1980-01" if symbol == "ILS.INFL" else "1984-01", "2024-12", freq="M")
    rng = np.random.default_rng(crc32(symbol.encode()))
    returns = pd.Series(rng.normal(0.006, 0.04, len(months)), index=months, name=symbol)
    if endpoint == API.endpoint_macro:
        values = returns / 20 + 0.002
    elif endpoint == API.endpoint_dividends:
        values = 0.25 * (1.03 ** (months.year - 1984))
        values = pd.Series(values, index=months, name=symbol)[2::3]
    elif endpoint == API.endpoint_close:
        values = 100 * (1 + returns).cumprod()
    elif endpoint == API.endpoint_ror:
        values = returns
    else:
        raise ValueError(f"Unsupported documentation request for {symbol} at {endpoint}")
    start = pd.Period(first_date, "M") if first_date else None
    end = pd.Period(last_date, "M") if last_date else None
    return values.loc[start:end].to_timestamp().to_csv(index_label="Date")


def prepare_plots(app: "Sphinx", what: str, name: str, obj: object, options: object, lines: list[str]) -> None:
    """Label numpydoc plots and show the seed in the code Matplotlib executes."""
    if ".. plot::" not in lines:
        return
    for index, line in enumerate(lines):
        if line == ".. plot::":
            lines.insert(index + 1, "   :caption: Illustration using synthetic data.")
        elif ".PortfolioDCF." in name:
            call = re.fullmatch(r"(\s*>>> pf\.dcf\.set_mc_parameters\([^()]+)(\)\s*(?:#.*)?)", line)
            if call and not re.search(r"\bseed\s*=", call[1]):
                lines[index] = f"{call[1]}, seed=42{call[2]}"


def setup(app: "Sphinx") -> None:
    """Limit the replacement and namespace lookups to this Sphinx build."""
    app.connect("autodoc-process-docstring", prepare_plots)
    app.connect("env-before-read-docs", use_local_data)


def use_local_data(app: "Sphinx", env: object, docnames: list[str]) -> None:
    """Start only once Sphinx has entered the build-finished error handling scope."""
    stack = ExitStack()
    stack.callback(random.setstate, random.getstate())
    stack.callback(np.random.set_state, np.random.get_state())
    app.connect("build-finished", lambda app, error: stack.close())
    stack.enter_context(patch.object(API, "connect", staticmethod(connect)))
    for lookup in (namespaces.get_assets_namespaces, namespaces.no_dividends_namespaces):
        stack.enter_context(patch.object(namespaces, lookup.__name__, lookup.__wrapped__))
