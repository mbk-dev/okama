from collections.abc import Callable, Iterator
import inspect

import pandas as pd
import pytest

import okama as ok
from docs.offline import setup


@pytest.fixture
def docs_build() -> Iterator[Callable]:
    """Run the Sphinx extension without requiring Sphinx in the test group."""
    callbacks = {}

    class Build:
        def connect(self, event: str, callback: Callable) -> None:
            callbacks[event] = callback

    app = Build()
    original = ok.API.connect
    setup(app)
    assert ok.API.connect == original
    callbacks["env-before-read-docs"](app, None, [])
    try:
        yield callbacks["autodoc-process-docstring"]
    finally:
        callbacks["build-finished"](app, None)
        assert ok.API.connect == original


def test_reference_portfolio_uses_repeatable_offline_history(docs_build: Callable) -> None:
    assets = ["SPY.US", "BND.US"]
    window = ok.AssetList(assets, first_date="2019-01", last_date="2020-12")
    assert window.assets_ror.shape == (24, 2)
    assert window.assets_ror.corr().iloc[0, 1] < 1
    pd.testing.assert_frame_equal(window.assets_ror, ok.AssetList(assets).assets_ror.loc["2019":"2020"])


def test_reference_plot_rejects_misspelled_ticker(docs_build: Callable) -> None:
    with pytest.raises(ValueError, match="SPYY.US"):
        ok.Asset("SPYY.US")


@pytest.mark.parametrize("method", ["monte_carlo_wealth", "monte_carlo_cash_flow", "plot_forecast_monte_carlo"])
def test_monte_carlo_plot_shows_the_seed_it_runs(docs_build: Callable, method: str) -> None:
    obj = getattr(ok.PortfolioDCF, method)
    lines = [".. plot::", "", *["    " + line for line in inspect.getdoc(obj).splitlines()]]
    docs_build(None, "method", f"okama.PortfolioDCF.{method}", obj, {}, lines)
    calls = [line for line in lines if ">>> pf.dcf.set_mc_parameters(" in line]
    assert len(calls) == 1
    assert "seed=42)" in calls[0]


def test_plot_preserves_explicit_seeds_and_other_calls(docs_build: Callable) -> None:
    code = ["    >>> pf.dcf.set_mc_parameters(seed=11)", "    >>> pf.dcf.monte_carlo_wealth().plot()"]
    lines = [".. plot::", "", *code]
    docs_build(None, "method", "okama.PortfolioDCF.monte_carlo_wealth", None, {}, lines)
    assert lines[-2:] == code
