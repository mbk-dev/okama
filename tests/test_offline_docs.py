from collections.abc import Iterator

import pandas as pd
import pytest

import okama as ok
from docs.offline import setup


@pytest.fixture
def docs_build() -> Iterator[None]:
    """Run the Sphinx extension without requiring Sphinx in the test group."""
    callbacks = {}

    class Build:
        def connect(self, event: str, callback: object) -> None:
            callbacks[event] = callback

    app = Build()
    original = ok.API.connect
    setup(app)
    assert ok.API.connect == original
    callbacks["env-before-read-docs"](app, None, [])
    try:
        yield
    finally:
        callbacks["build-finished"](app, None)
        assert ok.API.connect == original


def test_reference_portfolio_uses_repeatable_offline_history(docs_build: None) -> None:
    assets = ["SPY.US", "BND.US"]
    window = ok.AssetList(assets, first_date="2019-01", last_date="2020-12")
    assert window.assets_ror.shape == (24, 2)
    assert window.assets_ror.corr().iloc[0, 1] < 1
    pd.testing.assert_frame_equal(window.assets_ror, ok.AssetList(assets).assets_ror.loc["2019":"2020"])


def test_reference_plot_rejects_misspelled_ticker(docs_build: None) -> None:
    with pytest.raises(ValueError, match="SPYY.US"):
        ok.Asset("SPYY.US")
