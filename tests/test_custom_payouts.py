import numpy as np
import pandas as pd
import pytest

import okama as ok
from tests.helpers.factories import FakeAsset, FakeCurrencyAsset

MONTHS = pd.period_range("2024-12", periods=4, freq="M")
RETURNS = pd.Series([0, 0.1, 0], index=MONTHS[1:])
CLOSE = pd.Series([100, 98, 107.8, 107.8], index=MONTHS)
CASH = pd.Series([0, 2, 0, 0], index=MONTHS)


def events(values: list[float], *dates: str) -> pd.Series:
    return pd.Series(values, index=pd.to_datetime(list(dates)))


def test_known_portfolio_dividends_with_splits() -> None:
    stock = ok.CustomAsset(
        "X",
        "USD",
        close=pd.Series([100, 48, 48, 48], MONTHS),
        dividends=events([2, 1], "2025-01-10", "2025-01-20"),
        splits=events([2], "2025-01-15"),
    )
    pf = ok.Portfolio([stock], inflation=False)
    np.testing.assert_allclose(pf.assets_close_monthly["X"], [48, 48, 48])
    np.testing.assert_allclose(pf.dividends, [40, 0, 0])


def test_dividends_precede_monthly_rebalancing() -> None:
    stock = ok.CustomAsset("X", "USD", close=pd.Series([100, 108, 108, 108], MONTHS), dividends=CASH)
    cash = ok.CustomAsset("Y", "USD", close=pd.Series(100, MONTHS), dividends=CASH * 0)
    pf = ok.Portfolio([stock, cash], inflation=False)
    np.testing.assert_allclose(pf.dividends, [10, 0, 0])


def test_mixed_cash_includes_both_assets(monkeypatch: pytest.MonkeyPatch) -> None:
    stock = ok.CustomAsset("X", "USD", close=CLOSE, dividends=CASH)
    api = FakeAsset("B.US", RETURNS.rename("B.US") * 0)
    api.dividends = pd.Series([1.0, 0, 0], index=RETURNS.index)
    fixtures = {"USD.FX": FakeCurrencyAsset("USD.FX"), "B.US": api}

    def lookup(symbol: str, **kwargs: object) -> object:
        return fixtures[symbol]

    monkeypatch.setattr(ok.asset, "Asset", lookup)
    pf = ok.Portfolio([stock, "B.US"], inflation=False)
    np.testing.assert_allclose(pf.dividends, [15, 0, 0], atol=1e-12)


def test_reinvestment_increases_shares_for_the_next_payment() -> None:
    stock = ok.CustomAsset(
        "X", "USD", close=pd.Series([100, 98, 98, 98], MONTHS), dividends=pd.Series([0, 2, 1, 0], MONTHS)
    )
    pf = ok.Portfolio([stock], inflation=False)
    pd.testing.assert_series_equal(pf.dividends, pd.Series([20, 1000 / 98, 0], MONTHS[1:], name=pf.symbol))
