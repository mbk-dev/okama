Local asset histories
=====================

Use ``ok.CustomAsset`` to analyze a strategy or a fund whose history you already
have. Give each asset a unique symbol and specify the currency of its returns.
The display name defaults to the symbol.

A portfolio from local data
---------------------------

This example works without a network connection. Both assets use the portfolio
currency and the portfolio does not request inflation data.

.. code-block:: python

    import pandas as pd
    import okama as ok

    months = pd.period_range("2024-12", periods=5, freq="M")
    fund = ok.CustomAsset(
        symbol="FUND.CUSTOM",
        name="Private fund",
        currency="USD",
        ror=pd.Series([0.02, -0.01, 0.0, 0.015], index=months[1:]),
        dividends=pd.Series([0.50], index=pd.to_datetime(["2025-03-14"])),
    )
    stock = ok.CustomAsset(
        symbol="STOCK.CUSTOM",
        currency="USD",
        close=pd.Series([100, 48, 48, 48, 50], index=months),
        dividends=pd.Series([2, 1], index=pd.to_datetime(["2025-01-10", "2025-01-20"])),
        splits=pd.Series([2], index=pd.to_datetime(["2025-01-15"])),
    )
    portfolio = ok.Portfolio([fund, stock], weights=[0.6, 0.4], inflation=False)
    print(portfolio.ror)

January's split doubles the share count. On the new share basis the opening
price is 50, the two payments add up to 2 and the closing price is 48.
The total return for January is zero.

Mixing local and API histories
------------------------------

Pass the same objects to any of the four constructors. A ticker requires API
access. Currency conversion and inflation also use API data. The common
window must have at least three months of returns.

.. code-block:: python

    assets = [fund, "SPY.US"]
    comparison = ok.AssetList(assets, inflation=False)
    mixed = ok.Portfolio(assets, inflation=False)
    single = ok.EfficientFrontierSingle(assets)
    multi = ok.EfficientFrontier(assets)
    print(mixed.ror)

Choosing histories
------------------

Supply numeric pandas Series in chronological order with a DatetimeIndex or
PeriodIndex. Use one of the following sources of monthly total return.

* ``ror`` contains monthly decimal returns including distributions. A value
  of 0.02 represents a 2% gain. Returns must exceed −100%.
* ``adj_close`` contains positive prices adjusted for splits and distributions.
  Month-to-month percentage changes give the returns.
* ``close`` and ``dividends`` give prices before dividend adjustment and cash
  per share. The return equals the closing price plus that month's payouts,
  divided by the previous close, minus one. This assumes month-end reinvestment.

Each price history needs one baseline month preceding the first return.
Daily prices use the last observation of each month. Leave no gaps. If you
provide multiple return sources, their monthly returns must agree within
``1e-8 + 1e-6 * max(abs(x), abs(y))``. A vendor using daily reinvestment may
produce different returns. Dividends are never added twice.

The generated monthly ``adj_close`` ends at the last available closing price.
Without ``close`` it starts at 100 before the first return. This normalized
series cannot determine share counts. Portfolio cash dividends require
both prices and payments for every holding.

Payments and share splits
-------------------------

Use a monthly PeriodIndex for a complete monthly dividend series or provide
payment dates for individual events. An explicit series of zeros confirms
no payments. Omitting dividends leaves them unknown. A missing payment date
in a complete event list contributes zero.

Use raw prices with dated ``splits``. Factors are new shares per old share,
so 2 means a two-for-one split and 0.2 means one share for five. A payment
on the effective date uses the new basis. Supply exact payment dates for
nonzero distributions in split months. For histories already on a common
share basis, omit ``splits``. The original prices and payments remain available as ``close`` and ``dividend_events``.
Monthly ``close_monthly`` and ``dividends`` use the final share basis so that
prices, cash flows and share counts are comparable across the history.
