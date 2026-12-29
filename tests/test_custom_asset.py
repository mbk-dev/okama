import re
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

import okama as ok
from okama.custom_asset import CustomAsset
from okama.common.error import ShortPeriodLengthError
from tests.helpers.factories import FakeAsset, FakeCurrencyAsset

MONTHS = pd.period_range("2024-12", periods=4, freq="M")
RETURNS = pd.Series([0, 0.1, 0], index=MONTHS[1:])
CLOSE = pd.Series([100, 98, 107.8, 107.8], index=MONTHS)
ADJUSTED = pd.Series([49, 49, 53.9, 53.9], index=MONTHS)
CASH = pd.Series([0, 2, 0, 0], index=MONTHS)
FIELDS = ["ror", "close", "adj_close", "dividends", "splits"]


def events(values: list[float], *dates: str) -> pd.Series:
    return pd.Series(values, index=pd.to_datetime(list(dates)))


@pytest.mark.parametrize("fields", [c for n in range(6) for c in combinations(FIELDS, n)])
def test_history_combinations(fields: tuple[str, ...]) -> None:
    split = "splits" in fields
    histories = {
        "ror": RETURNS,
        "close": pd.Series([200, 98, 107.8, 107.8], index=MONTHS) if split else CLOSE,
        "adj_close": ADJUSTED,
        "dividends": events([2], "2025-01-25"),
        "splits": events([2], "2025-01-10"),
    }
    kwargs = {key: histories[key] for key in fields}
    if (split and "close" not in fields) or set(fields) <= {"close", "splits"} or fields == ("dividends",):
        with pytest.raises(ValueError, match="close|ror"):
            CustomAsset("X", "USD", **kwargs)
        return
    asset = CustomAsset("X", "USD", **kwargs)
    pd.testing.assert_series_equal(asset.ror, RETURNS.rename("X"), atol=1e-12)
    expected = [100, 100, 110, 110]
    if "adj_close" in fields:
        expected = ADJUSTED.tolist()
    elif "close" in fields:
        expected = [98, 98, 107.8, 107.8]
    np.testing.assert_allclose(asset.adj_close, expected)
    assert asset.adj_close.index.equals(MONTHS)
    if "close" in fields:
        np.testing.assert_allclose(asset.close_monthly, CLOSE)
    else:
        with pytest.raises(ValueError, match="close"):
            _ = asset.close_monthly
    if "dividends" in fields:
        np.testing.assert_allclose(asset.dividends, [2, 0, 0])
    else:
        with pytest.raises(ValueError, match="dividends"):
            _ = asset.dividends


def test_reverse_split_and_forward_split_leave_investment_unchanged() -> None:
    asset = CustomAsset(
        "X",
        "USD",
        close=pd.Series([100, 50, 250, 250], MONTHS),
        dividends=CASH * 0,
        splits=events([2, 0.2], "2025-01-01", "2025-02-01"),
    )
    np.testing.assert_allclose(asset.ror, 0)
    np.testing.assert_allclose(asset.adj_close, 250)
    np.testing.assert_allclose(asset.close, [100, 50, 250, 250])


def test_payments_use_share_basis_on_each_event_date() -> None:
    prices = events([100, 95, 48, 48, 48], "2024-12-31", "2025-01-09", "2025-01-31", "2025-02-28", "2025-03-31")
    asset = CustomAsset(
        "X",
        "USD",
        close=prices,
        dividends=events([2, 0.5, 0.5], "2025-01-10", "2025-01-15", "2025-01-20"),
        splits=events([2], "2025-01-15"),
    )
    np.testing.assert_allclose(asset.dividends, [2, 0, 0])
    np.testing.assert_allclose(asset.adj_close, 48)
    np.testing.assert_allclose(asset.ror, 0)
    np.testing.assert_allclose(asset.close_monthly, [50, 48, 48, 48])


def test_multiple_splits_in_month() -> None:
    asset = CustomAsset(
        "X",
        "USD",
        close=pd.Series([100, 25, 25, 25], MONTHS),
        dividends=CASH * 0,
        splits=events([2, 2], "2025-01-01", "2025-01-20"),
    )
    np.testing.assert_allclose(asset.ror, 0)


@pytest.mark.parametrize("field", ["ror", "adj_close", "close", "dividends"])
def test_conflict_identifies_month_and_sources(field: str) -> None:
    inputs = {"ror": RETURNS.copy(), "adj_close": ADJUSTED.copy(), "close": CLOSE.copy(), "dividends": CASH.copy()}
    inputs[field].loc["2025-01"] += 1
    with pytest.raises(ValueError, match="FUND.*2025-01") as err:
        CustomAsset("FUND", "USD", **inputs)
    expected = {
        "ror": {"ror": 1.0, "adj_close": 0.0},
        "adj_close": {"ror": 0.0, "adj_close": 1 / 49},
        "close": {"ror": 0.0, "close + dividends": 0.01},
        "dividends": {"ror": 0.0, "close + dividends": 0.01},
    }
    assert_conflicting_returns(err.value, expected[field])


def assert_conflicting_returns(error: ValueError, expected: dict[str, float]) -> None:
    pairs = re.findall(r"(ror|adj_close|close \+ dividends) gives ([-+0-9.eE]+)", str(error))
    assert {source: float(value.rstrip(".")) for source, value in pairs} == pytest.approx(expected)


def test_adjusted_and_cash_returns_conflict_without_supplied_ror() -> None:
    with pytest.raises(ValueError, match="FUND.*2025-01") as err:
        CustomAsset("FUND", "USD", adj_close=ADJUSTED, close=CLOSE, dividends=CASH * 2)
    assert_conflicting_returns(err.value, {"adj_close": 0.0, "close + dividends": 0.02})


def test_monthly_cash_needs_no_baseline_payment() -> None:
    stock = CustomAsset("X", "USD", close=CLOSE, dividends=CASH.iloc[1:])
    pd.testing.assert_series_equal(stock.ror, RETURNS.rename("X"), atol=1e-12)
    pd.testing.assert_series_equal(stock.dividends, CASH.iloc[1:].astype(float).rename("X"))


@pytest.mark.parametrize("dated", [True, False])
def test_nonzero_baseline_payment_is_outside_returns(dated: bool) -> None:
    cash = CASH.copy()
    cash.iloc[0] = 1
    with pytest.raises(ValueError, match="dividends"):
        CustomAsset("X", "USD", close=CLOSE, dividends=cash.to_timestamp(how="end") if dated else cash)


def test_return_tolerance_is_symmetric() -> None:
    CustomAsset("FUND", "USD", ror=RETURNS + [0, 1.09e-7, 0], adj_close=ADJUSTED)
    with pytest.raises(ValueError, match="2025-02"):
        CustomAsset("FUND", "USD", ror=RETURNS + [0, 1.11e-7, 0], adj_close=ADJUSTED)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("ror", RETURNS.iloc[::-1]),
        ("ror", RETURNS.iloc[[0, 2]]),
        ("ror", RETURNS.iloc[[0, 0, 2]]),
        ("ror", RETURNS * np.nan),
        ("ror", RETURNS - 1),
        ("ror", RETURNS - 2),
        ("ror", RETURNS.iloc[:0]),
        ("ror", RETURNS.astype(str)),
        ("ror", pd.Series([0, 1, 2])),
        ("ror", [0, 1, 2]),
        ("adj_close", ADJUSTED * 0),
        ("adj_close", ADJUSTED.iloc[1:]),
        ("close", -CLOSE),
        ("dividends", -CASH),
        ("dividends", CASH.iloc[2:]),
        ("dividends", events([1], "2025-04-10")),
        ("splits", events([0], "2025-01-15")),
        ("splits", events([2], "2024-12-01")),
        ("splits", events([np.inf], "2025-01-15")),
        ("splits", events([2, 3], "2025-01-15", "2025-01-15")),
    ],
)
def test_invalid_history_identifies_field(field: str, bad: object) -> None:
    inputs = {"close": CLOSE, "ror": RETURNS, "dividends": CASH}
    inputs[field] = bad
    with pytest.raises((ValueError, TypeError), match=field):
        CustomAsset("X", "USD", **inputs)


def test_monthly_payment_in_split_month_is_ambiguous() -> None:
    with pytest.raises(ValueError, match="dividends"):
        CustomAsset("X", "USD", close=CLOSE, dividends=CASH, splits=events([2], "2025-01-15"))


@pytest.mark.parametrize("field", ["symbol", "currency"])
def test_metadata_cannot_be_blank(field: str) -> None:
    metadata = {"symbol": "X", "currency": "USD"}
    metadata[field] = " "
    with pytest.raises(ValueError, match=field):
        CustomAsset(**metadata, ror=RETURNS)


def test_local_portfolio_without_network() -> None:
    fund = CustomAsset(
        "FUND",
        "USD",
        name="Fund",
        ror=pd.Series([0.02, -0.01, 0, 0.015], MONTHS),
        dividends=events([0.50], "2025-02-14"),
    )
    pf = ok.Portfolio([fund], inflation=False)
    np.testing.assert_allclose(pf.ror, [0.02, -0.01, 0, 0.015], atol=1e-12)
    np.testing.assert_allclose(fund.adj_close, [100, 102, 100.98, 100.98, 102.4947])
    assert pf.names["FUND"] == "Fund"
    assert pf.assets_first_dates["FUND"] == pd.Timestamp("2024-12-01")
    with pytest.raises(ValueError, match="close"):
        _ = pf.dividends


def test_unknown_dividends_in_portfolio_are_not_zero() -> None:
    x = CustomAsset("X", "USD", close=CLOSE, dividends=CASH)
    y = CustomAsset("Y", "USD", ror=RETURNS)
    with pytest.raises(ValueError, match="Y.*dividends"):
        _ = ok.Portfolio([x, y], inflation=False).dividends


@pytest.mark.parametrize("consumer", [ok.AssetList, ok.Portfolio, ok.EfficientFrontier, ok.EfficientFrontierSingle])
def test_three_common_months_are_sufficient(consumer: type) -> None:
    x = CustomAsset("X", "USD", ror=RETURNS)
    y = CustomAsset("Y", "USD", ror=RETURNS * 2)
    result = consumer([x, y], inflation=False)
    pd.testing.assert_index_equal(result.assets_ror.index, RETURNS.index)
    np.testing.assert_allclose(result.assets_ror["X"], RETURNS)


@pytest.mark.parametrize("consumer", [ok.AssetList, ok.Portfolio, ok.EfficientFrontier, ok.EfficientFrontierSingle])
def test_common_window_requires_three_months(consumer: type) -> None:
    x = CustomAsset("X", "USD", ror=RETURNS)
    y = CustomAsset("Y", "USD", ror=RETURNS.shift(1, freq="M"))
    with pytest.raises(ShortPeriodLengthError):
        consumer([x, y], inflation=False)


@pytest.mark.parametrize("other", ["X", "same", "copy"])
def test_custom_collision_before_api_lookup(other: str) -> None:
    x = CustomAsset("X", "USD", ror=RETURNS)
    second = {"X": "X", "same": x, "copy": CustomAsset("X", "USD", ror=RETURNS)}[other]
    with pytest.raises(ValueError, match="X"):
        ok.AssetList([x, second], inflation=False)


@pytest.mark.parametrize("consumer", [ok.AssetList, ok.Portfolio, ok.EfficientFrontier, ok.EfficientFrontierSingle])
def test_mixed_history_matches_api_fixture(consumer: type, monkeypatch: pytest.MonkeyPatch) -> None:
    months = pd.period_range("2020-01", periods=24, freq="M")
    a = pd.Series([0.02, -0.01, 0.03, -0.02] * 6, months, name="A.US")
    b = pd.Series([0.01, 0.02, -0.01, 0.01] * 6, months, name="B.US")
    fixtures = {"USD.FX": FakeCurrencyAsset("USD.FX"), "A.US": FakeAsset("A.US", a), "B.US": FakeAsset("B.US", b)}

    def lookup(symbol: str, **kwargs: object) -> object:
        return fixtures[symbol]

    monkeypatch.setattr(ok.asset, "Asset", lookup)
    baseline = consumer(["A.US", "B.US"], inflation=False)
    mixed = consumer([CustomAsset("LOCAL", "USD", ror=a), "B.US"], inflation=False)
    pd.testing.assert_frame_equal(mixed.assets_ror.rename(columns={"LOCAL": "A.US"}), baseline.assets_ror)
    if consumer is ok.Portfolio:
        np.testing.assert_allclose(mixed.ror, baseline.ror)
    elif consumer is not ok.AssetList:
        np.testing.assert_allclose(mixed.gmv_monthly_weights, baseline.gmv_monthly_weights)


def test_split_after_last_dated_price_is_out_of_range() -> None:
    close = events([100, 98, 107.8, 107.8], "2024-12-31", "2025-01-31", "2025-02-28", "2025-03-10")
    with pytest.raises(ValueError, match="splits"):
        CustomAsset("X", "USD", close=close, dividends=CASH, splits=events([2], "2025-03-12"))


def test_dated_price_before_split_retains_its_actual_share_basis() -> None:
    close = events([100, 100, 50, 50], "2024-12-31", "2025-01-29", "2025-02-28", "2025-03-31")
    fund = CustomAsset("X", "USD", close=close, dividends=CASH * 0, splits=events([2], "2025-01-30"))
    np.testing.assert_allclose(fund.ror, 0)


def test_known_portfolio_dividends_with_splits() -> None:
    stock = CustomAsset(
        "X",
        "USD",
        close=pd.Series([100, 48, 48, 48], MONTHS),
        dividends=events([2, 1], "2025-01-10", "2025-01-20"),
        splits=events([2], "2025-01-15"),
    )
    pf = ok.Portfolio([stock], inflation=False)
    np.testing.assert_allclose(pf.assets_close_monthly["X"], [48, 48, 48])
    np.testing.assert_allclose(pf.dividends, [40, 0, 0])


def test_redundant_histories_must_agree_pairwise() -> None:
    with pytest.raises(ValueError, match="adj_close.*close"):
        CustomAsset(
            "X",
            "USD",
            ror=RETURNS,
            adj_close=ADJUSTED * [1, 1 + 8e-9, 1 + 8e-9, 1 + 8e-9],
            close=CLOSE,
            dividends=CASH - [0, 8e-7, 0, 0],
        )


def test_dividends_precede_monthly_rebalancing() -> None:
    stock = CustomAsset("X", "USD", close=pd.Series([100, 108, 108, 108], MONTHS), dividends=CASH)
    cash = CustomAsset("Y", "USD", close=pd.Series(100, MONTHS), dividends=CASH * 0)
    pf = ok.Portfolio([stock, cash], inflation=False)
    np.testing.assert_allclose(pf.dividends, [10, 0, 0])


@pytest.mark.parametrize(
    ("symbol", "currency", "other", "inflation"),
    [
        ("USD.INFL", "USD", None, True),
        ("USD.FX", "USD", "B.US", False),
        ("EURUSD.FX", "EUR", None, False),
        ("A.US", "USD", " A.US ", False),
    ],
)
def test_reference_symbol_collision(symbol: str, currency: str, other: str | None, inflation: bool) -> None:
    fund = CustomAsset(symbol, currency, ror=RETURNS)
    with pytest.raises(ValueError, match=symbol):
        ok.AssetList([fund, other] if other else [fund], inflation=inflation)


def test_neutral_split_does_not_make_cash_ambiguous() -> None:
    fund = CustomAsset("X", "USD", close=CLOSE, dividends=CASH, splits=events([1], "2025-01-15"))
    np.testing.assert_allclose(fund.ror, RETURNS)


def test_zero_baseline_allowed_for_dated_payments() -> None:
    dated = CASH.to_timestamp(how="end")
    fund = CustomAsset("X", "USD", close=CLOSE, dividends=dated)
    np.testing.assert_allclose(fund.ror, RETURNS)


def test_original_payments_preserved_across_splits() -> None:
    payouts = events([2, 1], "2025-01-10", "2025-01-20")
    fund = CustomAsset("X", "USD", close=CLOSE, dividends=payouts, splits=events([2], "2025-01-15"))
    pd.testing.assert_series_equal(fund.dividend_events, payouts)


def test_mixed_cash_includes_both_assets(monkeypatch: pytest.MonkeyPatch) -> None:
    stock = CustomAsset("X", "USD", close=CLOSE, dividends=CASH)
    api = FakeAsset("B.US", RETURNS.rename("B.US") * 0)
    api.dividends = pd.Series([1.0, 0, 0], index=RETURNS.index)
    fixtures = {"USD.FX": FakeCurrencyAsset("USD.FX"), "B.US": api}

    def lookup(symbol: str, **kwargs: object) -> object:
        return fixtures[symbol]

    monkeypatch.setattr(ok.asset, "Asset", lookup)
    pf = ok.Portfolio([stock, "B.US"], inflation=False)
    np.testing.assert_allclose(pf.dividends, [15, 0, 0], atol=1e-12)
