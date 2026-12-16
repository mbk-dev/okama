import numpy as np
import pandas as pd
import pytest
from pytest_mock import MockerFixture

import okama as ok
from tests.asset_list.conftest import _FakeAsset, _FakeCurrencyAsset


def test_init_uses_mocked_assets(list_basic_patches):
    dm = list_basic_patches["defaults"]
    al = ok.AssetList(["A.US", "B.US"], ccy="USD", inflation=False)

    # Symbols/tickers
    assert al.symbols == ["A.US", "B.US"]
    assert al.tickers == ["A", "B"]

    # Dates come from mocked series intersection
    assert al.first_date == dm.first_ts
    assert al.last_date == dm.last_ts

    # assets_ror built from our series
    ror = al.assets_ror
    assert list(ror.columns) == ["A.US", "B.US"]
    assert list(ror.index) == list(dm.ror_index)
    assert pytest.approx(float(ror.loc["2020-01", "A.US"])) == 0.01
    assert pytest.approx(float(ror.loc["2020-03", "B.US"])) == 0.02


def test_make_ror_called_with_base_currency(list_basic_patches, mocker):
    # spy on _make_ror to ensure it is invoked for each asset with base currency ticker "USD"
    spy_make_ror = mocker.spy(ok.common.make_asset_list.ListMaker, "_make_ror")

    al = ok.AssetList(["A.US", "B.US"], ccy="USD", inflation=False)
    assert len(spy_make_ror.call_args_list) == 2

    # Each call: args are (self, list_asset, base_currency_name)
    for c in spy_make_ror.call_args_list:
        args = c.args if hasattr(c, "args") else c[0]
        assert args[2] == "USD"
        assert hasattr(args[1], "symbol")  # our FakeAsset

    # also verify that computed DataFrame matches expectations
    assert list(al.assets_ror.columns) == ["A.US", "B.US"]


def test_basic_properties_and_assets_ror(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    assert al.symbols == ["IDX.US", "A.US", "B.US"]
    assert al.tickers == ["IDX", "A", "B"]

    ror = al.assets_ror
    assert isinstance(ror, pd.DataFrame)
    assert list(ror.columns) == ["IDX.US", "A.US", "B.US"]
    assert len(ror.index) == 24


def test_risk_and_rolling_risk_annual(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    # risk_annual is an annualized risk expanding time series for each asset.
    risk_annual = al.risk_annual
    assert isinstance(risk_annual, pd.DataFrame)
    assert list(risk_annual.columns) == ["IDX.US", "A.US", "B.US"]
    # values should be finite and non-negative in the last row
    last = risk_annual.iloc[-1]
    for col in risk_annual.columns:
        v = float(last[col])
        assert np.isfinite(v) and v >= 0.0

    # rolling risk 12 months should have 24-12+1 rows and no NaNs (dropna in implementation)
    rr = al.get_rolling_risk_annual(window=12)
    assert isinstance(rr, pd.DataFrame)
    assert rr.shape[0] == 24 - 12 + 1
    assert rr.notna().all(axis=None)


def test_semideviation_and_mean_returns(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    sd_m = al.semideviation_monthly
    sd_a = al.semideviation_annual
    mean_r = al.mean_return
    assert isinstance(sd_m, pd.Series) and isinstance(sd_a, pd.Series)
    assert isinstance(mean_r, pd.Series)
    assert all(x in sd_m.index for x in ["IDX.US", "A.US", "B.US"])  # columns become index
    assert all(~np.isnan(sd_a.values))


def test_var_cvar_drawdowns_recovery_periods(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    var = al.get_var_historic()
    cvar = al.get_cvar_historic()
    dd = al.drawdowns
    rec = al.recovery_periods
    assert isinstance(var, pd.Series) and isinstance(cvar, pd.Series)
    assert isinstance(dd, pd.DataFrame) and isinstance(rec, pd.Series)
    assert all(x in var.index for x in ["IDX.US", "A.US", "B.US"])  # columns become index


def test_assets_close_monthly_returns_close_prices_in_base_currency(synthetic_env):
    """assets_close_monthly must expose monthly close prices for each asset (issue #44)."""
    al = ok.AssetList(["A.US", "B.US"], ccy="USD", inflation=False)
    cm = al.assets_close_monthly
    assert isinstance(cm, pd.DataFrame)
    assert list(cm.columns) == ["A.US", "B.US"]
    # FakeAsset close prices are 100 * cumprod(1 + ror); currencies match, no conversion
    expected_a = 100.0 * (1.0 + synthetic_env["series"]["A.US"]).cumprod()
    assert np.allclose(cm["A.US"].values, expected_a.values)


def test_price_drawdowns_follow_close_prices_not_total_returns(synthetic_env):
    """price_drawdowns must be computed from close prices, not from total returns (issue #44)."""
    al = ok.AssetList(["A.US", "B.US"], ccy="USD", inflation=False)
    n = len(al.assets_ror)
    idx = al.assets_ror.index
    # Replace A.US close prices: rise for 12 months, then fall to 100 and stay flat.
    prices = pd.Series([100.0 + k for k in range(12)] + [100.0] * (n - 12), index=idx, name="A.US")
    al.asset_obj_dict["A.US"].close_monthly = prices

    dd = al.price_drawdowns

    assert isinstance(dd, pd.DataFrame)
    # Same months as the total-return drawdowns: price drawdowns are computed from price levels
    assert dd.index.equals(al.drawdowns.index)
    peaks = prices.cummax()
    expected = (prices - peaks) / peaks
    pd.testing.assert_series_equal(dd["A.US"], expected)
    assert dd["A.US"].min() == pytest.approx((100.0 - 111.0) / 111.0)
    # Total-return drawdowns are different: they include reinvested dividends
    assert not np.allclose(dd["A.US"].values, al.drawdowns["A.US"].values)


def test_recovery_periods_unrecovered_when_last_date_is_not_month_start(mocker):
    """`recovery_periods` must return NA for an unrecovered drawdown at the last
    period regardless of whether `self.last_date` is a month-start timestamp."""
    from tests.asset_list.conftest import _FakeAsset, _FakeCurrencyAsset

    idx = pd.period_range("2020-01", periods=6, freq="M")
    # Monotonically declining asset: drawdown deepens every month, never recovers.
    ror = pd.Series([-0.05] * 6, index=idx, name="DROP.US")

    fake_assets = {"DROP.US": _FakeAsset("DROP.US", ror, currency="USD")}
    mocker.patch("okama.common.make_asset_list.ListMaker._get_asset_obj_dict", return_value=fake_assets)
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=_FakeCurrencyAsset)

    al = ok.AssetList(["DROP.US"], ccy="USD", inflation=False)
    # Simulate a code path where last_date is not aligned with Period start-of-month
    # (e.g., user-supplied mid-month last_date that survives downstream).
    al.last_date = al.last_date + pd.Timedelta(days=14)

    rec = al.recovery_periods
    assert pd.isna(rec["DROP.US"]), f"Expected NA for unrecovered drawdown at last period, got {rec['DROP.US']!r}"


def test_cagr_and_cumulative_returns(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    cagr = al.get_cagr()
    cum = al.get_cumulative_return()
    assert isinstance(cagr, pd.DataFrame) and isinstance(cum, pd.DataFrame)
    # get_cagr and get_cumulative_return are expanding: history of values per asset
    assert all(x in cagr.columns for x in ["IDX.US", "A.US", "B.US"])
    assert all(x in cum.columns for x in ["IDX.US", "A.US", "B.US"])
    assert cagr.shape[0] == al.assets_ror.shape[0]
    assert cum.shape[0] == al.assets_ror.shape[0]
    # CAGR is undefined for periods < 1 year — first 11 rows are NaN
    assert cagr.iloc[:11].isna().all().all()
    assert cagr.iloc[11:].notna().all().all()


def test_tracking_and_index_metrics(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    td = al.tracking_difference()
    te = al.tracking_error()
    beta = al.index_beta()
    corr = al.index_corr()
    assert isinstance(td, pd.DataFrame) and isinstance(te, pd.DataFrame)
    assert isinstance(beta, pd.DataFrame) and isinstance(corr, pd.DataFrame)


def test_distribution_properties_with_24m_normal_series(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    skew = al.skewness
    kurt = al.kurtosis
    rs = al.kurtosis_rolling(window=12)
    # Normality tests
    jb_test = al.jarque_bera
    ks_test = al.kstest(distr="norm")
    assert isinstance(skew, pd.DataFrame) and isinstance(kurt, pd.DataFrame)
    assert isinstance(jb_test, pd.DataFrame)
    assert isinstance(rs, pd.DataFrame)
    assert isinstance(ks_test, pd.DataFrame)
    # p-value (< 0.05) indicates that null hypothesis (H0) is rejected and the time series is not normally distributed
    assert (jb_test.loc["p-value", :] > 0.05).all()
    assert (ks_test.loc["p-value", :] > 0.05).all()


def test_sharpe_and_sortino(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    sh = al.get_sharpe_ratio()
    so = al.get_sortino_ratio()
    assert isinstance(sh, pd.Series) and isinstance(so, pd.Series)


def test_wealth_indexes_and_risk_monthly(synthetic_env2):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    ror = al.assets_ror
    wi = al.wealth_indexes
    # wealth index has an initial 1000 line
    assert wi.shape[0] == ror.shape[0] + 1
    assert pytest.approx(float(wi.iloc[0, 0])) == 1000.0
    expected_last = (1.0 + ror).cumprod().iloc[-1] * 1000.0
    for c in ror.columns:
        assert pytest.approx(float(wi.iloc[-1][c]), rel=1e-10) == float(expected_last[c])

    rm = al.risk_monthly
    assert isinstance(rm, pd.DataFrame)
    assert rm.shape[0] == ror.shape[0] - 1
    for c in ror.columns:
        assert pytest.approx(float(rm.iloc[-1][c]), rel=1e-10) == float(ror[c].std())


def test_annual_return_ts_last_year_matches_product(synthetic_env2):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    art = al.annual_return_ts
    assert isinstance(art, pd.DataFrame)
    assert list(art.columns) == ["IDX.US", "A.US", "B.US"]
    ror = al.assets_ror
    last_year = ror.index[-1].year
    by_last = (1.0 + ror[ror.index.year == last_year]).prod() - 1.0
    for c in ror.columns:
        assert pytest.approx(float(art.iloc[-1][c]), rel=1e-12) == float(by_last[c])


def test_repr_contains_fields(synthetic_env2):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    rep = repr(al)
    assert "assets" in rep and "currency" in rep and "period_length" in rep
    assert al.first_date.strftime("%Y-%m") in rep
    assert al.last_date.strftime("%Y-%m") in rep


@pytest.mark.parametrize("symbols", [["IDX.US"], ["A.US", "IDX.US"], ["IDX.US", "A.US"]])
def test_describe_identifies_unusable_returns(synthetic_env2: dict, symbols: list[str]) -> None:
    assets = synthetic_env2["m_get_dict"].return_value
    synthetic_env2["m_get_dict"].return_value = {symbol: assets[symbol] for symbol in symbols}
    al = ok.AssetList(symbols, ccy="USD", inflation=False)
    invalid = symbols[-1]
    al.assets_ror[invalid] = np.nan
    al.assets_ror.loc[al.assets_ror.index[:2], invalid] = [np.inf, -1.0]

    with pytest.raises(ok.NonFiniteReturnError) as exc:
        al.describe()
    assert str(exc.value) == f"Non-finite returns for {invalid}"


def test_describe_accepts_finite_full_loss(synthetic_env2: dict) -> None:
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    al.assets_ror.loc[al.assets_ror.index[-1], "IDX.US"] = -1.0

    result = al.describe()

    assert result.loc[result["property"] == "Max drawdowns", "IDX.US"].item() == -1.0


def test_describe_basic_with_zero_dividends(synthetic_env2, mocker):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    zero_df = pd.DataFrame(0.0, index=al.assets_ror.index, columns=al.symbols)
    mocker.patch("okama.common.make_asset_list.ListMaker._get_assets_dividends", return_value=zero_df)

    desc = al.describe()
    props = set(desc["property"].values)
    assert {
        "Compound return",
        "CAGR",
        "Annualized mean return",
        "Dividend yield",
        "Risk",
        "CVAR",
        "Max drawdowns",
        "Max drawdowns dates",
        "Inception date",
        "Last asset date",
        "Common last data date",
    }.issubset(props)
    risk_row = desc.loc[desc["property"] == "Risk"].iloc[0]
    for c in al.symbols:
        assert pytest.approx(float(risk_row[c]), rel=1e-10) == float(al.risk_annual.iloc[-1][c])
    mr_row = desc.loc[desc["property"] == "Annualized mean return"].iloc[0]
    for c in al.symbols:
        assert pytest.approx(float(mr_row[c]), rel=1e-10) == float(al.mean_return[c])
    dy_row = desc.loc[desc["property"] == "Dividend yield"].iloc[0]
    for c in al.symbols:
        assert float(dy_row[c]) == 0.0


def test_describe_local_names_header(synthetic_env):
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    al.local_names = {"IDX.US": "Индекс", "A.US": "Актив"}
    df = al.describe(tickers="local_names")
    assert "Индекс" in df.columns and "Актив" in df.columns
    # legacy bool still works
    df_names = al.describe(tickers=False)
    assert al.names["IDX.US"] in df_names.columns
    df_tickers = al.describe(tickers=True)
    assert "IDX.US" in df_tickers.columns


def test_real_mean_return_with_mocked_inflation(mocker):
    # Asset with 1%/month; inflation 0.2%/month
    idx = pd.period_range("2020-01", periods=24, freq="M")
    asset_ror = pd.Series(0.01, index=idx, name="A.US")
    infl_monthly = pd.Series(0.002, index=idx.to_timestamp(how="end"), name="USD.INFL")

    class _AssetInfl(_FakeAsset):
        pass

    fake_assets = {"A.US": _AssetInfl("A.US", asset_ror)}
    mocker.patch("okama.common.make_asset_list.ListMaker._get_asset_obj_dict", return_value=fake_assets)
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=_FakeCurrencyAsset)

    class _FakeInflation:
        def __init__(self, symbol: str, first_date=None, last_date=None):
            self.symbol = symbol
            self.first_date = infl_monthly.index[0].to_period("M").to_timestamp(how="start")
            self.last_date = infl_monthly.index[-1].to_period("M").to_timestamp(how="start")
            # Use PeriodIndex to align in _add_inflation (concat inner)
            self.values_monthly = infl_monthly.to_period("M")

    mocker.patch("okama.common.make_asset_list.macro.Inflation", side_effect=_FakeInflation)

    al = ok.AssetList(["A.US"], ccy="USD", inflation=True)
    # real_mean_return = (1+mean_ret)/(1+infl_mean) - 1, where means are annualized arithmetic
    mr = float(al.mean_return["A.US"])  # ~0.12
    infl_mean_annual = float(al.inflation_ts.values.mean() * 12)
    expected = (1.0 + mr) / (1.0 + infl_mean_annual) - 1.0
    assert pytest.approx(float(al.real_mean_return["A.US"])) == expected


def test_dividends_and_yield_pipeline(mocker):
    # price=100 monthly, dividends=1 per month -> LTM yield 12/100=0.12
    idx = pd.period_range("2020-01", periods=24, freq="M")
    ror = pd.Series(0.0, index=idx, name="D.US")

    class _AssetWithDiv(_FakeAsset):
        def __init__(self, symbol: str, ror: pd.Series, currency: str = "USD", name: str | None = None):
            # Do NOT call super().__init__ because the base class assigns to
            # `self.close_monthly`, which would conflict with the read-only
            # property defined below. Here we only set the minimal attributes
            # required by ListMaker/AssetList logic in tests.
            self.symbol = symbol
            self.ticker = symbol.split(".")[0]
            self.name = name or f"{self.ticker} name"
            self.currency = currency
            self.ror = ror
            self.first_date = ror.index[0].to_timestamp(how="start")
            self.last_date = ror.index[-1].to_timestamp(how="start")

        @property
        def dividends(self):
            return pd.Series(1.0, index=idx, name=self.symbol)

        @property
        def close_monthly(self):
            # Return monthly closing prices indexed by PeriodIndex (as expected by _assets_dividend_yield)
            return pd.Series(100.0, index=idx, name=self.symbol)

    fake_assets = {"D.US": _AssetWithDiv("D.US", ror)}
    mocker.patch("okama.common.make_asset_list.ListMaker._get_asset_obj_dict", return_value=fake_assets)
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=_FakeCurrencyAsset)

    al = ok.AssetList(["D.US"], ccy="USD", inflation=False)
    dy = al.dividend_yield
    da = al.dividends_annual
    dya = al.dividend_yield_annual

    assert isinstance(dy, pd.DataFrame) and "D.US" in dy.columns
    assert isinstance(da, pd.DataFrame) and "D.US" in da.columns
    assert isinstance(dya, pd.DataFrame) and "D.US" in dya.columns

    assert pytest.approx(float(dy["D.US"].iloc[-1]), rel=1e-9) == 0.12
    assert pytest.approx(float(da["D.US"].iloc[-1]), rel=1e-9) == 12.0
    assert pytest.approx(float(dya["D.US"].iloc[-1]), rel=1e-9) == 0.12

    dpy = al.dividend_paying_years
    dgy = al.dividend_growing_years
    assert isinstance(dpy, pd.DataFrame) and isinstance(dgy, pd.DataFrame)
    assert dgy["D.US"].fillna(0).max() == 0
    assert dpy["D.US"].iloc[-1] >= 1

    gmr = al.get_dividend_mean_growth_rate(period=2)
    dmy = al.get_dividend_mean_yield(period=2)
    assert pytest.approx(float(gmr.iloc[0]), abs=1e-12) == 0.0
    assert pytest.approx(float(dmy.iloc[0]), rel=1e-9) == 0.12


def test_tracking_difference_annualized_and_annual(synthetic_env2):
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    tda = al.tracking_difference_annualized()
    tdan = al.tracking_difference_annual
    assert isinstance(tda, pd.DataFrame)
    assert isinstance(tdan, pd.DataFrame)
    assert list(tda.columns) == ["A.US", "B.US"]
    assert list(tdan.columns) == ["A.US", "B.US"]
    # Annualized expanding series may have fewer rows due to GIPS 12m requirement
    assert 1 <= tda.shape[0] <= al.assets_ror.shape[0]
    assert tdan.shape[0] >= 1


def test_tracking_error_is_centered_sample_std(synthetic_env):
    """Tracking error is the centered sample std (ddof=1) of return differences, annualized."""
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    te = al.tracking_error()
    assert isinstance(te, pd.DataFrame)
    assert list(te.columns) == ["A.US", "B.US"]
    d = al.assets_ror["A.US"] - al.assets_ror["IDX.US"]
    assert te["A.US"].iloc[-1] == pytest.approx(d.std(ddof=1) * np.sqrt(12))
    # The first expanding point is dropped (a single observation has no standard deviation)
    assert len(te) == len(al.assets_ror) - 1


def test_tracking_error_does_not_accept_a_method_argument(synthetic_env):
    """The `method` switch is gone: tracking error has a single definition."""
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    with pytest.raises(TypeError):
        al.tracking_error(method="rms")


def test_tracking_error_rolling(synthetic_env):
    """Rolling tracking error requires a window of at least 12 months."""
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], ccy="USD", inflation=False)
    te = al.tracking_error(rolling_window=12)
    assert isinstance(te, pd.DataFrame)
    assert list(te.columns) == ["A.US", "B.US"]
    assert len(te) > 0
    assert te.notna().all(axis=None)


def test_plot_assets_local_names_labels(synthetic_env, mocker):
    import matplotlib

    matplotlib.use("Agg")
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    # give deterministic local names via the resolver's source
    al.local_names = {"IDX.US": "Индекс", "A.US": "Актив"}
    ax = al.plot_assets(tickers="local_names")
    texts = [t.get_text() for t in ax.texts]
    assert "Индекс" in texts and "Актив" in texts


@pytest.mark.parametrize("window", [None, 12])
def test_index_alpha_annualizes_monthly_intercept(synthetic_env: dict, window: int | None) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    al.assets_ror["A.US"] = 2 * al.assets_ror["IDX.US"] + 0.005
    result = al.index_alpha(rolling_window=window)
    assert result.index.equals(al.assets_ror.index[11:])
    assert list(result) == ["A.US"]
    np.testing.assert_allclose(result["A.US"], 0.06)


@pytest.mark.parametrize("window", [None, 12])
def test_information_ratio_uses_active_sample_deviation(synthetic_env: dict, window: int | None) -> None:
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], inflation=False)
    al.assets_ror["A.US"] = al.assets_ror["IDX.US"] + [0, 0.02] * 12
    al.assets_ror["B.US"] = al.assets_ror["IDX.US"]
    result = al.index_information_ratio(rolling_window=window)
    assert result["B.US"].isna().all()
    assert result["A.US"].iloc[-1] == pytest.approx(np.sqrt(11 if window else 11.5))


def test_asset_dates_retain_full_api_history(mocker: MockerFixture) -> None:
    mocker.patch("okama.asset.Asset._check_namespace")
    mocker.patch(
        "okama.asset.data_queries.QueryData.get_symbol_info",
        return_value={
            "code": "USD",
            "name": "A",
            "country": "US",
            "exchange": "US",
            "currency": "USD",
            "type": "ETF",
            "isin": "",
        },
    )

    def history(symbol: str, first_date: str = "1913", last_date: str = "2100", period: str = "M") -> pd.Series:
        start = "2010-01" if symbol == "USD.FX" else "2019-01"
        return pd.Series(0.01, index=pd.period_range(start, "2022-12", freq="M"), name=symbol)[first_date:last_date]

    get = mocker.patch("okama.asset.data_queries.QueryData.get_ror", side_effect=history)
    al = ok.AssetList(["A.US"], first_date="2020-01", last_date="2021-12", inflation=True)
    assert all(call.kwargs.get("first_date") == "2020-01" for call in get.call_args_list)
    assert al.newest_asset == "A.US"
    requests_after_loading = get.call_count
    assert al.eldest_asset == "USD"
    assert al.assets_first_dates["A.US"] == pd.Timestamp("2019-01")
    assert al.assets_last_dates["A.US"] == pd.Timestamp("2022-12")
    assert len(al.assets_ror) == 24
    assert al.assets_first_dates["USD.INFL"] == pd.Timestamp("2000-01")
    assert get.call_count == requests_after_loading


def test_rolling_alpha_excludes_older_returns(synthetic_env: dict) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    al.assets_ror["A.US"] = al.assets_ror["IDX.US"] + ([0.01] * 12 + [-0.01] * 12)
    result = al.index_alpha(rolling_window=12)
    assert result.iloc[0, 0] == pytest.approx(0.12)
    assert result.iloc[-1, 0] == pytest.approx(-0.12)


def test_index_alpha_undefined_for_constant_benchmark(synthetic_env: dict) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    al.assets_ror["IDX.US"] = 0.0
    assert al.index_alpha()["A.US"].isna().all()


@pytest.mark.parametrize("missing", ["IDX.US", "A.US"])
def test_alpha_uses_paired_returns(synthetic_env: dict, missing: str) -> None:
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], inflation=False)
    benchmark = np.arange(1, 25) / 1000
    al.assets_ror["IDX.US"] = benchmark
    al.assets_ror["A.US"] = 2 * benchmark + 0.005
    al.assets_ror["B.US"] = benchmark - 0.001
    al.assets_ror.loc[al.assets_ror.index[4], missing] = np.nan
    result = al.index_alpha()
    assert np.isnan(result["A.US"].iloc[0])
    np.testing.assert_allclose(result["A.US"].iloc[1:], 0.06)
    if missing == "A.US":
        np.testing.assert_allclose(result["B.US"], -0.012)


@pytest.mark.parametrize("window", [None, 12])
def test_alpha_converts_effective_annual_rate(synthetic_env: dict, window: int | None) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    al.assets_ror["A.US"] = 2 * al.assets_ror["IDX.US"] + 0.005
    np.testing.assert_allclose(al.index_alpha(window, rf_return=1.005**12 - 1), 0.12)
    pd.testing.assert_frame_equal(al.index_alpha(window, rf_return=0), al.index_alpha(window))


@pytest.mark.parametrize("window", [None, 12])
@pytest.mark.parametrize("timestamps", [True, False])
def test_alpha_fits_paired_monthly_excess_returns(synthetic_env: dict, window: int | None, timestamps: bool) -> None:
    al = ok.AssetList(["IDX.US", "A.US", "B.US"], inflation=False)
    data = al.assets_ror
    rf = pd.Series(np.sin(np.arange(len(data))) / 200, index=data.index)
    data["IDX.US"] = np.arange(len(data)) / 1000
    data["A.US"] = rf + 0.003 + 1.5 * (data["IDX.US"] - rf)
    data.iloc[9, 1] = np.nan
    rf = rf.drop(data.index[2])
    rf.iloc[4] = np.nan
    rates = rf[::-1].copy()
    if timestamps:
        rates.index = rates.index.to_timestamp(how="end")
    result = al.index_alpha(window, rf_return=rates)
    assert result.index.equals(data.index[11:])
    assert list(result) == ["A.US", "B.US"]
    excess = data.sub(rf, axis=0)
    for month, row in result.iterrows():
        for symbol in result:
            sample = excess.loc[:month, ["IDX.US", symbol]].tail(window or len(data)).dropna()
            expected = np.nan
            if len(sample) >= 12:
                expected = 12 * np.polyfit(sample["IDX.US"], sample[symbol], 1)[1]
            np.testing.assert_allclose(row[symbol], expected, atol=1e-12)
    assert result.iloc[-1, 0] == pytest.approx(0.036)


@pytest.mark.parametrize("window", [None, 12])
def test_alpha_undefined_for_constant_excess_benchmark(synthetic_env: dict, window: int | None) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    rf = al.assets_ror["IDX.US"].copy()
    assert al.index_alpha(window, rf_return=rf).isna().all().all()


@pytest.mark.parametrize("rate", [True, "0.04", np.inf, np.nan, -1, pd.Series([0.01])])
def test_alpha_rejects_invalid_rate(synthetic_env: dict, rate: object) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    with pytest.raises((TypeError, ValueError), match="rf_return"):
        al.index_alpha(rf_return=rate)


@pytest.mark.parametrize("value", [np.inf, -1.1, "0.01", True, 1j])
def test_alpha_rejects_invalid_monthly_values(synthetic_env: dict, value: object) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    with pytest.raises((TypeError, ValueError), match="rf_return"):
        al.index_alpha(rf_return=pd.Series([value], index=al.assets_ror.index[:1]))


def test_alpha_rejects_duplicate_months(synthetic_env: dict) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    rates = pd.Series([0.01, 0.02], index=pd.to_datetime(["2020-01-01", "2020-01-31"]))
    with pytest.raises(ValueError, match="rf_return"):
        al.index_alpha(rf_return=rates)


@pytest.mark.parametrize("window", [None, 12])
@pytest.mark.parametrize("premium", [0.01, 0.0001])
def test_alpha_ignores_roundoff_in_constant_excess_returns(
    synthetic_env: dict, window: int | None, premium: float
) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    rates = pd.Series(np.sin(np.arange(len(al.assets_ror))) / 200, index=al.assets_ror.index)
    al.assets_ror["IDX.US"] = rates + premium
    assert al.index_alpha(window, rf_return=rates).isna().all().all()


def test_alpha_preserves_small_excess_benchmark_changes(synthetic_env: dict) -> None:
    al = ok.AssetList(["IDX.US", "A.US"], inflation=False)
    rates = pd.Series(0.0, index=al.assets_ror.index)
    al.assets_ror["IDX.US"] = np.arange(len(rates)) * 1e-18
    al.assets_ror["A.US"] = 2 * al.assets_ror["IDX.US"] + 1e-18
    np.testing.assert_allclose(al.index_alpha(rf_return=rates), 12e-18, atol=0)
