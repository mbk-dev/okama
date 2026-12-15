import pytest  # noqa: I001
import pandas as pd

import okama as ok
from tests.asset_list.conftest import _FakeAsset, _FakeCurrencyAsset


@pytest.fixture()
def _inflation_env(mocker):
    """
    Prepare a single-asset environment with deterministic monthly inflation.

    Asset A.US has constant monthly return r_a. Inflation is constant monthly r_i.
    We patch ListMaker assets and macro.Inflation to be deterministic and offline.
    """
    idx = pd.period_range("2020-01", periods=24, freq="M")
    r_a = 0.01  # 1% per month asset
    r_i = 0.002  # 0.2% per month inflation

    asset_ror = pd.Series(r_a, index=idx, name="A.US")
    infl_monthly = pd.Series(r_i, index=idx.to_timestamp(how="end"), name="USD.INFL")

    # Patch assets
    fake_assets = {"A.US": _FakeAsset("A.US", asset_ror)}
    mocker.patch("okama.common.make_asset_list.ListMaker._get_asset_obj_dict", return_value=fake_assets)
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=_FakeCurrencyAsset)

    # Patch Inflation so that AssetList(inflation=True) picks our values
    class _FakeInflation:
        def __init__(self, symbol: str, first_date=None, last_date=None):
            self.symbol = symbol
            # first/last dates are taken from the monthly series index
            self.first_date = infl_monthly.index[0].to_period("M").to_timestamp(how="start")
            self.last_date = infl_monthly.index[-1].to_period("M").to_timestamp(how="start")
            # ListMaker expects PeriodIndex in _add_inflation path
            self.values_monthly = infl_monthly.to_period("M")

    mocker.patch("okama.common.make_asset_list.macro.Inflation", side_effect=_FakeInflation)

    return {
        "index": idx,
        "asset_ror": asset_ror,
        "infl_periodic": infl_monthly.to_period("M"),
        "r_a": r_a,
        "r_i": r_i,
    }


def test_inflation_basic_pipeline_and_properties(_inflation_env):
    al = ok.AssetList(["A.US"], ccy="USD", inflation=True)

    # Inflation attributes should exist and align with our patched series
    assert hasattr(al, "inflation")
    assert hasattr(al, "inflation_ts")
    assert isinstance(al.inflation_ts, pd.Series)
    # Index should be PeriodIndex with monthly frequency and match assets_ror index (inner join applied)
    assert isinstance(al.inflation_ts.index, pd.PeriodIndex)
    assert list(al.inflation_ts.index) == list(al.assets_ror.index)

    # Name of inflation series should be the inflation symbol
    assert isinstance(al.inflation, str) and al.inflation.endswith(".INFL")
    assert al.inflation_ts.name == al.inflation

    # Mean annualized inflation from monthly 0.2% should be close to 12 * 0.002 for small rates
    # (Exact CAGR is tested below; here only sanity check for arithmetic mean annualization in tests)
    mean_annual = float(al.inflation_ts.values.mean() * 12)
    assert pytest.approx(mean_annual, rel=1e-12) == 0.002 * 12


@pytest.mark.parametrize(
    "compute_metric",
    [
        "real_mean_return",  # property: annualized arithmetic mean adjusted by arithmetic mean inflation
        "real_cagr",  # method: get_cagr(real=True) full period
    ],
)
def test_real_metrics_with_inflation_parametrized(_inflation_env, compute_metric):
    al = ok.AssetList(["A.US"], ccy="USD", inflation=True)

    # Helper to compute expected real mean return using arithmetic means (as in tests elsewhere)
    def expected_real_mean_return():
        # Asset annualized arithmetic mean from AssetList
        mean_asset_annual = float(al.mean_return["A.US"])  # already annualized in implementation
        # Inflation annualized arithmetic mean (monthly -> annual by *12)
        infl_mean_annual = float(al.inflation_ts.values.mean() * 12)
        return (1.0 + mean_asset_annual) / (1.0 + infl_mean_annual) - 1.0

    # Helper to compute expected real CAGR over the full period
    def expected_real_cagr_full():
        ror = al.assets_ror["A.US"]
        n = len(ror)
        wi_last = float((1.0 + ror).prod())
        # Annualize to 12 months per year
        cagr_asset = wi_last ** (12.0 / n) - 1.0

        infl = al.inflation_ts
        wi_infl_last = float((1.0 + infl).prod())
        cagr_infl = wi_infl_last ** (12.0 / n) - 1.0
        return (1.0 + cagr_asset) / (1.0 + cagr_infl) - 1.0

    if compute_metric == "real_mean_return":
        got = float(al.real_mean_return["A.US"])  # property should exist for inflation=True case
        exp = expected_real_mean_return()
        assert pytest.approx(got, rel=1e-12) == exp

    elif compute_metric == "real_cagr":
        # full-period real CAGR is the last row of the expanding series
        got = float(al.get_cagr(real=True)["A.US"].iloc[-1])
        exp = expected_real_cagr_full()
        assert pytest.approx(got, rel=1e-12) == exp

    else:
        raise AssertionError("Unknown metric param")


def _patch_constant_inflation_env(mocker, r_a: float, r_i: float, months: int = 24) -> pd.PeriodIndex:
    """Patch ListMaker assets and macro.Inflation with constant monthly rates (offline).

    Single asset A.US has constant monthly return r_a; inflation is constant monthly r_i.
    Returns the monthly PeriodIndex of the environment.
    """
    idx = pd.period_range("2020-01", periods=months, freq="M")
    asset_ror = pd.Series(r_a, index=idx, name="A.US")
    infl_monthly = pd.Series(r_i, index=idx.to_timestamp(how="end"), name="USD.INFL")

    fake_assets = {"A.US": _FakeAsset("A.US", asset_ror)}
    mocker.patch("okama.common.make_asset_list.ListMaker._get_asset_obj_dict", return_value=fake_assets)
    mocker.patch("okama.common.make_asset_list.asset.Asset", side_effect=_FakeCurrencyAsset)

    class _FakeInflation:
        def __init__(self, symbol: str, first_date=None, last_date=None):
            self.symbol = symbol
            self.first_date = infl_monthly.index[0].to_period("M").to_timestamp(how="start")
            self.last_date = infl_monthly.index[-1].to_period("M").to_timestamp(how="start")
            self.values_monthly = infl_monthly.to_period("M")

    mocker.patch("okama.common.make_asset_list.macro.Inflation", side_effect=_FakeInflation)
    return idx


def test_real_drawdowns_reveal_losses_hidden_by_nominal_growth(mocker):
    """real_drawdowns must show inflation-adjusted losses absent in nominal drawdowns (issue #51).

    The asset price grows +0.1% per month while inflation is +0.5% per month:
    nominal drawdowns stay at zero, but the inflation-adjusted wealth index declines
    by the constant real rate from the first month onward.
    """
    r_a, r_i = 0.001, 0.005
    idx = _patch_constant_inflation_env(mocker, r_a=r_a, r_i=r_i)
    al = ok.AssetList(["A.US"], ccy="USD", inflation=True)

    dd_nominal = al.drawdowns
    dd_real = al.real_drawdowns

    assert (dd_nominal["A.US"] == 0).all()  # rising price: no nominal drawdown
    assert isinstance(dd_real, pd.DataFrame)
    assert list(dd_real.columns) == ["A.US"]
    real_rate = (1.0 + r_a) / (1.0 + r_i) - 1.0
    expected = pd.Series([(1.0 + real_rate) ** (k + 1) - 1.0 for k in range(len(idx))], index=idx, name="A.US")
    pd.testing.assert_series_equal(dd_real["A.US"], expected)


def test_real_drawdowns_require_inflation_data(list_basic_patches):
    al = ok.AssetList(["A.US", "B.US"], ccy="USD", inflation=False)
    with pytest.raises(ValueError, match="Real Return is not defined"):
        _ = al.real_drawdowns


@pytest.fixture
def shortened_inflation_env(synthetic_env, mocker):
    inflation = pd.Series(0.002, index=synthetic_env["index"][:-2], name="USD.INFL")

    class ShortInflation:
        def __init__(self, symbol: str, first_date=None, last_date=None):
            self.first_date = inflation.index[0].to_timestamp()
            self.last_date = inflation.index[-1].to_timestamp()
            self.values_monthly = inflation

    mocker.patch("okama.common.make_asset_list.macro.Inflation", side_effect=ShortInflation)


def test_explicit_last_date_warns_when_inflation_clips_history(shortened_inflation_env):
    with pytest.warns(UserWarning, match="2021-12.*USD.INFL.*2021-10.*inflation=False"):
        al = ok.AssetList(["A.US"], last_date="2021-12", inflation=True)
    assert al.last_date == pd.Timestamp("2021-10-01")
    assert al.get_cagr().index[-1] == pd.Period("2021-10", freq="M")


def test_disabling_inflation_keeps_requested_last_month(shortened_inflation_env, synthetic_env):
    al = ok.AssetList(["A.US"], last_date="2021-12", inflation=False)
    assert al.last_date == pd.Timestamp("2021-12-01")
    result = al.get_cagr()
    assert result.index[-1] == pd.Period("2021-12", freq="M")
    assert list(result.columns) == ["A.US"]
    expected = (1 + synthetic_env["series"]["A.US"]).prod() ** 0.5 - 1
    assert result["A.US"].iloc[-1] == pytest.approx(expected)
