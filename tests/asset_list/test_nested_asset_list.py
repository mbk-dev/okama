import pickle
import re
import zlib

import numpy as np
import pandas as pd
import pytest

import okama as ok
from tests.helpers.factories import FakeAsset, FakeCurrencyAsset, make_period_index


@pytest.fixture
def equity_portfolio(monkeypatch: pytest.MonkeyPatch) -> ok.Portfolio:
    """Keep the long equity histories local to these nested asset list cases."""
    index = make_period_index(months=600, start="1976-01")
    assets = {}
    for symbol in ("EQ1.US", "EQ2.US", "EQ3.US", "EQ4.US"):
        rng = np.random.default_rng(zlib.crc32(symbol.encode()))
        returns = pd.Series(rng.normal(0.008, 0.045, size=len(index)), index=index, name=symbol)
        assets[symbol] = FakeAsset(symbol, returns, currency="USD")

    def resolve(
        symbols: list[str | ok.Portfolio], first_date: str | None = None, last_date: str | None = None
    ) -> dict[str, FakeAsset | ok.Portfolio]:
        result = {}
        for item in symbols:
            asset = assets[item] if isinstance(item, str) else item
            result[asset.symbol] = asset
        return result

    monkeypatch.setattr("okama.common.make_asset_list.ListMaker._get_asset_obj_dict", staticmethod(resolve))
    monkeypatch.setattr("okama.common.make_asset_list.asset.Asset", FakeCurrencyAsset)
    return ok.Portfolio(["EQ1.US", "EQ2.US"], weights=[0.7, 0.3], ccy="USD", inflation=False, symbol="eq.PF")


def test_asset_list_rejects_stale_calculations_after_date_currency_and_deep_member_reload(
    equity_portfolio: ok.Portfolio,
) -> None:
    member = equity_portfolio
    al_date = ok.AssetList([member, "EQ3.US"], inflation=False)
    mid = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="mid.PF")
    al_deep = ok.AssetList([mid, "EQ4.US"], inflation=False)

    assert len(al_date.assets_ror) == 432
    assert len(al_date.assets_close_monthly) == 432

    member.first_date = "2010-01"
    pattern_member = rf"Nested portfolio history changed for {re.escape(member.symbol)}; rebuild AssetList"
    for attr in ("assets_ror", "assets_close_monthly", "price_drawdowns", "currencies"):
        with pytest.raises(ValueError, match=pattern_member):
            _ = getattr(al_date, attr)

    with pytest.raises(ValueError, match=pattern_member):
        _ = al_deep.assets_ror

    # Currency-only reload on a fresh AssetList must also raise explicitly.
    al_ccy = ok.AssetList([member, "EQ3.US"], inflation=False)
    assert len(al_ccy.assets_close_monthly) == 192
    member.ccy = "EUR"
    with pytest.raises(ValueError, match=pattern_member):
        _ = al_ccy.assets_close_monthly


def test_efficient_frontiers_reject_stale_cached_points_after_nested_portfolio_reload(
    equity_portfolio: ok.Portfolio,
) -> None:
    member = equity_portfolio
    efs = ok.EfficientFrontierSingle([member, "EQ3.US"], inflation=False, n_points=3)
    ef = ok.EfficientFrontier([member, "EQ3.US"], inflation=False, n_points=3)

    for frontier in (efs, ef):
        assert not frontier.ef_points.empty
        assert not frontier.mdp_points.empty

    member.first_date = "2010-01"
    for frontier in (efs, ef):
        with pytest.raises(ValueError, match="Nested portfolio history changed"):
            _ = frontier.mdp_points
    with pytest.raises(
        ValueError,
        match=rf"Nested portfolio history changed for {re.escape(member.symbol)}; rebuild EfficientFrontierSingle",
    ):
        _ = efs.ef_points
    with pytest.raises(
        ValueError,
        match=rf"Nested portfolio history changed for {re.escape(member.symbol)}; rebuild EfficientFrontier",
    ):
        _ = ef.ef_points


def test_pickled_nested_frontier_and_portfolio_preserve_revision_snapshot(equity_portfolio: ok.Portfolio) -> None:
    member = equity_portfolio
    outer = ok.Portfolio([member, "EQ3.US"], inflation=False, symbol="outer.PF")
    ef = ok.EfficientFrontier([member, "EQ3.US"], inflation=False, n_points=3)

    restored_outer = pickle.loads(pickle.dumps(outer))
    restored_ef = pickle.loads(pickle.dumps(ef))

    pd.testing.assert_series_equal(restored_outer.ror, outer.ror)
    assert restored_outer._history_revision == 0
    assert not restored_ef.ef_points.empty
    pd.testing.assert_frame_equal(restored_ef.assets_ror, ef.assets_ror)


def test_legacy_asset_list_rejects_unverified_nested_history(equity_portfolio: ok.Portfolio) -> None:
    assets = ok.AssetList([equity_portfolio, "EQ3.US"], inflation=False)
    vars(assets).pop("_member_history_revisions", None)
    equity_portfolio.last_date = "2020-12"
    stale = pickle.loads(pickle.dumps(assets))
    with pytest.raises(ValueError, match="rebuild AssetList"):
        _ = stale.assets_ror
