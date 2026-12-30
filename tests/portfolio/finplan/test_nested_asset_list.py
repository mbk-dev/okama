import pickle
import re

import pandas as pd
import pytest

import okama as ok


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
