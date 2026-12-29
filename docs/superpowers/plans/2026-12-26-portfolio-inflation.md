# Portfolio inflation windows implementation plan

> **For agentic workers** Use superpowers:executing-plans and follow the checkboxes.

**Goal** Build the second inflation mode from the same currency-adjusted returns.

**Architecture** Keep the nominal date bounds and frame before clipping in ListMaker.
Use the same window calculation for construction and switching. Give the new portfolio
its own strategy, Monte Carlo state and history-dependent caches.

**Tech Stack** Python 3.11+, pandas and pytest. No new dependencies.

**Spec** [Series reuse](https://github.com/mbk-dev/okama/issues/240) and
[history and indexation](https://github.com/mbk-dev/okama/issues/242).

## Global Constraints

Keep the default inflation mode, public date setters and request scope unchanged.
No extra asset downloads or reconstruction of nested portfolios.

## Review Focus

- A discontinued fund sets the end even when inflation is newer.
- A later inflation start resets drifting weights.
- Both ends of the requested nominal range survive round trips and date changes.
- Explicit rates survive while automatic rates use the target window.
- A failed macro lookup leaves the source usable.

### Task 1: Switch inflation modes on an existing portfolio

**Files**
- Test in `tests/portfolio/test_with_inflation.py`.
- Share window selection in `okama/common/make_asset_list.py`.
- Group portfolio history methods in `okama/portfolios/history.py` and inherit them in `okama/portfolios/core.py`.
- Track rate inputs in `okama/portfolios/cashflow_strategies.py` and `okama/portfolios/dcf.py`.

**Interfaces**
- Consumes the loaded asset frame, requested dates and current configuration.
- Produces `Portfolio.with_inflation(inflation: bool) -> Portfolio`.

- [x] Test both directions against fresh portfolios and count calls at QueryData. Test earlier and later fund endings, warning and error paths, nested members, reload and strategy independence.

```python
# test_switch_matches_fresh_history
assert len(result.ror) == (19 if enabled else 24)
pd.testing.assert_frame_equal(result.wealth_index, fresh.wealth_index)
# test_discontinued_fund
assert result.last_date == pd.Timestamp("2021-06-01")
```

- [x] Run `uv run pytest tests/portfolio/test_with_inflation.py -q`. Expected: missing with_inflation.
- [x] Implement the method and reuse the constructor's date constraints. Rebuild returns and DCF state.
- [x] Run `uv run pytest tests/portfolio -q` and `uv run pytest -q`. Expected: all pass.
- [x] Run `uv run ruff check .` and `uv run ruff format --check .`. Expected: both clean.
- [x] Compare fresh construction and switching with `uv run python -m analytics.benchmark_portfolio_inflation --ccy USD` and repeat for RUB. Expected: identical returns and wealth indexes for every pair.
- [x] Commit the tested feature and review the branch against the linked issues.
