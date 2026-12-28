# CustomAsset Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans. Track progress with checkboxes.

**Goal:** Accept local histories across all four analytics classes.

**Architecture:** A standalone asset supplies monthly series to ListMaker. Keep raw histories separate from comparable prices and cash on the final share basis.

**Tech Stack:** Python 3.11+, pandas, NumPy, pytest.

**Spec:** [Custom asset returns](https://github.com/mbk-dev/okama/issues/266)

## Global Constraints

No new dependencies. Preserve API-only behavior and never fetch a custom symbol.

## Review Focus

Check reverse splits, payments on split dates, normalized prices used as real quotes, symbol collisions and short common histories.

### Task 1: Local histories and consumers

- [x] In `tests/test_custom_asset.py`, parameterize all 32 combinations, check conflicts and invalid data, and compare all consumers against equivalent API fixtures. Include offline portfolios and the five review cases.
- [x] Run `uv run pytest -q tests/test_custom_asset.py` and confirm the missing public class.
- [x] Export `CustomAsset(symbol, currency, *, name=None, ror=None, close=None, adj_close=None, dividends=None, splits=None)` from `okama/custom_asset.py` via `okama/__init__.py`. Normalize events before monthly aggregation. Check all pairs of total return sources. Anchor adjusted prices to the last close or start at 100. In `okama/common/make_asset_list.py`, validate collisions and overlap and avoid the base currency lookup for local same-currency histories.
- [x] Include runnable examples and conventions in `docs/custom_asset.rst` linked from `docs/index.rst`.
- [x] Verify `uv run pytest -q`, `uv run ruff check .`, and `uv run ruff format --check .`. Expect zero failures. Review the scoped diff.
