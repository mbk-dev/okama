# Standalone Monte Carlo and cash flows — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let users simulate a complete monthly distribution offline and apply any of five cash-flow strategies to the same draw without a portfolio.

**Architecture:** `MonteCarlo` owns the calendar, returns and CAGR. Each `PortfolioDCF(mc=mc)` consumes that draw and owns its strategy and derived results. Keep the existing generator, paired cash-flow engine and portfolio-backed path.

**Tech Stack:** Python, NumPy, pandas, SciPy, Matplotlib, pytest, Ruff, Sphinx and Jupyter via uv.

**Spec:** [Standalone Monte Carlo simulations and cash flows](../specs/2026-12-27-standalone-monte-carlo-design.md) · [Issue #243](https://github.com/mbk-dev/okama/issues/243) · Base `dev` at `d19c24e`.

## Global Constraints

- Python `>=3.11,<4.0.0`, Colab Python 3.12, English documentation and no new dependencies.
- Preserve positional calls, seeded streams, portfolio history reloads, partial fitting and the current PV/FV, depletion and IRR conventions.
- Keep `FinPlan` portfolio-based. Exclude new optimizer behavior, automatic annual conversion, stochastic inflation, endpoints and UI.
- Use type hints and the existing validators. Keep each new source file under 1,000 lines. Avoid growing `mc.py`, `dcf.py` and `cashflow_strategies.py` by moving repeated examples into the user guide and keeping validation in its existing module.

## Review Focus

1. A missing lognormal location or a value other than −1 must fail before the resolver can replace it (Task 1).
2. A rejected setter or bulk update must preserve the draw, settings and both consumers, even with `seed=None` (Tasks 2 and 4).
3. A parentless strategy must never reach a historical calculation through a portfolio or `FinPlanStage` (Task 3).
4. An in-place change to one simulated path must refresh both DCFs and CAGR while a strategy edit stays local (Task 4).
5. The opening month precedes the first return. Measure survival from that row, including a path depleted in the first month (Task 5).

---

## File map and execution order

| Files | Responsibility |
| --- | --- |
| `okama/portfolios/mc.py`, `okama/common/validators.py` | Constructor, calendar, complete parameters, simulation state and history checks |
| `okama/portfolios/cashflow_strategies.py`, `okama/portfolios/finplan.py` | Optional strategy owner and safe stage validation |
| `okama/portfolios/dcf.py` | DCF source selection, strategy boundaries, cache keys, dates and metrics |
| `tests/portfolio/mc/test_standalone_mc.py`, `tests/portfolio/dcf/test_standalone_strategies.py`, `tests/portfolio/dcf/test_standalone_dcf.py` | New focused tests, using distinct names for pytest collection |
| `tests/portfolio/finplan/test_stage.py` | Regression for the stage owner check |
| `docs/index.rst`, `docs/standalone_monte_carlo.rst`, `examples/10 forecasting.ipynb` | Linked API guide and independent offline example |

The steps below describe future work. The baseline at `d19c24e` requires a parent.
Tasks 1–2 provide the draw and Task 3 makes each strategy usable on its own.
Task 4 joins them. Task 5 uses the resulting balances. Task 6 exercises the complete public workflow.
`okama/__init__.py` already exports the classes. Keep `dcf_calculations.py` and `core.py` as reference points.

Run `uv sync` once in the implementation worktree. Commands below use the repository's pytest invocation.
Use the required test wrapper on managed hosts. For each behavior, repeat the red, green and refactor steps
separately. Run the named test first with `-k test_name`, then its module. A collection error is not a valid
red result. If a regression case is green at baseline, keep it and skip the corresponding production edit.
Keep existing tests intact. At each commit review and stage only the listed paths.

### Task 1 — Generate monthly paths without history

**Files:** Modify `okama/portfolios/mc.py` and `okama/common/validators.py`. Create `tests/portfolio/mc/test_standalone_mc.py`.

**Interfaces:** Keep `generate_returns_ts` and `resolve_distribution_parameters` callable by `FinPlan`.
Widen only their `ror` input to `pd.Series | None`. Produce the following public constructor in `mc.py`.

```python
def __init__(
    self,
    parent: dcf.PortfolioDCF | None = None,
    distribution: str = "norm",
    distribution_parameters: tuple | None = None,
    period: int = 25,
    mc_number: int = 100,
    seed: int | None = None,
    *,
    start: str | None = None,
) -> None: ...
```

- [ ] **Red.** Add `test_standalone_draw_matches_generator`. Parameterize `("norm", (0.005, 0.03))`, `("t", (4, 0.005, 0.03))`
  and `("lognorm", (0.03, -1, 1.005))`. Use the existing generator with a deliberately unrelated input series as
  a reference (`from okama.portfolios import mc as mc_module`). The standalone call receives no series.

```python
index = pd.period_range("2027-01", periods=12, freq="M")
mc = ok.MonteCarlo(distribution=family, distribution_parameters=params,
                   start="2027-01", period=1, mc_number=3, seed=42)
expected = mc_module.generate_returns_ts(
    pd.Series([0.8, -0.4]), family, params, 3, index, np.random.default_rng(42)
)
pd.testing.assert_frame_equal(mc.monte_carlo_returns_ts, expected, check_exact=True)
assert mc.get_parameters_for_distribution() == params
```

- [ ] **Verify red.** Run `uv run pytest -q tests/portfolio/mc/test_standalone_mc.py`. Expect an unsupported `start` or missing `parent` at construction.
- [ ] **Green.** Store `ror=None` and a resolved monthly `_start` only in standalone mode. Keep the writable
  `ror` used by `Portfolio._reload_history`. Return `tuple[int, pd.PeriodIndex]` from `_forecast_preparation()`,
  using the portfolio's live last month when attached. Retain `np.random.default_rng(self.seed)` and draw order.
- [ ] **Red for validation.** Add `test_standalone_parameters_are_complete` with an explicit `ValueError` check
  naming the bad parameter or distribution for `None`, partial tuples, wrong lengths, NaN, infinity, negative
  normal sigma, `t` df ≤ 2, nonpositive scales and `lognorm` shape ≤ 0 or `loc != -1`. Include `(0.03, None, 1.005)`
  and `(0.03, 0, 1.005)`. Verify failures occur at construction. In `test_standalone_rejects_unknown_family`
  reject `"cauchy"` by name. Add `test_zero_sigma_has_flat_paths` with `assert (mc.monte_carlo_returns_ts == 0).all().all()`
  for `(0.0, 0.0)`.
- [ ] **Green.** Add `validate_standalone_parameters(distribution: str, parameters: tuple | None) -> tuple[float, ...]`
  in `validators.py`. Reuse existing distribution and length checks, reject missing, boolean and non-finite
  values and enforce the spec's domains. Return an immutable tuple. Use the strict branch in construction and
  when `resolve_distribution_parameters` receives `ror=None`. Leave the history branch and its permissive partial
  fitting intact.
- [ ] **Calendar and shape.** First demonstrate invalid input in `test_standalone_calendar_and_counts`. Reject
  `"2027-13"`, `"2027-01-02"`, an attached parent plus explicit start, year/path counts `0`, `-1` or `True` and
  seeds `-1` or `True`. Accept seed `0`. In `test_current_month_is_frozen` move a controlled clock from January
  to February between construction and first read. Assert `mc.monte_carlo_returns_ts.index[0] == pd.Period("2027-01", freq="M")`.
  Use a private `_current_month() -> pd.Period` in `mc.py` so the test can supply the month. Resolve the default once,
  validate integer bounds with `validate_integer` and keep the calendar stable across redraws.
- [ ] **Verify green.** Run `uv run pytest -q tests/portfolio/mc tests/portfolio/finplan tests/portfolio/test_portfolio.py`.
  Require exact parity and green date/currency reload tests.
- [ ] **Commit** `feat(mc): draw monthly returns from complete standalone parameters`.

### Task 2 — Protect simulation state and separate historical methods

**Files:** Modify `okama/portfolios/mc.py` and `tests/portfolio/mc/test_standalone_mc.py`.

**Interfaces:** Consume Task 1's calendar and parameters. Retain `_returns_state() -> int | None` and
`_clear_cf_cache() -> None`. Expose no new public cache API.

- [ ] **Red.** Add `test_unseeded_draw_survives_rejected_edit` and `test_standalone_cagr_refreshes_after_edit`.
  Use a fresh unseeded normal MC with `(0.005, 0.03)` per test. Warm the CAGR cache before editing. Also verify
  that two independently built seed-42 instances produce identical percentile dictionaries.

```python
first = mc.monte_carlo_returns_ts
with pytest.raises(ValueError):
    mc.distribution_parameters = (None, 0.02)
assert mc.monte_carlo_returns_ts is first
assert mc.distribution_parameters == (0.005, 0.03)
```

```python
mc.distribution_parameters = (0.0, 0.0)
assert mc.percentile_distribution_cagr([5, 50, 95]) == {5: 0.0, 50: 0.0, 95: 0.0}
assert mc.percentile_inverse_cagr(0.01) == 100
```

- [ ] **Verify red.** Run `uv run pytest -q tests/portfolio/mc/test_standalone_mc.py -k "unseeded or cagr"`.
  Expect parent access during invalidation or acceptance of an invalid update.
- [ ] **Green.** Validate before changing fields. Guard only the two parent cache writes in `_clear_cf_cache`.
  Clear local returns, snapshot and CAGR state in both modes and keep revisions monotonic. Test changes to
  `period`, `mc_number`, `seed` and parameters individually. A standalone family change by direct assignment
  raises `ValueError` with guidance to supply a complete configuration. In `test_family_edit_preserves_draw`
  assign `mc.distribution = "t"` to a normal MC. Assert the previous family, tuple and cached frame are intact.
  Keep portfolio setters unchanged.
- [ ] **Red for history.** In `test_history_operations_require_history` assert `pytest.raises(ValueError, match="histor")`
  for `backtesting_error()`, `optimize_df_for_students(5)`, `skewness`, `kurtosis`, both rolling methods,
  `jarque_bera`, `kstest`, `kstest_for_all_distributions`, `plot_qq()` and `plot_hist_fit()`. Assert
  `plt.get_fignums() == before` after each rejected plot. In
  `test_standalone_repr` assert `"2027-01" in repr(mc)`.
- [ ] **Green.** Add `MonteCarlo._require_history(self) -> pd.Series`. Check it before creating figures, fitting
  or accessing historical data. Display the simulation start without reading a portfolio symbol. Keep
  explicit-parameter resolution and percentiles available.
- [ ] **Verify green.** Run `uv run pytest -q tests/portfolio/mc tests/portfolio/test_portfolio.py`. Confirm
  mutable paths, optimized plots, setter invalidation and attached fitting still pass.
- [ ] **Commit** `feat(mc): preserve standalone draw state and guard historical diagnostics`.

### Task 3 — Construct all five strategies without a portfolio

**Files:** Modify `okama/portfolios/cashflow_strategies.py`, `okama/portfolios/finplan.py`, `okama/portfolios/dcf.py` and `tests/portfolio/finplan/test_stage.py`. Create `tests/portfolio/dcf/test_standalone_strategies.py`.

**Interfaces:** Change the first argument after `self` to `parent: core.Portfolio | None = None` on `CashFlow`
and each concrete strategy. Preserve all remaining constructor arguments and defaults. Continue to accept
`CashFlow | None` in `PortfolioDCF.cashflow_parameters`.

- [ ] **Red.** Add `test_standalone_strategy_outputs` with one independent parameterized case per row of the
  design table, separating deposits from withdrawals. Construct inside each test from a class and kwargs. Import
  `dcf_calculations as calc` from `okama.portfolios`. Use `initial_investment=1_000` even for
  `TimeSeriesStrategy`. Supply explicit zero indexation where supported. Make `paths` a 12 × 2 zero float frame
  with monthly labels and inject `paths.iloc[0, 0] = -0.25` for the drawdown case only. Check both monthly flows
  and closing balances against the table. Reuse the cases in Task 4.

| Concrete class | Inputs in addition to opening capital and applicable zero indexation | Expected closing balances |
| --- | --- | --- |
| `IndexationStrategy` | `frequency="month"`, `amount=-10` or `amount=10` | 880 or 1,120 on both paths |
| `PercentageStrategy` | `frequency="month"`, `percentage=-0.12` | `1_000 * 0.99**12` on both paths |
| `TimeSeriesStrategy` | `time_series_dic={"2027-03": 100, "2027-10": -50}` | 1,050 on both paths |
| `VanguardDynamicSpending` | `percentage=-0.10`, `min_max_annual_withdrawals=(20, 60)` | 940 on both paths |
| `CutWithdrawalsIfDrawdown` | `frequency="month"`, `amount=-10`, `crash_threshold_reduction=[(0.20, 0.40)]` | 678 on the affected path, 880 on the flat path |

```python
strategy = strategy_type(initial_investment=1_000, **options)
assert strategy.parent is None
assert strategy.NAME in repr(strategy)
wealth, flows = calc.get_monte_carlo_cashflow_outputs(paths, strategy, 0.0)
assert wealth.shape == (13, 2)
pd.testing.assert_index_equal(flows.index, paths.index)
np.testing.assert_allclose(wealth.iloc[-1], expected_closing)
```

- [ ] **Verify red.** Run `uv run pytest -q tests/portfolio/dcf/test_standalone_strategies.py`. Expect a missing parent or invalid symbol lookup.
- [ ] **Green.** Update all six signatures and five representations. Omit the symbol or use an explicit
  standalone label. Preserve `_clear_cf_cache` for attached strategies. In `test_offline_indexation` check
  explicit zero, the documented fallback and `pytest.raises(ValueError, match="inflation")` for historical
  indexation. Keep VDS yearly and withdrawal-only, CWD threshold rules and dated-flow conventions. Verify one
  supported setter per strategy using `amount`, `percentage`, `extra_cashflow_ts`, `floor_ceiling` and
  `crash_threshold_reduction` respectively.
- [ ] **Red for ownership.** In `test_stage_rejects_a_parentless_strategy` pass `ok.IndexationStrategy()` to
  `ok.FinPlanStage(equity_portfolio, period=1, cashflow_parameters=strategy)`. Expect `ValueError` matching
  `cashflow_parameters`. In `test_attached_dcf_rejects_unowned_strategy` use
  `synthetic_env` and `ok.Portfolio(["A.US"], inflation=False)`. Assert failed assignment keeps its old strategy.
- [ ] **Green.** In `FinPlanStage.__init__` make the existing ownership diagnostic safe for `parent=None`. In
  `PortfolioDCF.cashflow_parameters` reject a parentless strategy on a portfolio before assignment. Retain `None`
  as a way to clear the strategy and preserve existing attached-to-attached behavior.
- [ ] **Verify green.** Run `uv run pytest -q tests/portfolio/dcf tests/portfolio/finplan/test_stage.py`. Include
  the existing advanced spending limits and foreign-portfolio checks.
- [ ] **Commit** `feat(cashflow): make all five strategies usable without a portfolio`.

### Task 4 — Consume a shared draw from independent DCFs

**Files:** Modify `okama/portfolios/dcf.py`, `okama/portfolios/mc.py` and `tests/portfolio/dcf/test_standalone_strategies.py`. Create `tests/portfolio/dcf/test_standalone_dcf.py`.

**Interfaces:** Alias the module import as `mc_module` in `dcf.py` to avoid shadowing the new keyword.
Use `PortfolioDCF.__init__(self, parent: core.Portfolio | None = None, discount_rate: float | None = None, *, mc: mc_module.MonteCarlo | None = None) -> None`.
Keep `monte_carlo_wealth` and `monte_carlo_cash_flow` signatures and return types unchanged.

- [ ] **Red.** In `test_public_strategy_parity` apply each Task 3 case to `ok.PortfolioDCF(mc=mc, discount_rate=0.0)`.
  Create `mc` with `(0.0, 0.0)`, `period=1`, `start="2027-01"` and two paths. Edit the public frame for the CWD
  case. Compare both public tables to Task 3's engine outputs and literal expectations. Use
  `remove_if_wealth_index_negative=False` for scheduled flows. Add `test_dcf_source_selection` for neither
  source, both sources, wrong MC type, a portfolio-bound MC, and a bound strategy supplied to a standalone DCF.
  Check `repr(dcf)` succeeds, the default strategy has no scheduled flows and the omitted rate equals
  `ok.settings.DEFAULT_DISCOUNT_RATE`.
- [ ] **Verify red.** Run `uv run pytest -q tests/portfolio/dcf -k "public_strategy_parity or dcf_source_selection"`. Expect an unsupported `mc` keyword.
- [ ] **Green.** Reject invalid combinations with `ValueError` and wrong input types with `TypeError`. Construct
  `mc_module.MonteCarlo(self)` only in portfolio mode. Store the supplied MC by identity with `mc.parent is None`.
  Preserve default discounting and create a fresh `IndexationStrategy(parent=parent)` for each DCF. Handle
  standalone representation and the reverse ownership check.
- [ ] **Green for the paired calculation.** In `_ensure_monte_carlo_outputs(self) -> None` preserve
  `_returns_state()`, strategy signature, rate and fallback. Use portfolio dates only for attached DCFs. In
  standalone mode the observed draw revision already covers index changes. Preserve `_cashflow_outputs(..., compact_flows=True)`
  and writable public copies. Clear the receiving DCF's derived state when replacing its strategy. Never change
  the MC owner or register a list of consumers.
- [ ] **Red for shared state.** In `test_shared_draw_keeps_scenarios_independent` use two fresh monthly
  strategies with amounts −10 and +10, opening 1,000 and no indexation. Keep one unseeded flat MC with two paths
  and a one-year horizon. Warm both wealth and CAGR caches. Change the first amount, then mutate one return in
  place.

```python
assert a.mc is b.mc is mc
first = mc.monte_carlo_returns_ts
a.cashflow_parameters.amount = -20
assert a.monte_carlo_wealth().iloc[-1, 0] == 760
assert b.monte_carlo_wealth().iloc[-1, 0] == 1120
assert mc.monte_carlo_returns_ts is first
first.iloc[0, 0] = 0.25
assert a.monte_carlo_wealth().iloc[-1].tolist() == [1010, 760]
assert b.monte_carlo_wealth().iloc[-1].tolist() == [1370, 1120]
assert mc.percentile_distribution_cagr([100])[100] == pytest.approx(0.25)
```

- [ ] **Check cache reuse.** In `test_rate_edit_is_local` spy on `dcf_calculations._simulate_paths_mc`. Two DCFs
  reading both outputs require two calls total. Start with zero rates and one year of flat returns. Set only
  `a.discount_rate = 0.10`. Assert the last PV for `a` equals `pytest.approx(fv / 1.10)`, the PV for `b`
  is unchanged and the total reaches three. Mutating a returned wealth table must leave
  a second read intact.
- [ ] **Red for atomic changes.** Add `test_shared_mc_bulk_update_is_atomic` with an unseeded normal draw. First
  save `first = mc.monte_carlo_returns_ts`. Reject an incomplete tuple and assert
  `mc.monte_carlo_returns_ts is first`. Call `a.set_mc_parameters("t", (4, 0.005, 0.03), period=2, mc_number=3, seed=42)`.
  Expect both DCF wealth frames to become `(25, 3)` with the original opening month. Retry with `(2, 0.005, 0.03)`
  and a different period. Assert `ValueError`, identical cached draw object and unchanged settings and results
  for both consumers.
- [ ] **Green.** Give standalone `set_mc_parameters` a single validate-then-assign path in
  `MonteCarlo._set_standalone_parameters(self, distribution: str, distribution_parameters: tuple | None, period: int, mc_number: int, seed: int | None) -> None`.
  Reuse construction checks. Invalidate once on success. Retain existing portfolio setter sequencing. If any
  cache checks already pass, keep them as regression coverage without additional cache machinery.
- [ ] **Verify green.** Run `uv run pytest -q tests/portfolio/dcf tests/portfolio/mc`. Check exact scenario
  labels and the existing mutation, fallback and memory-sharing tests.
- [ ] **Commit** `feat(dcf): share standalone return paths across independent cash-flow scenarios`.

### Task 5 — Anchor survival, IRR and history errors to the right mode

**Files:** Modify `okama/portfolios/dcf.py` and `tests/portfolio/dcf/test_standalone_dcf.py`.

**Interfaces:** Retain `monte_carlo_survival_period(self, threshold: float = 0) -> pd.Series`,
`monte_carlo_irr(self) -> pd.Series` and the existing plot signature. Consume Task 4's paired output.

- [ ] **Red.** Add `test_standalone_survival_uses_opening_month` with the flat −10 scenario and a separate
  first-month withdrawal of −1,000. Expect survival of 1.0 and 0.1 years respectively under the existing
  one-decimal convention. Add `test_standalone_irr_uses_funded_cashflows` with these assertions for the first
  case.

```python
wealth = dcf.monte_carlo_wealth()
assert wealth.index[[0, -1]].astype(str).tolist() == ["2026-12", "2027-12"]
assert (wealth.iloc[-1] == 880).all()
np.testing.assert_allclose(dcf.monte_carlo_irr(), 0.0, atol=1e-10)
```

- [ ] **Verify red.** Run `uv run pytest -q tests/portfolio/dcf/test_standalone_dcf.py -k survival`. Expect
  access to `self.parent.last_date`. Record an already-green IRR result as regression coverage.
- [ ] **Green.** Use `s2.index[0].to_timestamp(freq="M")` as the standalone survival origin, where `s2` is the
  wealth frame. Retain the portfolio origin, threshold, vectorized day-count and fallback. Reuse
  `irr_from_wealth` with raw balances and scheduled flows.
- [ ] **Depletion.** In `test_depletion_preserves_raw_and_masked_views` use monthly −300. Assert the April raw
  balance is −200 at `wealth.iloc[4, 0]`, floored balances are zero from April and the scheduled April payment
  is −300 at `flows.iloc[3, 0]` with zero in the masked view. At zero returns the IRR remains zero because
  only 100 of the final scheduled withdrawal is funded.
- [ ] **Horizon changes.** In `test_dated_flows_follow_the_horizon` put +50 in January 2028 with opening
  capital 1,000. Change `mc.period` from 1 to 2 and back. Expect terminal values 1,000 → 1,050 → 1,000
  with the original schedule intact.
- [ ] **History boundary.** In `test_standalone_dcf_requires_history` expect `ValueError` matching `"histor"` for
  `wealth_index("fv")`, `cash_flow_ts("fv")`, `irr()`, `wealth_index_fv_with_assets`, both historical survival
  methods, `initial_investment_pv` and `plot_forecast_monte_carlo(backtest=True)`. Verify failures occur before a
  figure opens. Check `backtest=False` returns an axis and close that figure.
- [ ] **Green.** Add `PortfolioDCF._require_portfolio(self) -> core.Portfolio` at the first historical boundary
  of each call chain. Avoid duplicate checks for methods already protected by a delegated call. Keep the
  standalone forecast branch and `initial_investment_fv` usable. Preserve the optimizer and the existing
  historical engine.
- [ ] **Verify green.** Run `uv run pytest -q tests/portfolio/dcf tests/portfolio/mc/test_monte_carlo_irr.py`.
  Require survival, IRR, depletion, dated-flow and plotting cases to pass.
- [ ] **Commit** `feat(dcf): calculate standalone survival from the opening balance month`.

### Task 6 — Make the offline workflow reproducible

**Files:** Create `docs/standalone_monte_carlo.rst`. Modify `docs/index.rst`,
[`examples/10 forecasting.ipynb`](../../../examples/10%20forecasting.ipynb),
`tests/portfolio/dcf/test_standalone_dcf.py` and the affected class docstrings in `mc.py`, `dcf.py`
and `cashflow_strategies.py` under `okama/portfolios/`.

**Interfaces:** Use only public `okama` imports in the guide and notebook. Use the design's two-scenario example unchanged.

- [ ] **Offline acceptance.** Add `test_documented_example_never_loads_history`. Keep `tests/conftest.py`'s
  socket block. Before running the example, make `Portfolio.__init__`, `QueryData.get_symbol_info`, `get_ror` and
  `get_macro_ts` fail immediately if invoked, even when local fixtures would supply data. Check
  `list(mc.percentile_distribution_cagr([5, 50, 95]).values())` against
  `(1 + returns).prod().sub(1).quantile([0.05, 0.50, 0.95]).tolist()` using `np.testing.assert_allclose`
  for the one-year example. Assert return shape `(12, 3)`, wealth shape `(13, 3)`, three paths for survival and
  IRR, and the same draw for both DCFs. Use the three Task 1 parameter sets. Make
  `scipy.stats.t.fit` and `scipy.stats.lognorm.fit` fail on any call in this test.
- [ ] **Check extreme draws.** In `test_standalone_preserves_unbounded_draws` set January to −1.25 on one
  otherwise flat one-year path with opening capital 1,000 and no payments. Assert the raw January balance is
  −250, the floored balance is zero and the path's CAGR is −1.25. Keep the current financial convention. For
  these integration cases, reproduce any failure before changing the owning implementation.
- [ ] **Document.** Link the guide from the Cash Flows & DCF section in `docs/index.rst`. Cover parameter units,
  explicit dates, seed scope, scenario sharing, annual indexation and discount rates, the five strategy cases and
  history-only operations. Explain that out-of-window payments are ignored for that run and unbounded draws can
  make multi-year CAGR undefined. Keep all original portfolio examples usable.
- [ ] **Run the example.** Add a self-contained offline section before `Testing distributions` in the existing
  forecasting notebook. Use a code cell tagged `standalone-mc` with its own imports and no installation or data
  calls. Read the notebook via `nbformat.read(path, as_version=4)`, select the single tagged cell and execute its
  source in a fresh worktree interpreter with socket connections disabled. Use the offline test's history guards.
  Verify the same shapes and percentiles as the acceptance test. Leave unrelated cells and saved outputs
  untouched.
- [ ] **Verify the full change.** Run the commands below after the final edit. Inspect staged changes with `git diff --cached --check`
  as well. Expect a successful import, passing tests, no warnings, both Ruff checks clean and an empty whitespace
  report. Build the guide with `uv run sphinx-build -b html docs docs/_build/html` and check the link from
  `index.html` to `standalone_monte_carlo.html`. On unexpected failures,
  apply the repository's two-repair limit. Confirm the existing Python 3.11–3.14 CI matrix when the change is
  submitted.
- [ ] **Commit** `docs(mc): demonstrate offline forecasts and shared cash-flow scenarios`. Record the verified
  revision, commands and outcomes against the five issue checkboxes. Keep the issue open until all checks are
  evidenced.

```bash
uv run python -c "import okama as ok; print(f'{ok.__version__} {ok.__file__}')"
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
git diff --check
```

## Acceptance map

| Issue requirement | Evidence |
| --- | --- |
| Seeded offline draws and both CAGR queries | Tasks 1, 2 and 6, exact frames for all three families |
| Invalid inputs and history-only operations | Tasks 1–3 and 5, errors before fitting, plotting or state changes |
| Five strategies, early depletion, survival and IRR | Tasks 3–5, numerical examples and paired-engine parity |
| Independent scenarios and fresh derived results | Tasks 2 and 4, shared unseeded draw and mutation tests |
| Compatibility, examples and checks | Task 6, existing MC, DCF, portfolio reload and FinPlan suites plus Ruff |
