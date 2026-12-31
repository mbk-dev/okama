# Changelog

All notable changes to **okama** are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [4.2.0] - 2026-12-31

okama 4.2.0 accepts annual return assumptions for monthly simulations and
keeps forecasts aligned with the history they follow.

### Added

- `MonteCarlo` and `PortfolioDCF.set_mc_parameters()` accept `annual=True`.
  Supply the mean and standard deviation of the one-year simple return as
  decimals. Use `(0.07, 0.15)` for normal or lognormal returns and
  `(8, 0.07, 0.15)` for Student's t with eight degrees of freedom.
  The conversion accounts for compounding across independent months.
  Annual inputs must be complete, including when a portfolio is available.

### Fixed

- `PortfolioDCF.plot_forecast_monte_carlo(backtest=True)` continues indexed
  fixed payments from the historical schedule. Half-year payments retain
  their calendar across the boundary. Forecast balances can change because
  payments now reflect indexation already earned during the backtest.
- `Portfolio` refreshes returns, prices, dividends and holdings when a nested
  portfolio changes its dates or currency. `PortfolioDCF`, `MonteCarlo` and
  `FinPlan` refresh dependent forecasts and inferred rates. Explicit discount
  and indexation rates are preserved. Unchanged histories reuse cached draws.
- `AssetList`, `EfficientFrontier` and `EfficientFrontierSingle` raise
  `ValueError` when a nested portfolio reload makes their history or cached
  results stale. Rebuild the affected object after changing the member's
  dates or currency.

### Documentation

- [Forecasting](https://github.com/mbk-dev/okama/blob/v4.2.0/examples/10%20forecasting.ipynb)
  compares three distributions using the same annual assumptions.
  [Investment portfolios with DCF](https://github.com/mbk-dev/okama/blob/v4.2.0/examples/04%20investment%20portfolios%20with%20DCF.ipynb)
  compares three withdrawal rules on shared paths. Both examples run without
  historical market data.
- [Custom assets](https://github.com/mbk-dev/okama/blob/v4.2.0/examples/13%20custom%20assets.ipynb)
  covers imports, corporate actions, portfolios and optimization. The
  quickstart and portfolio guides link to the notebook.

**Upgrading from 4.1.3.** Monthly inputs remain the default. Stored
`distribution_parameters` and simulated returns are always monthly. Omit
`annual=True` when reusing stored parameters. The annual mean input describes
the arithmetic mean of one-year returns, which can differ from CAGR.

## [4.1.3] - 2026-12-30

okama 4.1.3 lets you reuse a loaded portfolio when changing inflation settings,
analyze local asset histories and compare cash-flow strategies on the same
simulated returns.

### Added

- `Portfolio.with_inflation(True)` requests inflation data while reusing the
  loaded asset and exchange-rate returns. The new history covers the shared
  months only. `Portfolio.with_inflation(False)` restores the requested asset
  history, including months beyond the latest published inflation figure.
  A fund that has closed still ends in its last observed month. Requesting
  the active mode returns the same object. [Issue #240](https://github.com/mbk-dev/okama/issues/240)
- `CustomAsset` accepts local return or price histories. Combine them with
  market symbols in `AssetList`, `Portfolio`, `EfficientFrontier` and
  `EfficientFrontierSingle`. Local portfolios in one currency can run offline
  with inflation disabled.
- `MonteCarlo` can generate monthly returns from explicit distribution
  parameters. Share the simulation across standalone `PortfolioDCF` scenarios
  to compare deposits and withdrawals on identical paths.
- `PortfolioDCF.irr(real=True)` uses the portfolio's monthly inflation
  history to calculate the annualized real money-weighted return. The
  default remains nominal.

### Changed

- `PortfolioDCF.set_mc_parameters()` validates a complete standalone model
  before replacing its simulated paths. If validation fails, the previous
  draw remains available.

### Fixed

- `PortfolioDCF` refreshes historical calculations after in-place edits to
  cash-flow schedules. `TimeSeriesStrategy` keeps edits to the payment Series
  and `CutWithdrawalsIfDrawdown` refreshes changed withdrawal rules.
- `Portfolio.dividends` counts the shares held before reinvesting a
  `CustomAsset` payout. Reinvestment affects subsequent payments.

### Docs

- Sphinx now renders reference plots offline with synthetic data. The charts
  illustrate calculations and do not show historical investment performance.
- The [forecasting notebook](https://github.com/mbk-dev/okama/blob/v4.1.3/examples/10%20forecasting.ipynb)
  now compares standalone cash-flow scenarios. New guides cover local asset
  histories and standalone Monte Carlo forecasts.

**Upgrading from 4.1.2.** Existing portfolio-based forecasts remain available.
Use separate strategy objects for standalone and portfolio-backed forecasts.
Recompute saved historical cash-flow results if you edited a schedule in place.
When comparing nominal and inflation-adjusted results, align dates first.

When you change `Portfolio.first_date`, `last_date` or `currency` with
inflation enabled, the automatic discount and indexation rates are recalculated
from the updated history. Set explicit numeric rates to keep them fixed.

**Known limitation.** For `FinPlan` stage payments, edit `time_series_dic` to
validate the payment months. A payment added directly to `time_series` outside
its stage can be omitted from forecasts and backtests.
[Track the fix](https://github.com/mbk-dev/okama/issues/290)

## [4.1.2] - 2026-12-17

okama 4.1.2 fixes a failure when building the efficient frontier for
portfolios with large cumulative gains.

### Fixed

- `EfficientFrontier.global_max_return_portfolio` now optimizes CAGR directly,
  checks solver results and compares feasible portfolios, including single
  assets when the weight bounds allow them. It computes CAGR and risk from
  the selected weights. Previously, a failed optimization could produce
  weights that did not sum to one and an unattainable target for
  `EfficientFrontier.minimize_risk()`. If neither optimization yields a
  verified solution, the method raises `FrontierSolverError` before
  generating targets. [Issue #229](https://github.com/mbk-dev/okama/issues/229)

**Upgrading from 4.1.1.** No code changes are required. Recompute saved
frontiers for affected portfolios. The maximum CAGR, selected weights and
risk estimates can change even with the same return history.

## [4.1.1] - 2026-12-16

okama 4.1.1 lets you estimate Jensen’s alpha using the return on cash
over the same months as the investment and its benchmark.

### Added

- `AssetList.index_alpha()` accepts the keyword-only argument `rf_return`.
  Pass an effective annual rate such as `0.04` for 4% or a Series of monthly
  decimal returns in the asset list currency. The regression subtracts the
  monthly rate from both sides and estimates beta on excess returns.
  Expanding estimates need 12 complete observations per asset. Rolling
  windows require every month. Missing rates are never replaced with zero.

**Upgrading from 4.1.0.** Existing calls keep the zero-rate calculation.
Pass `rf_return` explicitly to use a different assumption. The first asset
remains the benchmark. `AssetList.index_information_ratio()` is unchanged.

### Docs

- [Active fund performance](https://github.com/mbk-dev/okama/blob/v4.1.1/examples/12%20active%20fund%20performance.ipynb)
  compares Value Trust, Fidelity Magellan, Fidelity Contrafund and Berkshire
  Hathaway using monthly Treasury bill returns. It shows how an expanding
  estimate can hide a reversal in five-year rolling alpha.

## [4.1.0] - 2026-12-16

okama 4.1.0 adds two ways to compare assets with a benchmark and lets you
change a portfolio's date range or base currency after construction.

**Upgrading from 4.0.2.** Existing code can keep using the same Python versions
and dependency ranges. If you store calculated results, recompute drawdowns,
survival estimates and internal rates of return for the cases described below.
The corrections can change the numbers even with identical input data.

### Added

- `AssetList.index_alpha()` estimates annualized regression alpha with a zero
  risk-free rate. `AssetList.index_information_ratio()` measures annualized
  excess return relative to tracking error. Both use the first asset as the
  benchmark and support expanding or rolling windows of at least 12 months.
  Alpha pairs observations separately for each asset when returns are missing.
- Set `Portfolio.first_date`, `Portfolio.last_date` or `Portfolio.currency`
  (also available as `ccy`) to reload returns and refresh forecasts while
  keeping the portfolio settings. Invalid changes leave the portfolio intact.
  `FinPlan.run_monte_carlo()` refreshes retained simulations after a history
  change and rejects stages with incompatible currencies or end months.
- `CashFlow.extra_cashflow_ts` is an alias for `CashFlow.time_series_dic`
  for dated deposits and withdrawals.

### Changed

- `EfficientFrontierSingle.ef_points` and
  `EfficientFrontierSingle.get_most_diversified_portfolio()` reuse return
  statistics across optimization steps.
- `AssetList` and `Portfolio` reuse exchange-rate data within a calculation.
  Loading plain monthly CSV data takes fewer parsing steps.
- `PortfolioDCF.monte_carlo_wealth()` reuses deterministic cash flows across
  paths. `MonteCarlo` reduces temporary allocations when generating seeded
  lognormal and Student's t returns.

### Fixed

- `AssetList.drawdowns` and `Portfolio.drawdowns` include losses in the first
  month by comparing wealth with its starting value. The correction also
  applies to real drawdowns and `CutWithdrawalsIfDrawdown`.
- `PortfolioDCF.survival_date_hist()` and
  `PortfolioDCF.monte_carlo_survival_period()` now compound the survival
  threshold at the monthly equivalent of the effective annual discount rate.
- `PortfolioDCF.irr()`, `PortfolioDCF.monte_carlo_irr()` and
  `FinPlan.monte_carlo_irr()` count the funded part of the withdrawal that
  depletes a portfolio.
- `IndexationStrategy`, `PercentageStrategy`, `TimeSeriesStrategy`,
  `VanguardDynamicSpending` and `CutWithdrawalsIfDrawdown` now have
  independent default payment schedules.
  `CutWithdrawalsIfDrawdown` instances also have independent default thresholds.
  Resetting `IndexationStrategy.indexation` or `VanguardDynamicSpending.indexation`
  clears cached cash flows and wealth.
- `PortfolioDCF.find_the_largest_withdrawals_size()` rejects a missing recurring
  payment schedule before solving. It raises `UndefinedIndexationError` when
  the indexation rate is undefined. For inflation indexation, provide at least
  12 monthly observations or choose an explicit finite rate.
- `AssetList` and `Portfolio` report each asset's full history dates independently
  of the calculation window. Reading full dates for a bounded history may
  require an additional data request. `AssetList.describe()` raises `NonFiniteReturnError`
  naming assets with missing or infinite returns. A finite 100% loss remains valid.
- `EfficientFrontier.ef_points` handles fully fixed allocations, and
  `EfficientFrontier.minimize_risk()` reports zero iterations when the optimizer
  verifies a fixed solution without iterating.
- `EfficientFrontier.get_most_diversified_portfolio()` returns the same global
  result before and after evaluating `mdp_points`. The global solver also
  handles extreme differences in asset volatility more reliably.

### Docs

- The [performance report](https://github.com/mbk-dev/okama/blob/v4.1.0/docs/performance/library-wave.md)
  describes benchmark workloads, measurements and limitations.
- The [contribution guide](https://github.com/mbk-dev/okama/blob/v4.1.0/CONTRIBUTING.md)
  explains how to provide a reproducible bug report.
- Class pages link to individual method and attribute pages, avoiding
  duplicate API entries in the Sphinx index.

## [4.0.2] - 2026-12-11

This patch makes Efficient Frontier failures easier to diagnose and preserves
calendar indexes and results across supported pandas versions.

### Added

- `Asset` emits `IncompleteTotalReturnWarning` when the data API marks
  returns as price-only, including when the payout history is available
  ([#125](https://github.com/mbk-dev/okama/issues/125)).

### Fixed

- `EfficientFrontier.ef_points` checks for at least 12 usable common monthly
  returns before optimizing the curve. `InsufficientFrontierHistoryError`
  reports how many months are available and the date range when known.
  `Asset` also reports missing monthly returns as short history.
- `EfficientFrontier.ef_points` and `EfficientFrontier.minimize_risk()` report
  numerical failures with `FrontierSolverError`. Both frontier branches
  verify the weights and achieved CAGR before accepting a solver result
  ([#155](https://github.com/mbk-dev/okama/issues/155)).
- `EfficientFrontier.get_most_diversified_portfolio()` retries failed solves
  from feasible weights and checks the returned portfolio. It distinguishes
  proven infeasible targets from unresolved solver failures. Regression tests
  cover `EfficientFrontier.mdp_points` and the global MDP marker on the recorded
  MOEX and LSE returns ([#158](https://github.com/mbk-dev/okama/issues/158)).
- `AssetList` and `EfficientFrontier` report an unavailable exchange-rate
  symbol through `SymbolNotFoundError`, with the source asset and requested
  currency when the lookup is for a conversion
  ([#167](https://github.com/mbk-dev/okama/issues/167)).
- `PortfolioDCF.find_the_largest_withdrawals_size()` records optimization
  attempts without deprecated pandas row insertion. Scalar
  `PortfolioDCF.wealth_index()` and `PortfolioDCF.cash_flow_ts()` calculations
  preserve their monthly period indexes
  ([#138](https://github.com/mbk-dev/okama/issues/138),
  [#156](https://github.com/mbk-dev/okama/issues/156)).
- `AssetList.dividend_paying_years` and `AssetList.dividend_growing_years` preserve
  annual period indexes and dividend streaks without pandas migration warnings.
  `Rate.describe()` and `Inflation.describe()` preserve the dates of extrema
  across pandas versions
  ([#138](https://github.com/mbk-dev/okama/issues/138),
  [#156](https://github.com/mbk-dev/okama/issues/156)).

### Tests and documentation

- Verify the exact string dtype of empty event series returned by
  `Rebalance.wealth_ts()` ([#153](https://github.com/mbk-dev/okama/issues/153)).
- Update the implementation and reproduction links in the frontier and
  calendar batching reports.
- GitHub Actions builds and validates the wheel and source distribution from
  the exact commit under test. Automatic source audits run Gitleaks, and the
  full audit remains available by manual dispatch.

## [4.0.1] - 2026-10-26

This patch release focuses on CPU calculation speed, reusable numerical preparation and bounded caches. The accelerated paths preserve financial formulas, return shapes and supported fallbacks; equivalence checks use explicit numerical tolerances.

### Performance highlights

Representative complete-call medians from the linked optimization reports:

| Public calculation | Measured workload | Before → after | Gain |
|---|---|---:|---:|
| `EfficientFrontier.get_monte_carlo()` | 252 months, 3 assets, 8,192 portfolios, yearly rebalancing | 19.795 s → 65.835 ms | 300.7× |
| `EfficientFrontier.get_grid_portfolios()` | Same history, 5,151 portfolios | 12.578 s → 30.520 ms | 412.1× |
| `EfficientFrontierSingle.get_monte_carlo()` | 252 months, 3 assets, 8,192 portfolios, mean return | 3.347 s → 18.535 ms | 180.6× |
| `AssetList.get_rolling_cagr()` | 600 months, 16 assets, 60-month window | 253.667 ms → 1.129 ms | 224.6× |
| `PortfolioDCF.wealth_index()` | 600-month history, monthly indexation | 101.557 ms → 4.290 ms | 23.7× |
| `PortfolioDCF.monte_carlo_wealth()` + `monte_carlo_cash_flow()` | 360 months, 8,192 simulations, complete cold pair | 692.072 ms → 99.792 ms | 6.9× |
| `PortfolioDCF.monte_carlo_irr()` | Same simulations, no intermediate payments, cold call | 698.126 ms → 85.190 ms | 8.2× |
| `EfficientFrontier.plot_pair_ef()` | 4 assets / 6 pairs, 120 months, 12 points | 3.689 s → 0.874 s first / 11.2 ms repeat | 4.2× first / 328× repeat |

The reports measure separate optimization stages on a Ryzen 7 8845H CPU; their baselines and dependency versions differ by experiment. Ratios are workload-specific and must not be multiplied. Pairwise repeat figures require unchanged inputs and a populated pair-table cache. Offline calculations exclude network acquisition and browser rendering.

- [Frontier CPU batching](docs/performance/frontier-cpu-batching.md) and [calendar batching](docs/performance/calendar-batching.md).
- [Statistics and rolling calculations](docs/performance/statistics-performance.md).
- [PortfolioDCF / MonteCarlo results, fallbacks and memory costs](docs/performance/dcf-mc-acceleration.md).
- [Pairwise frontier preparation and cache measurements](docs/performance/pair-frontier-acceleration.md).
- [Full measurement summary](docs/performance/acceleration-summary.md), including dividend preparation, conditional rebalancing, API reuse and smaller workloads.

### Changed

- Accelerate `PortfolioDCF.wealth_index()`, `cash_flow_ts()`,
  `wealth_index_fv_with_assets`, Monte Carlo wealth/cash-flow/survival calculations,
  and conventional `monte_carlo_irr()` using guarded array operations and shared results.
- Reuse distribution fitting and derived CAGR in `MonteCarlo.backtesting_error()`,
  `percentile_distribution_cagr()` and `percentile_inverse_cagr()`; batch bootstrap
  tail statistics in `MonteCarlo.plot_qq()`. Detect mutations of cached return inputs.
- Preserve Monte Carlo caches after `PortfolioDCF.plot_forecast_monte_carlo(backtest=False)`.
- Migrate development environments, CI, packaging and release commands from Poetry
  to uv; keep Python 3.11–3.14 support and pip installation of the library.
- Make the [Jupyter examples](examples/README.md) preserve the local editable
  installation while retaining package installation in Google Colab.
- Require patched minimum versions of Pillow, certifi and urllib3 at runtime,
  and of affected notebook, documentation and development tools in their groups
  ([dependency advisory ledger](docs/security/dependency-alerts-2026-10-26.md)).

### Fixed

- `search()` treats namespace-scoped queries as literal case-insensitive text,
  including brackets, parentheses and dots (#131).
- `Rebalance.wealth_ts()` uses explicit string event values and monthly period
  indexes, including empty events and conditional rebalancing (#133).
- `EfficientFrontier.ef_points` selects feasible CAGR endpoints under restrictive
  weight bounds for both full-frontier modes, including asymmetric bounds (#132).
- Invalidate cash-flow caches when `PortfolioDCF.discount_rate` changes so extra
  payments are recalculated at the new rate.

### Added

- `Asset` emits `MissingDistributionsWarning` when TPAY.MOEX, FLOW.MOEX or
  AKIE.MOEX has an empty API distribution history. This is a temporary data-quality
  warning; underlying payout and total-return remediation remains open (#125).

## [4.0.0] - 2026-10-09

A major release that makes financial-plan inputs explicit and lets cash-flow
searches reuse one set of simulated returns. `TimeSeriesStrategy` now treats
forecast dictionary amounts as nominal payments by default; pass
`time_series_discounted_values=False` to retain the previous compounding.
`FinPlan` validates stage calendars, and `Asset` gains scalar CAGR and checked
monthly-price accessors.

### Added

- `Asset.get_cagr(period=None, real=False)` returns the annualized return of a
  single asset over its full history or a trailing number of years, optionally
  adjusted for inflation in the asset's currency.
- `Asset.get_close_monthly(month)` looks up a monthly closing price and names
  the requested month and available range when the month is unavailable.
- `FinPlan.stage_month_indices` exposes each forecast stage's calendar.
  `FinPlan.draw_return_paths()` and `FinPlan.run_monte_carlo(return_paths=...)`
  let several cash-flow variants reuse the same simulated returns.
- `FinPlan` accepts an optional `t0` to check the intended forecast start against
  every stage portfolio's `last_date`.

### Changed

- **Breaking.** `TimeSeriesStrategy.time_series_discounted_values` defaults to
  `True`: Monte Carlo forecasts use supplied amounts verbatim as nominal cash
  flows. Pass `False` explicitly to retain the previous default, which compounds
  amounts from today's money using `discount_rate`. In a historical backtest,
  `True` compounds the supplied amounts and `False` uses them verbatim; choose
  the flag explicitly when the same ledger is used in both modes.
- `IndexationStrategy.amount` accepts withdrawals larger than the strategy's
  own `initial_investment`. A `FinPlan` uses its plan-level opening balance;
  the simulation determines whether subsequent withdrawals can be funded.

### Fixed

- `FinPlan.plot_forecast_monte_carlo` has a self-contained documentation example
  that constructs the portfolio and plan before plotting.
- `FinPlan` reports inconsistent stage portfolio end dates and rejects
  `TimeSeriesStrategy.time_series_dic` keys outside their owning stage's range
  when running the selected forecast or historical backtest.
- `FinPlan.discount_rate` logs the effective rate when selecting its automatic
  inflation or default fallback.
- `AssetList` warns when inflation availability shortens an explicitly
  requested `last_date`. `AssetList.get_cagr` documents the common measurement
  window and inflation column; use `inflation=False` for the full nominal window.
- `FinPlan.monte_carlo_wealth` explains the cumulative meaning of positive
  balances after ruin masking, and `FinPlan.monte_carlo_cash_flow` documents
  `remove_if_wealth_index_negative=False` for checking the raw modeled flows.

## [3.0.0] - 2026-08

A feature release built around one idea: a financial plan is a sequence of
portfolios, not a single one. `FinPlan` chains stages so that the terminal
balance of each stage becomes the starting balance of the next — per Monte
Carlo scenario, not per percentile — which is what lets a retirement stage be
funded by whatever the accumulation stage actually produced. Cash-flow
strategies keep their time base across stage boundaries: indexation, extra
cash-flow compounding, Vanguard dynamic spending and the drawdown-triggered
withdrawal cut all count months from the start of the plan rather than
restarting at every stage. See
[examples/04 investment portfolios with DCF.ipynb](examples/04%20investment%20portfolios%20with%20DCF.ipynb)
for the single-portfolio cash-flow workflow this release generalizes.

### Added

- `FinPlan` and `FinPlanStage`: a financial plan modelled as a sequence of
  portfolio stages. The terminal balance of each stage becomes the starting
  balance of the next, per Monte Carlo scenario, so a retirement is funded by
  whatever the accumulation stage produced. Plan-level methods:
  `FinPlan.monte_carlo_wealth`, `FinPlan.monte_carlo_cash_flow`,
  `FinPlan.monte_carlo_survival_period`, `FinPlan.monte_carlo_irr`,
  `FinPlan.probability_of_success`, `FinPlan.balance_percentiles`,
  `FinPlan.plot_forecast_monte_carlo`, and the calendar-history backtest
  `FinPlan.wealth_index` / `FinPlan.cash_flow_ts`.
- `okama.portfolios.mc.generate_returns_ts` and
  `okama.portfolios.mc.resolve_distribution_parameters`: pure functions for
  drawing Monte Carlo returns, extracted from `MonteCarlo`.

### Changed

- `dcf_calculations._simulate_paths_mc` accepts `initial_balance`,
  `month_offset` and `task`. Defaults reproduce the previous behaviour, so
  `Portfolio.dcf` is unaffected.

## [2.4.0] - 2026-08

A breaking release with a single theme: `tracking_error()` now computes the tracking
error as the CFA curriculum defines it. The previous default mixed two measures the
curriculum deliberately keeps apart — how far a fund lags its benchmark (tracking
difference) and how unstable that lag is (tracking error) — so the same symbols over
the same period return a different number after this upgrade. See
[examples/02 index funds perfomance.ipynb](examples/02%20index%20funds%20perfomance.ipynb)
for the index-fund comparison workflow these methods serve. The release also fixes a
stale `Portfolio.assets_weights` mapping.

### Changed

- **Breaking.** `tracking_error()` now returns the sample standard deviation of the
  return differences around their mean (Bessel's correction), annualized by
  `sqrt(12)` — the tracking error as defined by the CFA curriculum (CFA Level II,
  2019, V6, eq. 8; CFA Level I, 2025, V9 Portfolio Management, footnote 3). The
  previous default was the uncentered root-mean-square of the differences, which
  folded the systematic lag behind the benchmark (the tracking difference) into the
  result: `TE_rms² = (N-1)/N · TE_std² + mean(d)²`. The same symbols over the same
  period therefore return a different number than in 2.3.1 and earlier — usually
  lower, since the lag term drops out, though marginally higher for a fund whose lag
  is smaller than `TE_std / sqrt(N)`, where the uncentered formula's division by `N`
  instead of `N-1` dominates. Affects `helpers.Index.tracking_error`,
  `AssetList.tracking_error` and `Portfolio.tracking_error` (#97).

### Removed

- **Breaking.** The `method` parameter of `helpers.Index.tracking_error`,
  `AssetList.tracking_error` and `Portfolio.tracking_error`. Tracking error now has a
  single definition, so `method="rms"` and `method="std"` (both added in 2.2.2) are
  gone — passing `method=` raises `TypeError`. Code that asked for `method="std"`
  keeps its values by simply dropping the argument; code that relied on the `"rms"`
  values has to compute them itself, as the mixture of tracking difference and
  tracking error that it is.

### Fixed

- `Portfolio.assets_weights` (the symbol → weight mapping) was built once in the
  constructor and never refreshed by the `weights` setter, so after
  `pf.weights = [...]` the public attribute kept reporting the weights the
  portfolio was created with. It is now rebuilt whenever `weights` is assigned.
- `requirements.txt` capped `arch < 8.0.0` and `statsmodels < 0.15.0` while
  `pyproject.toml` had dropped both upper bounds, so the file forbade the very
  versions the release is tested against (`arch` 8.0.0). It mirrors the
  `pyproject.toml` constraints again.

## [2.3.1] - 2026-08

A hotfix release. `import okama` raised `TypeError` on Python 3.11, 3.12 and 3.13 —
every supported version except 3.14 — which made releases v2.2.3, v2.2.4 and v2.3.0
unusable for most users. The release also adds a continuous integration test matrix
so this class of breakage cannot reach PyPI again.

### Fixed

- `Frame.get_portfolio_mean_return()` and `Frame.get_portfolio_risk()` annotated their
  `weights` parameter as `list | np.array`. `np.array` is a factory function rather than
  a type, so the PEP 604 `|` operator raised
  `TypeError: unsupported operand type(s) for |: 'type' and 'builtin_function_or_method'`.
  Python evaluates annotations eagerly before 3.14, so the error was raised while
  importing `okama.common.helpers.helpers` and broke `import okama` outright on
  Python 3.11–3.13. Python 3.14 defers annotation evaluation (PEP 649), which is why the
  bug stayed invisible during development. Both annotations now use `np.ndarray`.
  Reported and fixed by [@nervgh](https://github.com/nervgh) in
  [#95](https://github.com/mbk-dev/okama/pull/95).

### Tooling

- The unit test suite now runs in CI on every supported Python version (3.11, 3.12, 3.13,
  3.14) on each push and pull request. Previously only ruff and CodeQL ran automatically,
  and no test was ever executed on the minimum supported Python — which is how the import
  failure above shipped through three releases.
- The release workflow now requires a full unit-test run on the minimum supported Python
  before any version bump.

## [2.3.0] - 2026-07

Adds native-language ("local") asset names as a first-class labelling option
across assets, lists, plots, tables and namespace search, so charts and reports
can show, for example, `Сбербанк` or `贵州茅台` instead of only the Latin ticker
or English name. The release also hardens the `EfficientFrontier` parallel
optimizer against a nested process-count explosion and fixes the
`Portfolio.okamaio_link` URL format. Dependencies were refreshed in the lock file.

### Added

- `Asset` now exposes a `local_name` attribute (native-language name, `None` when
  the data provider has none) and stores the raw provider payload on `Asset.info`.
- `AssetList` gained a `local_names` mapping (symbol → native name, falling back
  to the English name when a native one is missing) and an internal
  `_asset_labels` resolver shared by the labelling call sites.
- Native names can be selected as a label mode wherever ticker/name labels were
  already available:
  - `AssetList.plot_assets` and `AssetList.describe` accept
    `tickers="local_names"` (in addition to `"tickers"` / `"names"`), keeping the
    legacy `ticker_names` boolean working.
  - `EfficientFrontier` and `EfficientFrontierSingle` gained a `labels` mode
    selector (`labels` / `labels_are_tickers` properties) while still accepting
    the legacy `ticker_names` constructor argument.
  - The `Portfolio.table` assets table adds a "local name" column when at least
    one member has a native name.
- `okama.search` (namespace search) now also matches against the native
  `local_name` column, so a query like `Сбербанк` finds the asset.

### Fixed

- `EfficientFrontier` parallel optimization no longer multiplies worker processes
  in a nested parallel context (issue #94). The new `okama.settings.resolve_n_jobs`
  helper clamps joblib `n_jobs` to a single worker when already inside a parallel
  context — a `pytest-xdist` worker (`PYTEST_XDIST_WORKER` set) or an active joblib
  pool (backend nesting level above zero) — otherwise honouring the `OKAMA_N_JOBS`
  environment variable (default `-1`, all cores). This prevents the multiplicative
  `N x N` process explosion (observed as ~480 `loky` workers saturating RAM/swap)
  when `pytest-xdist` test workers each opened a full `loky` pool.
- `Portfolio.okamaio_link` now generates a URL matching the okama.io/portfolio
  query-string format. Previously the link carried parameters the page never read
  (a duplicate `rebalancing_period` and `rebalancing_abs_deviation` /
  `rebalancing_rel_deviation`), so the rebalancing deviations were silently
  dropped on open. Dates now use the site-wide `YYYY-MM` format instead of
  `YYYY-MM-DD`, weights lose the trailing `.0`, and the rebalancing deviations are
  emitted as `abs_dev` / `rel_dev` percentages (0-100) instead of fractions.

### Docs

- Fixed reStructuredText "Unexpected indentation" errors in the `describe`
  docstrings of `MacroABC` / `Inflation` (`okama/macro.py`) and the `cvar_t` /
  `cvar_lognorm` docstrings in `okama/helpers/tails.py`, so the Sphinx build no
  longer emits those errors.
- Documented that rendering native (`local_names`) labels in CJK scripts needs a
  CJK-capable Matplotlib font, and that namespace search also matches native names.

## [2.2.4] - 2026-07

Fixes the Most Diversified Portfolios line (`EfficientFrontier.mdp_points`)
failing at its leftmost point — the same single-asset frontier-corner class of
failure fixed for the efficient frontier itself in 2.2.3.

### Fixed

- `EfficientFrontier.get_most_diversified_portfolio` (rebalanced/multi-period)
  raised `RuntimeError` at the leftmost point of the Most Diversified Portfolios
  line (`mdp_points`), where the target CAGR equals the minimum-CAGR asset's own
  CAGR: there the 100% single-asset portfolio is the only feasible point
  (diversification ratio 1) and SLSQP from the equal-weights start could not reach
  it, aborting the whole line. The method now falls back to the deterministic
  single-asset corner portfolio (the error-message typo "where" → "were" was also
  fixed).

## [2.2.3] - 2026-07

Fixes two efficient-frontier failures where the risk optimizer could not reach a
single-asset corner point — the leftmost (minimum-CAGR) point of the rebalanced
`EfficientFrontier` and the maximum-return point of `EfficientFrontierSingle` — so
both frontiers are drawn for the affected asset sets instead of raising a
`RuntimeError`. The second failure surfaced with the stricter SLSQP solver in
scipy 1.18.

### Fixed

- `EfficientFrontier.minimize_risk` (rebalanced/multi-period frontier) raised
  `RuntimeError: No solution found for target CAGR value: ...` at the leftmost
  frontier point when the target CAGR equalled the minimum-CAGR asset's own CAGR
  and SLSQP failed to converge to that single-asset vertex from the multi-start
  initial guesses. The method now falls back to the deterministic single-asset
  corner portfolio (mirroring the existing guard in `_maximize_risk`), so the
  efficient frontier is drawn for such asset sets instead of failing.
- `EfficientFrontierSingle.minimize_risk` (single-period frontier) raised
  `RuntimeError: No solutions were found` at the maximum-return frontier point
  when the target return equalled a single asset's own mean return and SLSQP
  failed to converge to that single-asset vertex from the equal-weights start
  (surfaced by the stricter SLSQP in scipy 1.18). The method now falls back to
  the deterministic single-asset corner portfolio, so `EfficientFrontierSingle.ef_points`
  is drawn for such asset sets instead of failing.

## [2.2.2] - 2026-06

Adds new analytics — ex-post tracking error for `Portfolio` and an RMS/std
`method` switch for tracking error across `Index`, `AssetList`, and `Portfolio`,
plus inflation-adjusted and price-only drawdown views — and fixes the
`maintain_balance` goals of `find_the_largest_withdrawals_size()` together with
duplicated efficient-frontier points under a thread backend.

### Added

- `Portfolio.tracking_error(benchmark, rolling_window, method)` — ex-post
  tracking error of a portfolio against a benchmark (#61). The benchmark may be
  a string ticker or an asset-like object (`Asset`, `Portfolio`); the method
  delegates to `AssetList`.
- `method` parameter for `AssetList.tracking_error` and the underlying
  `helpers.Index.tracking_error`: `"rms"` (default, legacy uncentered
  root-mean-square) or `"std"` (centered sample standard deviation with
  Bessel's correction).
- `AssetList.real_drawdowns` and `Portfolio.real_drawdowns` — drawdowns of the
  inflation-adjusted wealth index, exposing purchasing-power losses hidden by
  nominal growth (requires `inflation=True`) (#51).
- `AssetList.price_drawdowns` and `Portfolio.price_drawdowns` — drawdowns based
  on close prices not adjusted for dividends, which can differ markedly from the
  total-return `drawdowns` for high-dividend assets (#44).

### Fixed

- `PortfolioDCF.find_the_largest_withdrawals_size()` raised
  `ValueError: target_survival_period must be less than Monte Carlo simulation period`
  for the `maintain_balance_pv` and `maintain_balance_fv` goals on any Monte
  Carlo period ≤ 27, even though those goals never use `target_survival_period`
  and the caller never passed it (#90). The parameter is now validated only for
  the `survival_period` goal.
- `EfficientFrontier.ef_points` produced duplicated right-part points under a
  thread-based joblib backend, because the right-part worker both appended its
  row to the shared list and returned it (#86). The worker now only returns the
  row, matching the left-part worker.
- `Frame.kstest_series` (used by `kstest_for_all_distributions` and the
  distribution-fit properties of `AssetList` / `Portfolio`) raised
  `TypeError: ndtr() takes from 1 to 2 positional arguments but 3 were given`
  with scipy 1.18.0 on Python ≥ 3.12, which routes the named-distribution
  `kstest(..., "norm", args=...)` call through the `ndtr` ufunc. The
  Kolmogorov–Smirnov test now passes a frozen-distribution CDF, which is
  numerically equivalent and compatible with scipy 1.17 and 1.18.

### Docs

- Clarified that `tracking_error` values are decimal fractions, not percentages.
- `PortfolioDCF.find_the_largest_withdrawals_size()` docstring now notes that
  `IndexationStrategy` / `PercentageStrategy` subclasses (e.g.
  `CutWithdrawalsIfDrawdown`, `VanguardDynamicSpending`) are supported.

## [2.2.1] - 2026-06

Fixes the multi-period Efficient Frontier around single-asset corner points —
the right part of the frontier now always terminates at the corner asset
(no dominated "hook", no silently missing right part, pairwise frontiers reach
the asset dots) — and removes pandas 3 deprecation warnings.

### Fixed

- `EfficientFrontier.ef_points` drew a dominated hook near the max-CAGR corner
  (#84): SLSQP started exactly at the optimal vertex of the bounds fails
  spuriously, and the fallback start converged to an interior local maximum.
  `EfficientFrontier._maximize_risk()` now keeps the better of the optimizer
  result and the 100% single-asset portfolio whenever the target CAGR equals an
  asset's own CAGR, so the right part of the frontier ends exactly at the
  corner asset with monotonically increasing risk.
- The right part of `EfficientFrontier.ef_points` could silently disappear
  together with its corner point when the right CAGR span was much narrower
  than the left one (the point-count formula produced an empty target range).
- Pairwise efficient frontiers (`EfficientFrontier.plot_pair_ef()`) stopped
  short of the asset point when the best rebalanced mix beat the asset by less
  than 1% of CAGR (#87). An asset is now considered to be the global max-CAGR
  point only when both its CAGR and its risk match it, and a narrow-but-real
  right CAGR span is drawn instead of being treated as degenerate.
- `EfficientFrontier.plot_pair_ef()` ignored the parent's
  `rebalancing_strategy`, always computing pair frontiers with the default
  yearly rebalancing.
- `Pandas4Warning` on pandas 3 (#85): dropped the deprecated `copy` keyword in
  `symbols_in_namespace()` and `Index.rolling_fn()` (slated for removal in
  pandas 4.0).

### Changed

- The `EfficientFrontier.ef_points` target grid now samples every asset's CAGR
  lying inside the range (previously only the minimum-variance asset's), so the
  frontier polyline passes exactly through single-asset points on the boundary.
  The number of rows in `ef_points` / `mdp_points` can therefore slightly
  exceed `n_points`.

### Docs

- README refreshed: fixed broken images on PyPI, added a hero image, an MCP
  server section and a uv install option.

## [2.2.0] - 2026-06

Makes Monte Carlo cash-flow simulations dramatically faster (vectorized wealth
and cash-flow engines, a Brent-based withdrawal solver — three to four orders
of magnitude per simulation), adds money-weighted IRR (MWRR) for portfolio
cash flows — both on historical data and across Monte Carlo forecast paths —
makes the Monte Carlo return draw cached and reproducible, and fixes three
cash-flow calculation bugs.

### Added
- `Portfolio.dcf.irr()` (`PortfolioDCF.irr`) — nominal annualized money-weighted
  internal rate of return (IRR/MWRR) of the portfolio cash flow over the full
  historical period, honoring the configured `CashFlow` strategy
  (`IndexationStrategy`, `PercentageStrategy`, `VanguardDynamicSpending`,
  `CutWithdrawalsIfDrawdown`, `TimeSeriesStrategy`). With no intermediate cash
  flows it equals `Portfolio.get_cagr()` for the period.
- `Portfolio.dcf.monte_carlo_irr()` (`PortfolioDCF.monte_carlo_irr`) — the
  distribution (`pandas.Series`) of per-path money-weighted IRRs across Monte
  Carlo forecast paths, the forward-looking counterpart of `PortfolioDCF.irr`.
- `irr_of_cashflow_matrix()` in `okama.portfolios.dcf_calculations` — a
  vectorized Newton solver (analytic derivative, `scipy.optimize.brentq`
  fallback) computing IRR for an `(n_periods, n_series)` cash-flow matrix in one
  pass; shared by both `PortfolioDCF.irr` and `PortfolioDCF.monte_carlo_irr`.
- `seed` parameter for reproducible Monte Carlo draws: `MonteCarlo.seed` and the
  new `seed` argument of `PortfolioDCF.set_mc_parameters()`.

### Changed
- The Monte Carlo return draw (`MonteCarlo.monte_carlo_returns_ts`) is now
  generated once and cached — shared by `PortfolioDCF.monte_carlo_wealth`,
  `monte_carlo_cash_flow`, `monte_carlo_survival_period`, `monte_carlo_irr` and
  the CAGR-distribution methods — so all of them see one consistent scenario set
  (previously each access regenerated fresh randomness). The cache is invalidated
  when any Monte Carlo parameter changes (`distribution`,
  `distribution_parameters`, `period`, `mc_number`, `seed`). As a consequence,
  unseeded results of `PortfolioDCF.find_the_largest_withdrawals_size()` and of
  the CAGR-distribution methods shift versus 2.1.1: the bisection in
  `find_the_largest_withdrawals_size` now evaluates every candidate against the
  same scenario set (removing the sampling noise that previously broke its
  monotonicity). Use `set_mc_parameters(..., seed=...)` for reproducible runs.
- `Portfolio.dcf.find_the_largest_withdrawals_size()` is faster: the bisection
  search is replaced with Brent's method (`scipy.optimize.brentq`) on a signed
  goal residual, and both ends of `withdrawals_range` are checked first so the
  solver exits after 1–2 Monte Carlo simulations when the solution lies outside
  the range. The public signature, the `Result` shape and the stopping rule
  (`error_rel < tolerance_rel`) are unchanged; `iter_max` now caps objective
  evaluations (Monte Carlo simulations), including the two range-end checks, so
  the history of intermediate attempts in `Result.solutions` differs from the
  former bisection midpoints. `iter_max` values below 1 are now rejected with a
  `ValueError`.
- Monte Carlo wealth simulation is vectorized: `Portfolio.dcf.monte_carlo_wealth()`
  and everything built on it (`monte_carlo_survival_period()`,
  `plot_forecast_monte_carlo()`,
  `find_the_largest_withdrawals_size()`) now computes all
  random paths in one pass (`get_wealth_indexes_fv_with_cashflow_mc` in
  `okama.portfolios.dcf_calculations`) instead of a per-path pandas `apply`.
  Results are unchanged (pinned by an equivalence-test grid across strategies,
  frequencies and extra cash flows); measured speedup of one full simulation is
  three to four orders of magnitude (×1400 for yearly and ×6800 for monthly
  withdrawal frequencies on 1,000 paths × 30 years). The negative-balance
  masking and the survival-date scan are vectorized as well.
- Monte Carlo cash-flow simulation is vectorized as well:
  `Portfolio.dcf.monte_carlo_cash_flow()` builds its cache with the new
  `get_cash_flow_fv_mc` (one pass for all paths, sharing a core with the
  wealth engine), and `Portfolio.dcf.monte_carlo_irr()` now consumes the
  shared `monte_carlo_wealth`/`monte_carlo_cash_flow` caches instead of two
  per-path computations (measured end-to-end speedup of `monte_carlo_irr()`:
  ×488 on 1,000 paths × 30 years).

### Fixed
- `PortfolioDCF.monte_carlo_cash_flow()` with `remove_if_wealth_index_negative=True`
  previously masked a cash-flow draw against a wealth-index draw generated from
  *different* randomness; with the shared cached draw the depletion mask is now
  consistent per path.
- In periodic-frequency simulations, the first month of a period containing
  extra cash flows (`time_series`) skipped its return in
  `get_wealth_indexes_fv_with_cashflow` (and additionally skipped the cash
  flow in `get_cash_flow_fv` balance tracking). The recursion is now uniform
  for every month; wealth indexes and cash flow series with extra cash flows
  at `year`/`half-year`/`quarter` frequencies change accordingly (#81).
- `VanguardDynamicSpending` `floor_ceiling` limits never bound in wealth-index
  calculations (`wealth_index`, `monte_carlo_wealth` and everything built on
  them): the previous withdrawal was always reported as 0. Wealth indexes for
  VDS strategies with `floor_ceiling` change accordingly and are now
  consistent with `cash_flow_ts` (#82).
- `VanguardDynamicSpending.__init__` bypassed the validating setters for
  `floor_ceiling`, `min_max_annual_withdrawals` and `adjust_min_max`, so
  out-of-contract limits (e.g. a non-negative floor or `min > max`) were
  silently accepted at construction. The constructor now routes through the
  public setters, and both limit setters accept `None` (meaning "limit
  disabled") so the documented defaults remain valid (#83).

### Security
- Dependency floor `idna >= 3.15` to close CVE-2026-45409.

### Docs
- New "IRR — money-weighted return" section in the
  [04 investment portfolios with DCF](https://github.com/mbk-dev/okama/blob/master/examples/04%20investment%20portfolios%20with%20DCF.ipynb)
  notebook demonstrating `Portfolio.dcf.irr()` and
  `Portfolio.dcf.monte_carlo_irr()`.
- The `find_the_largest_withdrawals_size()` docstring example now shows a real,
  seeded solver run (range-end checks followed by Brent steps).

## [2.1.1] - 2026-05

Adds systematic (grid-based) enumeration of portfolio weights on the efficient
frontier as a deterministic alternative to Monte-Carlo sampling, and enriches
the frontier sampling outputs with per-asset weight columns.

### Added
- `EfficientFrontier.get_grid_portfolios()` (multi-period, rebalanced) and
  `EfficientFrontierSingle.get_grid_portfolios()` (single-period) enumerate all
  portfolios whose weights lie on a fixed percentage grid (`step`, default
  `0.10`), respecting per-asset `bounds`. This complements the random
  `get_monte_carlo()` with a reproducible, exhaustive sampling of the
  feasible region.
- `Float.get_grid_weights()` helper in `okama.common.helpers` — a reusable
  generator of all weight vectors summing to 1.0 on a given grid step, honoring
  per-asset bounds. The `step` is validated to lie in `[0.01, 1.0]` and to
  divide 1.0 evenly.
- Per-asset weight columns in the outputs of
  `EfficientFrontier.get_monte_carlo()` and
  `EfficientFrontier.get_grid_portfolios()` (multi-period), matching the
  column layout already produced by `EfficientFrontierSingle.get_monte_carlo()`.

### Tooling
- Pinned `sphinx < 9` for the docs build: the Sphinx 9.x autodoc rewrite raises
  `ValueError: The truth value of a DataFrame is ambiguous` on pandas
  DataFrame class attributes (e.g. in `okama.common.make_asset_list`).
- Bumped the pre-commit `ruff` hook to `v0.15.14` to match the poetry/CI ruff
  version, so it stops re-applying fixes the project ruff already suppresses
  via `# noqa: UP0xx` comments.

## [2.1.0] - 2026-05

Feature release that switches `get_cagr` and `get_cumulative_return` to an
expanding-window definition, makes the okama API endpoint configurable via
environment variables, and ships a batch of correctness fixes across the
helpers, frontier, DCF, macro, and plotting layers.

### Changed
- `AssetList.get_cumulative_return()` and `Portfolio.get_cumulative_return()`
  now return an **expanding** cumulative return series instead of a single
  end-of-period scalar. Notebook
  [03 investment portfolios.ipynb](examples/03%20investment%20portfolios.ipynb)
  updated accordingly.
- `AssetList.get_cagr()` and `Portfolio.get_cagr()` now compute CAGR on an
  expanding window, consistent with `get_cumulative_return()`.

### Added
- Configurable API base URL and request timeout via environment variables
  (`OKAMA_API_URL`, `OKAMA_API_TIMEOUT`) in `okama.settings` and
  `okama.api.api_methods`.

### Fixed
- `Frame.get_semideviation()` (in `okama.common.helpers`) now uses the sample
  mean of returns instead of the population mean, restoring the standard
  semideviation definition; propagated through `AssetList` and `Portfolio`
  consumers.
- `AssetList.recovery_periods` is robust to a `last_date` that is not on a
  month start.
- `EfficientFrontier` / `EfficientFrontierReb` (single- and multi-period
  variants) now raise `RuntimeError` on failed SLSQP optimisation instead of
  silently returning invalid weights.
- `AssetList.plot_assets()` / `Portfolio.plot_assets()` autoscale no longer
  passes the invalid `axis="year"` argument.
- `Inflation.cumulative_inflation` (in `okama.macro`) uses `.iloc[-1]` instead
  of positional `[-1]`, fixing a pandas FutureWarning / lookup bug.
- `PortfolioDCF` discount-rate attribute renamed from the misspelled
  `monlthly_discount_rate` to `monthly_discount_rate`
  (`okama.portfolios.dcf`, `okama.portfolios.dcf_calculations`).
- Helpers producing NaN rows now use `np.nan` in `dict.fromkeys(...)` so
  resulting DataFrames keep float dtype (`okama.common.helpers`,
  consumed by `AssetList` and `Portfolio`).

### Removed
- Dead `Portfolio._clear_cf_cache` method.

### Tooling
- Enabled ruff `UP` (pyupgrade) rules and applied auto-fixes across
  `okama.common.helpers`, `okama.common.helpers.rebalancing`,
  `okama.portfolios.dcf`, and notebook
  [11 rebalancing portfolio.ipynb](examples/11%20rebalancing%20portfolio.ipynb).
- Aligned declared supported Python versions with the `pyproject.toml`
  minimum; `AGENTS.md` now mandates a TDD workflow for production code
  changes.
- `.gitignore` excludes `.env`.

## [2.0.1] - 2026-04

Maintenance-focused release that improves compatibility with `pandas` 3.x and Python 3.14,
refines `PortfolioDCF` cash flow calculations, and makes several plotting and sharing APIs
easier to integrate.

### Added
- `pandas` 3.x and Python 3.14 support across `Asset`, `AssetList`, `Portfolio`,
  `PortfolioDCF`, `MacroABC`, `Rebalance`, and related helpers.
- `PortfolioDCF.plot_forecast_monte_carlo()`, `MonteCarlo.plot_qq()`, and
  `MonteCarlo.plot_hist_fit()` now return matplotlib `Axes` objects.
- `Portfolio.plot_assets()` and `EfficientFrontier.plot_assets()` accept extra
  `matplotlib.pyplot.scatter()` keyword arguments.
- `Portfolio.okamaio_link` serializes the full `Rebalance` configuration
  (`period`, `abs_deviation`, `rel_deviation`).
- `AssetList.get_monthly_geometric_mean_return()` and
  `Portfolio.get_monthly_geometric_mean_return()` — direct monthly geometric
  mean return calculations.
- `EfficientFrontier` caches intermediate calculations to speed up repeated
  optimization runs.

### Fixed
- `PortfolioDCF.wealth_index()` and `PortfolioDCF.cash_flow_ts()` no longer apply
  reverse discounting in present-value mode.
- `PortfolioDCF.wealth_index(discounting="pv")` now discounts inflation correctly.
- `PortfolioDCF.find_the_largest_withdrawals_size()` fixed for Monte Carlo period
  validation; works correctly with `VanguardDynamicSpending` and
  `CutWithdrawalsIfDrawdown`.
- `PortfolioDCF.plot_forecast_monte_carlo()` no longer mutates
  `PortfolioDCF.cashflow_parameters`.
- `MonteCarlo` distribution fitting and plotting: float dtype handling and
  QQ/histogram compatibility.
- `EF._get_gmv_monthly` returns geometric mean (not arithmetic).
- First `Portfolio.ror` value was lost when rebalancing.
- `pandas` compatibility for `DataFrame.applymap()`, `pd.concat(..., copy=...)`,
  and updated `pd.Grouper` frequency aliases.

### Docs
- Updated notebooks: [04 investment portfolios with DCF.ipynb](examples/04%20investment%20portfolios%20with%20DCF.ipynb),
  [10 forecasting.ipynb](examples/10%20forecasting.ipynb),
  [11 rebalancing portfolio.ipynb](examples/11%20rebalancing%20portfolio.ipynb).
- Read the Docs navigation and API pages refreshed for `okama.search()` and
  `okama.symbols_in_namespace()`.
- README: added GitHub and pepy.tech download badges and refreshed the project
  roadmap.

### Tooling

- Migrated linting and formatting from `flake8` + `black` to `ruff check`,
  including GitHub workflows and contributor instructions in `AGENTS.md`.
- Added `.pre-commit-config.yaml` with ruff hooks.
- Added top-level `requirements.txt` mirroring runtime dependencies from
  `pyproject.toml`.
- Added this `CHANGELOG.md` following Keep a Changelog and Semantic Versioning.

## [2.0.0] - 2025-11-27

Major release focused on a rewritten efficient frontier, extended Monte Carlo
engine, and richer DCF cash flow strategies.

### Added
- New `EfficientFrontier` based on `EfficientFrontierReb`, using fast vectorized
  `Rebalance.wealth_ts_ef` / `return_ror_ts_ef` methods.
- `EfficientFrontierReb.get_tangency_portfolio()` and `plot_cml()`.
- Most Diversified Portfolio (MDP) in `EfficientFrontierReb`.
- `MonteCarlo` class: Monte Carlo methods moved from `Portfolio` into a dedicated
  class; parameters for `norm`, `lognorm`, and Student's *t* distributions; all
  distribution calculations consolidated in `tails.py`.
- New cash flow strategy `CutWithdrawalsIfDrawdown` (CWD, formerly CWID) and
  `VanguardDynamicSpending` (VDS) extensions (`adjust_min_max`,
  `adjust_floor_ceiling`, negative-percentage guard).
- `ListMaker.period_length` precision improvements; consistent use of
  `Asset.first_date` / `Asset.last_date`.
- HTTPS for the okama API with SSL verification.
- New `Portfolio.okamaio_link` URL format with full rebalancing-strategy
  parameters.
- Public `okama.search()`, `okama.symbols_in_namespace()`, and
  `okama.namespaces` with docstrings and Read the Docs pages.

### Changed
- `PortfolioDCF.find_the_largest_withdrawals_size()` refactored; no longer
  mutates `CashFlow` parameters.
- Rebalancing sped up by moving `pd.concat` out of the inner loop.
- Mean return for `Portfolio` uses `ror.mean()`.
- CWID renamed to CWD across cash flow strategies.

### Fixed
- DCF discount rate for short histories (< 12 months).
- `Portfolio.dcf.wealth_index(discounting="pv")` correctness.
- `mc._get_params_for_lognormal`, `_target_cagr_range_left`, and several VDS
  floor/ceiling and min/max edge cases.
- Pandas `FutureWarning` on `concat` with empty DataFrame during rebalancing.
- Annual arithmetic mean return compounding.

## [1.5.0] - 2025-06-24

- Feature and maintenance release preceding the 2.0 rewrite of the efficient
  frontier and Monte Carlo subsystems.

## [1.4.4] - 2024-10-10

## [1.4.3] - 2024-10-08

## [1.4.1] - 2024-07-05

## [1.4.0] - 2024-02-23

## [1.3.2] - 2023-12-11

## [1.3.1] - 2023-05-22

## [1.3.0] - 2023-05-02

## [1.2.4] - 2022-10-12

## [1.2.3] - 2022-08-10

## [1.2.2] - 2022-08-09

## [1.2.1] - 2022-07-13

## [1.2.0] - 2022-05-24

## [1.1.6] - 2022-04-15

## [1.1.5] - 2022-04-06

## [1.1.4] - 2022-03-30

## [1.1.3] - 2022-02-14

## [1.1.2] - 2022-01-28

## [1.1.1] - 2021-11-27

## [1.1.0] - 2021-10-11

## [1.0.3] - 2021-09-28

## [1.0.2] - 2021-09-26

## [1.0.1] - 2021-09-01

## [1.0.0] - 2021-08-16

First stable release.

## [0.99] - 2021-04-29

## [0.98] - 2021-03-19

## [0.97] - 2021-01-27

## [0.96] - 2021-01-26

## [0.95] - 2021-01-26

## [0.94] - 2021-01-20

## [0.93] - 2021-01-20

## [0.92] - 2021-01-04

## [0.91] - 2020-12-23
