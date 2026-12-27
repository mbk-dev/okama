# Standalone Monte Carlo simulations and cash flows

[Issue #243](https://github.com/mbk-dev/okama/issues/243) · Design for implementation against `dev` at `d19c24e`.

## Outcome

A user with a monthly return model can simulate paths offline, inspect CAGR percentiles and compare spending
or saving strategies on the same market scenarios. No tickers, portfolio, historical prices or inflation
series are required. A user with a portfolio keeps the existing `portfolio.dcf.mc` workflow, including fitting
missing parameters and backtesting.

## Approaches

The chosen API is the ordinary `MonteCarlo` constructor and an optional consumer, `PortfolioDCF(mc=mc)`.
A named factory could signal explicit inputs, but would introduce a second construction path. A separate
simulation class would duplicate the return cache and percentile interface. Putting cash-flow methods on
`MonteCarlo` would duplicate DCF responsibilities. Reusing `PortfolioDCF` gives each strategy comparison
its own results while the draw belongs to one simulation.

## Class relationships

```mermaid
classDiagram
    direction TB
    class Portfolio {
        +dcf
        +ror
        +last_date
    }
    class MonteCarlo {
        +distribution_parameters
        +period
        +mc_number
        +seed
        +monte_carlo_returns_ts
        +percentile_distribution_cagr()
        +percentile_inverse_cagr()
    }
    class PortfolioDCF {
        +discount_rate
        +set_mc_parameters()
        +monte_carlo_wealth()
        +monte_carlo_cash_flow()
        +monte_carlo_survival_period()
        +monte_carlo_irr()
    }
    class CashFlow {
        +initial_investment
        +frequency
        +extra_cashflow_ts
    }
    Portfolio "0..1" *-- "1" PortfolioDCF : dcf
    PortfolioDCF "0..*" --> "1" MonteCarlo : mc
    PortfolioDCF --> "0..1" CashFlow : cashflow_parameters
    CashFlow <|-- IndexationStrategy
    CashFlow <|-- PercentageStrategy
    CashFlow <|-- TimeSeriesStrategy
    IndexationStrategy <|-- CutWithdrawalsIfDrawdown
    PercentageStrategy <|-- VanguardDynamicSpending
```

A portfolio creates its own DCF and simulation. A standalone simulation also works alone.
Any number of standalone DCFs can use that same simulation, each with its own strategy,
discount rate and cached results. The open triangle points to the base class.

## Public example

```python
import okama as ok

mc = ok.MonteCarlo(
    distribution="norm",
    distribution_parameters=(0.005, 0.03),
    start="2027-01",
    period=1,
    mc_number=3,
    seed=42,
)
returns = mc.monte_carlo_returns_ts
percentiles = mc.percentile_distribution_cagr([5, 50, 95])

drawdown = ok.PortfolioDCF(mc=mc, discount_rate=0.04)
drawdown.cashflow_parameters = ok.IndexationStrategy(
    initial_investment=1_000, frequency="month", amount=-10, indexation=0.02,
)
saving = ok.PortfolioDCF(mc=mc, discount_rate=0.04)
saving.cashflow_parameters = ok.PercentageStrategy(
    initial_investment=1_000, frequency="month", percentage=0.12,
)
balances = drawdown.monte_carlo_wealth(discounting="fv")
cash = drawdown.monte_carlo_cash_flow(discounting="fv")
years = drawdown.monte_carlo_survival_period()
irr = drawdown.monte_carlo_irr()
saving_balances = saving.monte_carlo_wealth(discounting="fv")
```

## Simulation contract

- Preserve positional arguments. `parent` defaults to `None`. New keyword-only `start` names the first return
  month as `YYYY-MM` and defaults to the local current month, resolved once at construction. An explicit month
  makes the calendar reproducible. A portfolio continues to supply its last historical month.
- `period` counts whole years. `mc_number` counts paths. Returns and flows have `12 * period` monthly rows
  on a `PeriodIndex`. Wealth has one extra opening row in the previous month. The example spans January through
  December 2027 and opens in December 2026. Preserve scenario columns and seeded draw order.
- Without history, a complete finite tuple is required. Parameters describe decimal monthly simple returns.
  `norm` takes `(mean, sigma)` with `sigma >= 0`, including deterministic paths. `t` takes `(df, loc, scale)`
  with `df > 2` and positive scale. Student's t scale differs from standard deviation. `lognorm` takes
  `(shape, -1, scale)` with positive shape and scale. Validate the supplied location before normalization.
- `get_parameters_for_distribution()` returns explicit parameters. Both CAGR percentile methods use the
  simulated paths. Historical diagnostics, fitting missing values, historical tail calibration, historical
  cash flows and backtesting require a clear history error. Never feed simulated returns back as history.
- Reuse `generate_returns_ts`, its RNG stream, `_returns_state` and the paired DCF calculation. Reading results
  again keeps the draw even with `seed=None`. A parameter change or a public in-place path edit refreshes CAGR
  and every dependent DCF on the next read. A rejected change preserves the previous draw and configuration.
  Separate DCFs with distinct strategies keep their own results. Editing one strategy or discount rate must
  leave the other comparison and the shared returns untouched.

## Cash-flow contract

All five strategies accept an omitted `parent`. Preserve their existing sign, frequency, indexation and limit
rules, including optional extra payments. Numeric indexation and discount rates are annual effective rates.
For missing rates keep the existing no-inflation fallback (`settings.DEFAULT_DISCOUNT_RATE`). An explicit
`indexation="inflation"` requires historical inflation data. Keep the current PV/FV conventions, cash-flow
masking options and IRR treatment of the final funded withdrawal.

Use 1,000 opening capital, January–December 2027, zero returns, indexation and discounting for these checks
unless the row specifies an override. Run the checks through public DCF methods with the network disabled.

| Strategy | Input | Observable result |
| --- | --- | --- |
| `IndexationStrategy` | Monthly −10, then a separate +10 scenario | 13 balances ending at 880 and 1,120. The −10 case survives one year with zero IRR. |
| `PercentageStrategy` | Annual −0.12 paid monthly | First two payments are −10 and −9.90. |
| `TimeSeriesStrategy` | March +100 and October −50 | Only two nonzero dates. Closing balance 1,050. |
| `VanguardDynamicSpending` | Annual −0.10, limits (20, 60) | December payment −60. Closing balance 940. |
| `CutWithdrawalsIfDrawdown` | Monthly −10, threshold 0.20, reduction 0.40. January loss of 25% on one path only | Payments of −6 on the affected path and −10 on a flat path. Closing balances 678 and 880. |

## Proposed boundary decisions

These choices resolve cases left open by the issue. They apply to the new standalone workflow.

- Give `PortfolioDCF` exactly one source, either a portfolio or a standalone `MonteCarlo`. Keep the existing
  default `IndexationStrategy` with no scheduled flows. The standalone DCF never takes ownership of the MC.
  Reject an explicit start alongside a portfolio, a portfolio-bound MC passed into the standalone constructor,
  and mixing a standalone strategy with a portfolio DCF or vice versa. Check before touching caches.
  `FinPlanStage` still requires a strategy owned by its stage portfolio.
- Align dated payments to the simulated months. A payment outside the current horizon stays in the schedule
  and takes effect if a later run covers its month. Changing the horizon must not mutate the schedule.
- Preserve the existing handling of unbounded normal and Student's t draws. Do not clip or resample returns
  below −100%. Document that signed growth factors can make CAGR misleading or undefined, and that the
  existing wealth floor is a display option. Changing these financial conventions is outside this work.
- Require positive integer path and year counts and a nonnegative integer seed or `None`. Reject booleans.
  Permit updates of a complete parameter tuple in the current family. Changing family requires a complete
  configuration via `dcf.set_mc_parameters(...)` or a new MC. A bulk change updates the shared MC atomically
  and keeps its start month. Preserve portfolio mode's partial fitting and setter order.
- For standalone survival, measure from the opening wealth row using the existing day-count and rounding.
  A forecast-only plot can use simulated wealth. A plot with a backtest must fail before creating a figure.
  Preserve deterministic negative balances when requested and apply existing masks only on output.

## Scope and delivery

Python `>=3.11,<4.0.0`, Colab Python 3.12, English documentation and no new dependencies.
Provide a runnable offline example and API documentation. Existing seeded MC, DCF, portfolio reload and
FinPlan tests remain regression gates. No UI, endpoints, automatic annual-to-monthly conversion, stochastic
inflation, standalone FinPlan, new optimizer behavior or new RNG implementation.
