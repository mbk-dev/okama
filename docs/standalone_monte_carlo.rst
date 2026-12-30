Standalone Monte Carlo forecasts
================================

Use :class:`okama.MonteCarlo` to draw monthly returns from a model you specify.
The example below runs offline and compares withdrawals and contributions
along the same three paths. It also works in a fresh Python session with
okama installed.

.. code-block:: python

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
        initial_investment=1_000,
        frequency="month",
        amount=-10,
        indexation=0.02,
    )
    saving = ok.PortfolioDCF(mc=mc, discount_rate=0.04)
    saving.cashflow_parameters = ok.PercentageStrategy(
        initial_investment=1_000,
        frequency="month",
        percentage=0.12,
    )
    balances = drawdown.monte_carlo_wealth(discounting="fv")
    cash = drawdown.monte_carlo_cash_flow(discounting="fv")
    years = drawdown.monte_carlo_survival_period()
    irr = drawdown.monte_carlo_irr()
    saving_balances = saving.monte_carlo_wealth(discounting="fv")

Each column represents one path. The first monthly return and cash flow are
in January 2027. The wealth table starts one month earlier, with 1,000 in
December 2026. One year therefore gives 12 returns, 12 cash flows and 13
balances per path. The final row of each wealth table shows how much capital
remains in each scenario.

Choose a monthly model
----------------------

By default, supply **decimal monthly simple returns**. For example, a mean
of ``0.005`` represents 0.5% per month. Supply every parameter as a finite
number.

.. list-table::
   :header-rows: 1
   :widths: 16 30 54

   * - Distribution
     - Example parameters
     - Meaning
   * - ``"norm"``
     - ``(0.005, 0.03)``
     - Mean and standard deviation. A zero standard deviation gives a constant return.
   * - ``"t"``
     - ``(4, 0.005, 0.03)``
     - Degrees of freedom above 2, location and positive scale.
       The standard deviation equals the scale times the square root of
       ``df / (df - 2)``.
   * - ``"lognorm"``
     - ``(0.03, -1, 1.005)``
     - Positive shape, location fixed at −1 and positive scale. The growth
       factor (one plus the return) follows a lognormal distribution.

``period`` counts whole years and ``mc_number`` counts paths. Both must be
positive integers. Omit ``start`` to use the current month at construction.
Specify both ``start="YYYY-MM"`` and a nonnegative integer ``seed`` to
reproduce the calendar and draws. With ``seed=None``, repeated reads still
reuse the same draw until settings change.

``percentile_distribution_cagr([5, 50, 95])`` summarizes compound annual
returns before cash flows. ``percentile_inverse_cagr(0.05)`` reports the
percentile rank of a 5% CAGR. Normal and Student's t draws can fall below
−100%. These returns are kept as drawn. Negative growth factors can make
CAGR misleading or undefined over several years.

Start from annual assumptions
-----------------------------

Set ``annual=True`` to specify the mean and standard deviation of the
one-year simple return. For example, use 7% expected return and 15% risk
to simulate ten years of monthly lognormal returns.

.. code-block:: python

    import okama as ok

    forecast = ok.MonteCarlo(
        distribution="lognorm",
        distribution_parameters=(0.07, 0.15),
        annual=True,
        period=10,
        mc_number=1_000,
        seed=42,
    )
    assert forecast.monte_carlo_returns_ts.shape == (120, 1_000)

Use ``(mean, risk)`` for both ``norm`` and ``lognorm``. For Student's t,
include the degrees of freedom first, for example ``(8, 0.07, 0.15)``.
Supply a mean above −100% and positive risk. Only ``norm`` accepts zero risk.

The conversion assumes independent monthly returns and accounts for
compounding. The 7% input describes the arithmetic mean across one-year
outcomes. Individual paths can have very different ten-year CAGRs.

The model converts the inputs once. Reading or assigning
``forecast.distribution_parameters`` always uses the monthly format above.
To supply new annual assumptions through a DCF, pass ``annual=True`` to
``set_mc_parameters`` on that call. Annual inputs must be complete even
when the DCF has portfolio history.

Compare cash flows
------------------

Create a separate :class:`okama.PortfolioDCF` and strategy for each comparison.
Changing one strategy or discount rate leaves the other calculation alone.
Changing the shared simulation settings or editing the return table in place
updates both calculations and the CAGR percentiles on the next read.
To change the distribution and its parameters together, update the simulation
through either DCF. The start month stays fixed.

.. code-block:: python

    drawdown.set_mc_parameters("t", (4, 0.005, 0.03), period=1, mc_number=3, seed=42)
    assert drawdown.mc is saving.mc is mc

To give just one scenario a different set of paths, assign a new standalone
simulation to ``drawdown.mc``. The saving scenario keeps using the original
simulation. A portfolio-backed DCF can only use its own simulation.

Use a shared simulation from one thread at a time. The simulation, its return
table and DCF results are mutable. For parallel comparisons, give each worker
its own simulation with the same model, start month and integer seed.

Cash flows are positive for deposits and negative for withdrawals. The default
strategy starts with 1,000 and has no scheduled payments.
``VanguardDynamicSpending`` and ``CutWithdrawalsIfDrawdown`` only allow
withdrawals or zero for the regular payment. These examples
assume 1,000 at the start of 2027, zero returns, zero indexation and zero
discounting unless a row specifies a different assumption.

.. list-table::
   :header-rows: 1
   :widths: 32 36 32

   * - Strategy
     - Schedule
     - Result
   * - :class:`okama.IndexationStrategy`
     - Withdraw 10 each month, or deposit 10 each month.
     - Closing balances are 880 and 1,120 respectively.
   * - :class:`okama.PercentageStrategy`
     - Withdraw 12% per year in monthly payments.
     - The first payments are −10 and −9.90.
   * - :class:`okama.TimeSeriesStrategy`
     - Deposit 100 in March and withdraw 50 in October.
     - The year ends at 1,050.
   * - :class:`okama.VanguardDynamicSpending`
     - Withdraw 10% annually with limits of 20 and 60.
     - December's withdrawal is capped at 60. The year ends at 940.
   * - :class:`okama.CutWithdrawalsIfDrawdown`
     - Withdraw 10 monthly, reducing it by 40% at a 20% drawdown.
     - A 25% January loss reduces the payments to 6 and leaves 678.
       A flat path still ends at 880.

Assign a new ``time_series_dic`` or ``crash_threshold_reduction`` to validate
the schedule immediately. In-place edits are checked on the next Monte Carlo
calculation. If a date cannot be parsed or a reduction exceeds 100%, the
operation raises an error and the strategy retains its last valid schedule.
Dated payments outside the simulated months stay on the schedule and take
effect when the horizon includes them.

Numeric ``indexation`` and ``discount_rate``
are annual effective rates. Without a portfolio, omitted rates use
``ok.settings.DEFAULT_DISCOUNT_RATE``. Set them explicitly to zero to turn
off indexation and discounting. Use ``discounting="fv"`` for future values
or ``discounting="pv"`` for present values.

Survival runs from the opening balance month. At zero returns the monthly
withdrawal of 10 leaves one year of survival and an internal rate of return
(IRR) of zero. With withdrawals of 300, only 100 of the fourth payment is
funded. IRR accounts for that portion and ignores later payments. To inspect
the raw April balance of −200 and scheduled flow of −300, use
``monte_carlo_wealth(include_negative_values=True)`` and
``monte_carlo_cash_flow("fv", remove_if_wealth_index_negative=False)``.
Flooring balances at zero only changes the displayed result.

When a portfolio is needed
--------------------------

Use ``drawdown.plot_forecast_monte_carlo(backtest=False)`` for a forecast alone.
Historical backtests, distribution fitting and diagnostics, inflation-based
indexation and historical cash flows require a portfolio with the relevant
data. Use ``portfolio.dcf.mc`` for that workflow. It accepts partial tuples
and uses the portfolio's last historical month as the forecast start.
A portfolio-backed DCF and a :class:`okama.FinPlanStage` require strategies
with a portfolio. Keep standalone strategies with standalone DCFs.
