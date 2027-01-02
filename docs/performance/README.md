# Calculation performance work

Planned work: [Data loading across okama and okama-API](https://github.com/mbk-dev/okama/blob/dev/docs/superpowers/plans/2027-01-02-data-loading.md) covers integration tests, batch requests, transport formats and caching.

These reports describe implementation stages for issue 127 and the follow-up performance audit. Each report states its own measurement protocol, tested source digests and limitations; timings from different stages are separate experiments. Individual reports record the local delivery status at their measurement date. Integration targets the `dev` branch. Historical measurements used Poetry/Python 3.11; the current `dev` environment uses uv, so reproduction commands should use `uv run` after syncing the required groups. Different dependency versions can change timings.

- [Library workflow inventory and follow-up measurements](library-wave.md): offline baseline for issue 174.
- [Consolidated delivered results and capacity planning](acceleration-summary.md): measured before/after figures, delivery provenance and consumer-limit caveats.
- [Multi-period pairwise implementation](pair-frontier-acceleration.md): shared optimizer preparation and fresh-input repeat-plot reuse, measured after the audit.
- [Pairwise frontier audit](pair-frontier-audit.md): single-period gains, remaining multi-period bottleneck and a proposed next step.
- [Single-period frontier batching](frontier-cpu-batching.md): sampled Monte Carlo and grid portfolios.
- [ListMaker preparation and dividend yield](listmaker-optimizations.md): ready asset objects and ordinary monthly dividend calculations.
- [Conditional Rebalance](rebalance-conditional.md): chronological threshold-based portfolio wealth.
- [Calendar Rebalance and multi-period frontier batching](calendar-batching.md): calendar periods plus repeated Monte Carlo/grid weights.
- [GMV statistics and rolling CAGR](statistics-performance.md): per-solve covariance/means, repeated-result reuse and guarded rolling compounding.
- [Remaining frontier optimizers and complete workflow](frontier-workflow.md): incremental optimizer/CPU workflow comparisons plus a separate live API observation.
- [Scoped API request reuse](api-request-scope.md): automatic thread-isolated HTTP connection reuse and optional operation-scoped metadata reuse.
- [Switching Portfolio inflation modes](portfolio-inflation.md) compares rebuilding with reuse for USD and RUB, live and with HTTP replay.
- [PortfolioDCF and MonteCarlo implementation](dcf-mc-acceleration.md): guarded historical arrays, shared MC outputs, safe derived caches and batched statistics, with complete-method measurements.
- [PortfolioDCF and MonteCarlo audit](dcf-mc-opportunities.md): 44 paired research cases; new opportunities only, without production changes.
- [Original opportunity audit](additional-opportunities.md): historical prototypes and candidate prioritization, not proof of production implementation.

The benchmark scripts are in `analytics/`. Ordinary financial behavior is compared to original scalar implementations; unsupported and numerically exceptional inputs retain the original paths. Exact coverage and numerical tolerances are documented in each report.

The follow-up inventory tracks single-period MDP preparation, guarded CSV parsing and exact-window FX reuse. Cross-operation history caching remains experimental. No GPU/JIT dependency or global runtime configuration is introduced.
