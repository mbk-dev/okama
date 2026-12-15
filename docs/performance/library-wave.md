# Library performance inventory (issue 174)

See the [performance index](README.md) for earlier reports.

## Baseline

Run from the repository root on Linux with test and development dependencies installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 MPLBACKEND=Agg uv run --no-sync python -m analytics.benchmark_library
```

[Raw measurements and environment](library-baseline.json) capture library revision b093887. Use the same driver for the final comparison. One warmup precedes three measured calls per scenario. The driver samples absolute process-tree RSS separately every 5 ms in the same interpreter, so peaks include retained allocator memory and may miss short bursts. One worker, synthetic returns with seed 127, USD, no inflation, yearly multi-period rebalancing. HTTP is replaced with local responses. Symbol loading includes CSV parsing. No network latency is inferred.

| Workload | Median ms |
| --- | ---: |
| Global single-period MDP, 600 months by 32 assets | 2235.1 |
| Multi-period frontier, 12 points | 1025.7 |
| Single-period frontier, 600 by 32, 20 points | 527.9 |
| Three pair tables, first evaluation | 403.1 |
| DCF 360 by 8192, new draws / prepared draws | 139.8 / 100.8 |
| Global multi / single MDP | 65.6 / 14.1 |
| Multi-period MC 8192 / grid 5151 | 51.7 / 32.9 |
| Single-period frontier, 12 points | 45.0 |
| Single-period MC 8192 / grid 5151 | 16.8 / 5.8 |
| Canvas redraw / repeat pair plot without canvas | 16.2 / 9.3 |
| Symbol construction / CSV to ready assets / ready frontier setup | 7.4 / 4.2 / 0.7 |
| DCF 360 by 128, new draws / prepared draws | 2.6 / 2.0 |

Default frontier inputs are 252 months by three assets. Full frontier and MDP timings include ready-object setup. MC and grid reuse a constructed frontier. DCF uses a fixed normal stream and indexed monthly withdrawals. Times describe separate workloads and cannot be added. The first priority is single-period MDP statistics, followed by multi-period evaluation and first-call pair costs. Test single-period preparation separately because solver work may dominate. Judge FX reuse by request counts. CSV parsing is a smaller local cost. Large DCF runs warrant memory profiling (about 431 MiB sampled process RSS).

## First changes

Against b093887, a single paired diagnostic on 600 months of seed-127 returns gave the following elapsed milliseconds. Complete global and targeted dictionaries and five-point MDP tables matched exactly. The target was the cross-sectional average monthly mean.

| Assets | Global | Target | Line |
| --- | ---: | ---: | ---: |
| 3 | 8.90 → 2.75 | 8.94 → 2.35 | 66.40 → 19.66 |
| 32 | 2040 → 88 | 2555 → 96 | 11425 → 500 |

The small target regression reduces DataFrame mean/std calls from 95/17 to 1/1. Multi-period MDP already prepares both outside the objective, including retry starts. Leave its verified recovery unchanged.

CSV conversion with the guarded C engine took 0.72 vs 0.88 ms for 252 rows and 4.27 vs 8.31 ms for 6000 rows (median of five sets of ten, exact Series equality). Three-symbol offline construction measured 16.32 vs 16.37 ms. No material end-to-end gain is established for this small case. Quoted, mixed, empty and malformed inputs retain the original path.

With 16 ready EUR assets over identical 252-month histories, USD list construction creates one EURUSD asset instead of 16. A zero-cost synthetic FX source gave 6.68 vs 6.82 ms with equal frames (five sets of three). This measures local overhead only. Each construction owns its dictionary. Price adjustment happens outside this lifetime and retains fresh reads. Different windows remain separate.
