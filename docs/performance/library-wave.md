# Library performance inventory (issue 174)

See the [performance index](README.md) for earlier reports.

## Baseline

Run from the repository root on Linux with test and development dependencies installed.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 MPLBACKEND=Agg uv run --no-sync python -m analytics.benchmark_library
```

[Raw measurements and environment](https://github.com/mbk-dev/okama/blob/ea2d8554e06c2a2c7512a8c0ba0fa5efd106e10e/docs/performance/library-baseline.json) capture library revision b093887. Use the same driver for the final comparison. One warmup precedes three measured calls per scenario. The driver samples absolute process-tree RSS separately every 5 ms in the same interpreter, so peaks include retained allocator memory and may miss short bursts. One worker, synthetic returns with seed 127, USD, no inflation, yearly multi-period rebalancing. HTTP is replaced with local responses. Symbol loading includes CSV parsing. No network latency is inferred.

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

## Frontier experiments

These diagnostics use offline seed 127, one worker and monthly inputs. They do not change the corresponding production solvers.

- **Shared statistics (#184).** A benchmark-only override served the same DataFrame means and covariance for 20 single-period points, including preparation. Five alternating pairs after warmup gave 58.95 → 52.54 ms (252 by 3) and 467.67 → 458.54 ms (600 by 32), with identical frames. Wide-case samples overlap (457–484 vs 441–514 ms). Avoid persistent mutable state. A scoped implementation is only justified if the small-case gain survives public dispatch and invalidation checks.
- **Trial reuse (#185).** Count calls to the multi-period return evaluator and misses by cache growth for a requested 12-point frontier on 252 by 3. Yearly had 1,660 calls, 488 distinct raw vectors and 441 misses. Monthly had 1,731/521/470, no rebalancing 1,535/450/435. Existing 10-decimal keys already share paths between callbacks. A second exact-key cache cannot save these misses. Keep the existing rounding and boundary invalidation.
- **Gradients and warm starts (#186, #187).** An isolated long-only SLSQP test used 20 equally spaced monthly mean targets between asset extremes, tolerance 1e-8, and the same covariance risk objective. The analytical gradient (covariance times weights divided by risk) agreed with centered differences at uniform and near-corner weights within 5.2e-11. On 32 assets it reduced forward objective calls from 5,285 to 164 (111.5 → 14.7 ms in the kernel). On three assets the maximum weight change was 0.000331 despite a risk change below 5e-9. Warm starts changed 32-asset weights by up to 0.000598, required 4,920 calls forward and 5,118 backward, and increased three-asset calls from 347 to 368 forward. All checked solves were feasible. Reject both default changes on numerical compatibility grounds. A sequential chain also loses point independence. No derivative is assumed valid through multi-period rounding or at zero risk.
- **Two-asset search (#188).** Scan 41 weights between 0.1 and 0.8 with complementary bounds, then refine sign changes with Brent's method at absolute tolerance 1e-10. Even selecting the root nearest the reference weight on the first pair of the 120 by 4 fixture changed weights by up to 0.00001625 and annual risk by up to 4.62e-7 across the five periods. This optimistic comparison already fails equivalence. Sign changes alone also cannot guarantee detection of tangent roots. Retain the general solver.
- **Pair setup (#189).** Measured first table collection at 120 months, 12 requested points. Summed child construction was 5.5 of 868 ms (6 pairs), 27.5 of 4103 ms (28) and 60.3 of 13280 ms (66). At 80 points and 6 pairs it was 5.6 of 4988 ms. Constructor reuse alone saves under 1% here and risks stale child dates, currencies and mutable portfolio data. Retain fresh construction and existing table reuse.

## Cross-operation caching (#181)

An eight-entry in-memory prototype storing raw historical CSV for exact calls reduced two identical 252-row requests to one transport call. Parsing again isolated caller edits. The offline repeat took 2.69 vs 3.61 ms with allocation tracing enabled. The experiment cannot confirm freshness. The same key may return corrected observations before expiry. Reject automatic persistence. A future opt-in policy should key on provider, endpoint, symbol, dates and period, bound bytes as well as entries, bypass errors and live prices, support explicit invalidation and require a freshness contract or source revision. No arbitrary TTL can guarantee fresh corrections.

## Integrated candidate

[All 20 candidate samples and RSS](https://github.com/mbk-dev/okama/blob/ea2d8554e06c2a2c7512a8c0ba0fa5efd106e10e/docs/performance/library-candidate.json) use revision 7946462 against the baseline above. At 32 assets global single-period MDP fell from 2235 to 103 ms (21.6x). At three assets it fell from 14.1 to 4.94 ms. Full three-symbol loading was essentially unchanged. Multi-period MDP increased from 65.6 to 84.2 ms in these independent runs. Its solver and synthetic USD input path are unchanged. First pair tables remained near 400 ms. Multi-period solves remain the largest cost.

For 8192 normal paths, the separate runs showed **slower** cold DCF (139.8 → 178.9 ms) and warm-draw DCF (100.8 → 143.3 ms). An eight-pair alternating check of the compact vs original flow helper gave 102 → 130 ms cold, with individual baseline times of 95–224 ms and candidate times of 94–186 ms. At 128 paths the paired medians were 3.37 → 3.26 ms. Treat the change as a memory trade-off. The sampler observed about 431 → 411 MiB process RSS for the large cold case. Independent allocation tracing measured 90.27 → 67.77 MiB retained and 112.83 → 90.33 MiB peak for wealth only. Cash only and either order of both calls peaked at 144.05 → 121.55 MiB. Three hundred sixty deterministic monthly payments now occupy one column internally. Public copies and path-dependent payments remain independent. The mutable draw snapshot stays in place.

For a separate generator comparison using the same compact DCF implementation on both sides, alternate the original and direct generator in a seeded cold wealth/flow pair. Complete outputs matched exactly. At 8192 paths, three measured pairs after warmup gave lognormal 145.4 → 97.6 ms and Student t 197 → 204 ms. A longer ten-pair Student t check gave 179.8 → 170.5 ms with considerable variation. At 128 paths lognormal took 3.82 → 3.35 ms and Student t 34.25 → 33.92 ms, including about 30 ms fitting. The normal generator is unchanged. No general speedup for all distributions is established.

Independent review led to regression tests for integer CSV precision, writable direct helper results and nonstandard random generators. Only decimal or exponent histories use the C fast path. Library limits and service settings are unchanged.

## Final single-period follow-up

[Integrated measurements for ab26793](https://github.com/mbk-dev/okama/blob/ea2d8554e06c2a2c7512a8c0ba0fa5efd106e10e/docs/performance/library-integrated.json) repeat all 20 scenarios after adding solve-local preparation in #184. The 20-point loop now computes covariance once instead of 20 times, excluding endpoint optimizations. The public single-point method remains available. Subclass overrides still dispatch through it. In five alternating complete calls against 01d609b, 252 by 3 took 60.63 → 51.68 ms and 600 by 32 took 502.24 → 478.36 ms with exact DataFrame equality. Tests also rebuild after a failed solve with different column order, data and bounds.

The final inventory recorded 87.1 ms for wide MDP, 33.8 ms for the small single-period frontier, 1076 ms for multi-period and 339 ms for first pair tables. DCF cold and warm-draw medians were 106.4 and 75.0 ms at 8192 paths. A separate 16-pair diagnostic alternating compact and dense storage found the recurrence and wrapping stage fell from 71.0 to 56.8 ms, with full diagnostic time 183.4 → 165.3 ms including an extra explicit copy. The reversal relative to the previous eight-pair experiment reinforces that the memory saving is the reliable result.

Additional rejection checks used a revised synthetic series (0.01 → 0.02). A raw cache continued to return 0.01 until the key included an updated source revision. Two failures were retried independently. Identical two-asset histories yielded six rows but one distinct risk and CAGR, so a root search cannot uniquely recover the reported weights. A fully fixed 50/50 pair exposed an existing missing iteration-count error in the general solver, outside the scope of these performance changes.

The pair setup check on the integrated revision counted 6/28/66 preparations for 6/28/66 cold pairs, and zero additional preparations on an identical repeat. Peak sampled process-tree RSS was 249.6/253.2/264.2 MiB. Tables matched exactly. The fully fixed case is tracked separately as [issue 197](https://github.com/mbk-dev/okama/issues/197) and reproduces on b093887.

A near-singular three-asset input (second return series replaced by the first plus 1e-8 times the second) changed reported weights by up to 0.026 with either gradient or warm starts. For bounds of 10–65% per asset, forward warm starts took 73 vs 59 ms and 376 vs 353 objective calls. Reverse traversal and resetting the midpoint did not restore parity. This reinforces keeping the existing independent solver.
