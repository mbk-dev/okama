# Measuring single-portfolio monthly risk

[Issue 317](https://github.com/mbk-dev/okama/issues/317) follows the
[offline study](https://github.com/mbk-dev/okama/issues/314#issuecomment-8289092496).
The baseline is dev at `b08495b2860e8feb653b2fe41e572b970e955a79`.

For complete monthly histories the sample standard deviation of the weighted
series equals the square root of the covariance quadratic form in exact
arithmetic. The equality depends on using the same observations throughout.
Pairwise covariance can use a different set of months for each entry.

The two single-period callers evaluate risk once after the solver returns.
GMV prepares covariance for all trial weights. Return optimization prepares
column means and minimizes a linear objective. A faster final risk estimate
can therefore save a fixed amount per solve regardless of iteration count.

## Protocol

Use the study's seed 127, monthly USD histories, equal helper weights and
one numerical thread. Build the offline frontier before measurement. Include
conversion from pandas, allocations and the full solve in each public call.
Warm each variant once, alternate baseline-first and candidate-first pairs,
and trace peak allocations separately. Traced peaks exclude some native
allocations and do not measure process RSS. Compare differences within pairs
because time on a shared host can drift.

On Linux x86-64 (Ryzen 7 8845H), Python 3.14.8, NumPy 2.6.0, pandas 3.1.2,
SciPy 1.18.1, run twice from the repository root after `uv sync`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
BLIS_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 PYTHONHASHSEED=127 MPLBACKEND=Agg \
uv run python -m analytics.benchmark_single_risk
```

The driver substitutes the original DataFrame calculation from
`tests.helpers.gmv_reference.covariance_risk` outside the timer. Both variants
use the same public methods, solver options and data. Each of 40 pairs per
run measures 100 helper calls, five small solves or one wide solve per variant,
normalized to one call. Peak KiB comes from one additional call per variant
with `tracemalloc`. The candidate SHA-256 for `okama/common/helpers/helpers.py`
is `3ab1f201147b8fd63a1bccd8505c9b886ba35bebaf2c63965c9b3c62a7b683dd`.

## Results

**Keep the guarded helper.** The small `optimize_return()` call was faster in
35 of 40 pairs in each run. Its median paired saving was 0.2100 and 0.1604 ms.
The central range of paired savings (14th to 27th ordered differences) stayed
positive in both runs, at 0.1542–0.2398 and 0.1256–0.2267 ms. Small GMV was
less consistent. Neither wide caller demonstrated a reliable time saving.
Both wide helper runs reduced peak traced allocation from 213 to 11 KiB.

Each time is median [minimum, maximum] in ms. Savings are the median of
baseline minus candidate within pairs. Counts show faster candidate pairs.

| Run | History | Operation | Baseline | Candidate | Peak KiB before / after | Saved ms | Faster / 40 |
|---|---|---|---|---|---|---:|---:|
| 1 | 252 × 3 | helper | 0.1091 [0.0942, 0.1814] | 0.0125 [0.0108, 0.0181] | 14.0 / 5.6 | 0.0961 | 40 |
| 1 | 252 × 3 | gmv_monthly | 2.0750 [1.8126, 2.7810] | 2.0685 [1.7288, 2.5383] | 22.5 / 20.5 | 0.0941 | 26 |
| 1 | 252 × 3 | optimize_return | 1.7756 [1.5588, 2.2786] | 1.5713 [1.3795, 1.9102] | 23.6 / 15.3 | 0.2100 | 35 |
| 1 | 600 × 32 | helper | 0.1545 [0.1361, 0.2582] | 0.0166 [0.0154, 0.0388] | 213.4 / 11.2 | 0.1387 | 40 |
| 1 | 600 × 32 | gmv_monthly | 13.7655 [10.4633, 21.5362] | 12.5973 [10.1865, 20.3220] | 367.4 / 363.4 | -0.0041 | 20 |
| 1 | 600 × 32 | optimize_return | 25.3627 [23.8051, 32.0797] | 25.4565 [23.5637, 31.6719] | 369.8 / 167.9 | 0.0414 | 22 |
| 2 | 252 × 3 | helper | 0.0974 [0.0860, 0.1545] | 0.0114 [0.0105, 0.0133] | 14.0 / 5.6 | 0.0864 | 40 |
| 2 | 252 × 3 | gmv_monthly | 1.9523 [1.8255, 2.4054] | 1.8537 [1.7571, 2.3428] | 22.4 / 20.2 | 0.0818 | 34 |
| 2 | 252 × 3 | optimize_return | 1.7242 [1.5205, 2.6468] | 1.6137 [1.3798, 2.1832] | 23.5 / 15.5 | 0.1604 | 35 |
| 2 | 600 × 32 | helper | 0.1592 [0.1398, 0.2092] | 0.0163 [0.0151, 0.0244] | 213.4 / 11.2 | 0.1427 | 40 |
| 2 | 600 × 32 | gmv_monthly | 10.8071 [9.9814, 14.1897] | 10.5738 [9.6394, 16.0572] | 366.2 / 363.4 | 0.0676 | 23 |
| 2 | 600 × 32 | optimize_return | 25.9098 [24.2626, 32.0825] | 26.0528 [23.8574, 35.0517] | 369.6 / 167.3 | 0.3625 | 23 |

## Numerical compatibility

Maximum absolute risk difference was 8.67e-19 for the two direct helper
fixtures and 1.39e-17 across all timed operations, below the 1e-14 absolute
test tolerance. The warm-up comparisons also checked exact optimizer weights
for `optimize_return` and exact mean returns for both methods. Scalar optimizer
tests use the original covariance calculation independently of the new helper.

The fast path uses positional float64 weights in [0, 1] and complete float64
arrays of at least two months with absolute returns at most one. These bounds
limit intermediate magnitudes. Unsupported shapes, outliers, missing data
and nonfinite values retain the covariance path. Series still use their own
sample standard deviation. Only the final estimate changes, leaving covariance
and mean reuse in repeated objective evaluations intact.

Nearly offsetting assets can lose precision when large covariance terms
cancel before the square root. With equal weights and columns (-1, 0, 1)
and (0.99975, 0, -0.99975), the exact sample risk is 0.000125. The covariance
result differed by 4.68e-14 here. The hand check allows 1e-13 absolute error
because rounding in variance is amplified by approximately 1 / (2 × risk).
For risk at or below 1% of the largest absolute input return the helper
reuses the original formula, checked for exact agreement on the hedge.
This cutoff is a conservative heuristic. The study tolerance is specific to
the tested fixtures. Near hedges can pay for both calculations.
