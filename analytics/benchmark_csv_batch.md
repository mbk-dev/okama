# Offline monthly returns batching

**Scope of the results.** The benchmark generates CSV with a `Date` header
and full dates such as `2020-01-01`. In the [monthly API reproduction](https://github.com/mbk-dev/okama/issues/323)
on 2027-01-02, SPY.US and BND.US returned `date` and `2020-01` for January.
At `cc33f9c` those responses bypassed the grouped parser. The timings below
apply to the generated inputs only. They do not establish a speedup for
these live requests, even when the returned Series match exactly.

For [issue 316](https://github.com/mbk-dev/okama/issues/316), the caller is
`ListMaker._get_asset_obj_dict` when constructing an `AssetList` from multiple
symbols. Single assets, ready objects, mixed lists and the base currency keep
their existing paths. Each loading window fetches up to 16 responses using
the operation's thread-local sessions. A parser call combines up to eight
ASCII histories of at most 32 KiB each. This limits the combined CSV to
256 KiB. The original HTTP responses can be larger. No history survives
as cached CSV. Row counts locate each series independently, including gaps.

A nonstandard header, integer token, quoted field, oversized or malformed
input sends its group through the original parser in order. Invalid dates
can require retrying a combined read individually. No retry repeats HTTP.
Fetch errors are raised in input order after validating prior histories.
Requests for later symbols in the same window may already have run when
an earlier asset fails. Closing the iterator releases the worker pool even
if the caller retains a validation traceback.

## Reproduction

Run twice from the checkout root with the baseline Git object available.

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=127 MPLBACKEND=Agg uv run python -m analytics.benchmark_csv_batch
```

The benchmark loads the four relevant modules from dev
`b08495b2860e8feb653b2fe41e572b970e955a79` and prints working source hashes.
Seed 127, monthly USD returns, no inflation, one joblib worker and one
numerical thread. Only the HTTP transport is replaced for construction.
The warm-up pair checks exact equality of the member Series and the complete
returns frame. Each run then alternates order over 12 pairs and measures
peak traced allocation in a separate call. Tracing excludes some native
allocations. These measurements do not include network latency.

## Results on Valinor

Python 3.14.8, pandas 3.1.2, NumPy 2.6.0. Times are median [min, max] in ms.
The final column shows dev and candidate peak allocations in MiB.

| Run | Monthly shape | Operation | dev | Candidate | Peak MiB |
|---|---|---|---|---|---|
| 1 | 252 × 3 | Parse | 2.219 [1.974, 2.894] | 1.076 [1.005, 2.905] | 0.287 → 0.259 |
| 1 | 252 × 3 | Construct | 4.968 [3.896, 6.243] | 3.172 [2.736, 3.683] | 0.322 → 0.309 |
| 1 | 600 × 32 | Parse | 29.103 [27.523, 33.134] | 15.386 [13.510, 19.270] | 1.035 → 1.508 |
| 1 | 600 × 32 | Construct | 43.697 [40.731, 56.431] | 23.800 [20.588, 27.721] | 1.143 → 1.888 |
| 2 | 252 × 3 | Parse | 2.037 [1.900, 4.084] | 1.037 [0.992, 1.139] | 0.288 → 0.259 |
| 2 | 252 × 3 | Construct | 5.389 [4.277, 6.808] | 3.802 [3.095, 4.731] | 0.322 → 0.309 |
| 2 | 600 × 32 | Parse | 30.585 [28.106, 38.142] | 14.405 [12.787, 17.263] | 1.035 → 1.509 |
| 2 | 600 × 32 | Construct | 42.051 [38.216, 53.318] | 21.083 [19.986, 23.006] | 1.143 → 1.888 |

Construction improved in all 24 pairs for each size. Parsing improved
in 23 of 24 small pairs and all 24 wide pairs. Wide construction traded
about 0.75 MiB of additional peak allocation for a 46–50% decrease in
median elapsed time. Small construction also improved.
