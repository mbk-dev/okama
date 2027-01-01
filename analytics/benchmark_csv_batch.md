# Offline monthly returns batching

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
| 1 | 252 × 3 | Parse | 2.855 [2.188, 3.934] | 1.380 [1.116, 1.752] | 0.287 → 0.259 |
| 1 | 252 × 3 | Construct | 6.917 [5.325, 9.396] | 4.196 [3.554, 6.059] | 0.322 → 0.309 |
| 1 | 600 × 32 | Parse | 40.175 [36.263, 47.523] | 16.230 [15.219, 17.433] | 1.035 → 1.509 |
| 1 | 600 × 32 | Construct | 72.257 [56.716, 115.534] | 27.719 [23.629, 36.456] | 1.143 → 1.888 |
| 2 | 252 × 3 | Parse | 4.181 [3.131, 5.188] | 1.920 [1.368, 3.647] | 0.287 → 0.259 |
| 2 | 252 × 3 | Construct | 8.315 [5.842, 11.527] | 5.418 [4.120, 7.327] | 0.322 → 0.309 |
| 2 | 600 × 32 | Parse | 51.569 [40.869, 74.901] | 20.119 [16.160, 26.708] | 1.035 → 1.508 |
| 2 | 600 × 32 | Construct | 78.618 [66.108, 92.314] | 30.695 [27.596, 41.379] | 1.143 → 1.888 |

Construction improved in all 24 pairs for each size. Parsing improved
in 23 of 24 small pairs and all 24 wide pairs. Wide construction traded
about 0.75 MiB of additional peak allocation for a 61–62% decrease in
median elapsed time. Small construction also improved.
