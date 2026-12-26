# Switching Portfolio inflation modes

On 26 December 2026, creating a second portfolio with inflation took 67.4% less time
in USD and 70.6% less time in RUB on the measured host. These figures apply when
the nominal portfolio is already available.

| Base | Fresh median | Switch median | Speedup | GET calls, fresh → switch |
| --- | ---: | ---: | ---: | ---: |
| USD | 362.60 ms | 118.18 ms | 3.07× | 10 → 2 |
| RUB | 401.09 ms | 118.08 ms | 3.40× | 12 → 2 |

The [benchmark](https://github.com/mbk-dev/okama/blob/b0158b329ba06888cfb613dac68f2347465d3ab5/analytics/benchmark_portfolio_inflation.py) used SPY.US,
BND.US and GLD.US at weights 50%, 30% and 20% with monthly rebalancing.
January 2010 through December 2025 provided 192 shared months. The RUB case
also required currency conversion. Both switches requested only inflation
metadata and the inflation series.

Each currency had one untimed warm-up pair and eight measured pairs with
alternating order. The timer covered either `Portfolio(..., inflation=True)`
or `nominal.with_inflation(True)`. Each pair had identical dates, asset returns,
portfolio returns and wealth indexes, checked outside the timer. GET counts
come from the warm-up and exclude internal retries. Live latency varied,
especially for fresh RUB construction (304–2,296 ms). Speedups are ratios of
medians and depend on market data, network conditions and host load.

Replaying the same HTTP responses in memory for 24 pairs per currency kept CSV
parsing and portfolio calculations in the timing. The USD medians were 21.15 ms
and 6.32 ms, and the RUB medians were 23.84 ms and 6.24 ms.

Reproduce on Python 3.14.8 with pandas 3.1.2 and access to the data API.

```bash
for ccy in USD RUB; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=3 OKAMA_API_TIMEOUT=5 \
        uv run --no-sync python -B -u -m analytics.benchmark_portfolio_inflation --ccy "$ccy"
done
```

Measured source SHA-256 digests

- `okama/portfolios/history.py` — `7bb563484370c943113404aa72e5e8430445acb9d95771a6c797f3aeae53f527`
- `analytics/benchmark_portfolio_inflation.py` — `ddc1ebf593f367b74a90bc4541d83e6ce6571b8bdd0f9e249978d26191d5832f`
