# Switching Portfolio inflation modes

On 29 December 2026, creating a second portfolio with inflation took 65.0% less time
in USD and 70.8% less time in RUB on the measured host. These figures apply when
the nominal portfolio is already available.

| Base | Fresh median | Switch median | Speedup | GET calls, fresh → switch |
| --- | ---: | ---: | ---: | ---: |
| USD | 439.21 ms | 153.83 ms | 2.86× | 10 → 2 |
| RUB | 539.04 ms | 157.66 ms | 3.42× | 12 → 2 |

The [benchmark](https://github.com/mbk-dev/okama/blob/3c48791c70dcd09ff0abaaddc04523fcc5355957/analytics/benchmark_portfolio_inflation.py) used SPY.US,
BND.US and GLD.US at weights 50%, 30% and 20% with monthly rebalancing.
January 2010 through December 2025 provided 192 shared months. The RUB case
also required currency conversion. Both switches requested only inflation
metadata and the inflation series.

Each currency had one untimed warm-up pair and eight measured pairs with
alternating order. The timer covered either `Portfolio(..., inflation=True)`
or `nominal.with_inflation(True)`. Each pair had identical dates, asset returns,
portfolio returns and wealth indexes, checked outside the timer. GET counts
come from the warm-up and exclude internal retries. Live latency varied,
especially for fresh RUB construction (393–2,335 ms). Speedups are ratios of
medians and depend on market data, network conditions and host load.

Replaying the same HTTP responses in memory for 24 pairs per currency kept CSV
parsing and portfolio calculations in the timing. The USD medians were 18.45 ms
and 4.87 ms, and the RUB medians were 20.87 ms and 5.19 ms.

Reproduce on Python 3.14.8 with pandas 3.1.2 and access to the data API.

```bash
for ccy in USD RUB; do
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LOKY_MAX_CPU_COUNT=3 OKAMA_API_TIMEOUT=5 \
        uv run --no-sync python -B -u -m analytics.benchmark_portfolio_inflation --ccy "$ccy"
done
```

Measured source SHA-256 digests

- `okama/portfolios/history.py` — `b2a4fd611e9f453992d88e23a8ed407c2c7e021225613e8f0b34dc54bbfeef80`
- `analytics/benchmark_portfolio_inflation.py` — `ddc1ebf593f367b74a90bc4541d83e6ce6571b8bdd0f9e249978d26191d5832f`
