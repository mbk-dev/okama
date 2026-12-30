"""Compare a fresh Portfolio with switching a loaded nominal one, live and with HTTP replay."""

import argparse
from collections.abc import Callable
from statistics import median
from time import perf_counter
from unittest.mock import patch

import pandas as pd
import requests

import okama as ok


def compare(fresh: ok.Portfolio, switched: ok.Portfolio) -> None:
    assert (fresh.first_date, fresh.last_date) == (switched.first_date, switched.last_date)
    pd.testing.assert_frame_equal(fresh.assets_ror, switched.assets_ror, check_exact=True)
    pd.testing.assert_series_equal(fresh.ror, switched.ror, check_exact=True)
    pd.testing.assert_frame_equal(fresh.wealth_index, switched.wealth_index, check_exact=True)


def measure(fresh: Callable[[], ok.Portfolio], switch: Callable[[], ok.Portfolio], pairs: int) -> None:
    samples = {"fresh": [], "switch": []}
    constructors = [("fresh", fresh), ("switch", switch)]
    for _ in range(pairs):
        results = {}
        for name, build in constructors:
            start = perf_counter()
            result = build()
            elapsed = perf_counter() - start
            samples[name].append(elapsed * 1000)
            results[name] = result
        compare(results["fresh"], results["switch"])
        constructors.reverse()

    baseline = median(samples["fresh"])
    switched = median(samples["switch"])
    for name, times in samples.items():
        print(f"{name} ms {[round(t, 2) for t in times]}")
    print(
        f"Median {baseline:.2f} vs {switched:.2f} ms, {baseline / switched:.2f}x, {100 * (1 - switched / baseline):.1f}% less time"
    )


def benchmark(ccy: str, pairs: int) -> None:
    def build(inflation: bool = True) -> ok.Portfolio:
        return ok.Portfolio(
            ["SPY.US", "BND.US", "GLD.US"],
            weights=[0.5, 0.3, 0.2],
            ccy=ccy,
            first_date="2010-01",
            last_date="2025-12",
            symbol="benchmark.PF",
            inflation=inflation,
        )

    nominal = build(False)

    def switch() -> ok.Portfolio:
        return nominal.with_inflation(True)

    # Capture one untimed pair. Replaying the same responses keeps CSV parsing,
    # currency conversion and portfolio calculations in the local comparison.
    get = requests.Session.get
    responses = {}
    calls = []

    def record(session: requests.Session, url: str, **kwargs: object) -> requests.Response:
        response = get(session, url, **kwargs)
        calls.append(url)
        responses[url, str(kwargs["params"])] = response
        return response

    def replay(session: requests.Session, url: str, **kwargs: object) -> requests.Response:
        return responses[url, str(kwargs["params"])]

    with patch.object(requests.Session, "get", record):
        reference = build()
        requests_fresh = len(calls)
        calls.clear()
        compare(reference, switch())
        print(f"{ccy}, {len(reference.ror)} months, GET calls {requests_fresh} vs {len(calls)}")
    print(f"Live API, {pairs} alternating pairs")
    measure(build, switch, pairs)
    with patch.object(requests.Session, "get", replay):
        compare(build(), switch())
        print(f"HTTP replay, {pairs * 3} alternating pairs")
        measure(build, switch, pairs * 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ccy", choices=["USD", "RUB"], required=True)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    benchmark(args.ccy, args.pairs)
