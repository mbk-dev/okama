"""Compare fresh annual frontier solves against a Git revision on the offline study inputs."""

import argparse
from functools import partial
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd

import okama as ok
from analytics.benchmark_calendar_batching import Currency, allocation_peak, baseline_frontier, returns_frame
from analytics.benchmark_rebalance import frozen_class
from tests.helpers.factories import FakeAsset


def solve(frame: pd.DataFrame, frontier: type, strategy: type) -> pd.DataFrame:
    assets = [FakeAsset(name, frame[name]) for name in frame]
    ef = frontier(assets, inflation=False, n_points=12, rebalancing_strategy=strategy(period="year"))
    history = ef.assets_ror
    assert not np.shares_memory(history.to_numpy(copy=False), history.iloc[:, 0].to_numpy(copy=False))
    return ef.ef_points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    args = parser.parse_args()
    original = frozen_class(args.baseline)
    before = baseline_frontier(args.baseline, original)
    with patch("okama.asset.Asset", Currency), patch("okama.settings.resolve_n_jobs", return_value=1):
        for months, assets in [(252, 3), (600, 4)]:
            frame = returns_frame(months, assets)
            calls = {
                "baseline": partial(solve, frame, before, original),
                "candidate": partial(solve, frame, ok.EfficientFrontier, ok.Rebalance),
            }
            expected = calls["baseline"]()
            pd.testing.assert_frame_equal(calls["candidate"](), expected, check_exact=True)
            samples = {key: [] for key in calls}
            for pair in range(5):
                for key in calls if pair % 2 == 0 else reversed(calls):
                    start = perf_counter()
                    actual = calls[key]()
                    elapsed = perf_counter() - start
                    pd.testing.assert_frame_equal(actual, expected, check_exact=True)
                    np.testing.assert_array_equal(np.stack(actual.Weights), np.stack(expected.Weights))
                    samples[key].append(elapsed)
            for key, call in calls.items():
                times = samples[key]
                print(
                    f"{months}x{assets} {key}: {np.median(times):.4f}s "
                    f"[{min(times):.4f}, {max(times):.4f}], peak {allocation_peak(call)} bytes",
                    flush=True,
                )


if __name__ == "__main__":
    main()
