"""Offline paired comparison with the DataFrame risk calculation from b08495b."""

import platform
import time
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import scipy

import okama as ok
from analytics.benchmark_calendar_batching import allocation_peak, returns_frame
from analytics.benchmark_statistics_performance import make_object
from okama.common.helpers.helpers import Frame
from tests.helpers.gmv_reference import covariance_risk


def measure(call: Callable[[], Any], batch: int) -> None:
    variants = (staticmethod(covariance_risk), Frame.__dict__["get_portfolio_risk"])
    warm = []
    peaks = []
    for variant in variants:
        with patch.object(Frame, "get_portfolio_risk", variant):
            warm.append(call())
            peaks.append(allocation_peak(call))
    before, after = warm
    if isinstance(before, dict):
        np.testing.assert_array_equal(before["Weights"], after["Weights"])
        assert before["Mean_return_monthly"] == after["Mean_return_monthly"]
        before, after = before["Risk_monthly"], after["Risk_monthly"]
    elif isinstance(before, tuple):
        assert before[1] == after[1]
        before, after = before[0], after[0]
    np.testing.assert_allclose(after, before, atol=1e-14, rtol=0)
    samples = np.empty((40, 2))
    for i, pair in enumerate(samples):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            with patch.object(Frame, "get_portfolio_risk", variants[j]):
                start = time.perf_counter_ns()
                for _ in range(batch):
                    call()
                pair[j] = (time.perf_counter_ns() - start) / batch / 1e6
    for times, peak in zip(samples.T, peaks, strict=True):
        print(f"{np.median(times):.4f} [{times.min():.4f}, {times.max():.4f}] ms, {peak / 1024:.1f} KiB")
    savings = np.sort(samples[:, 0] - samples[:, 1])
    print(
        f"paired savings {np.median(savings):.4f} ms [{savings[13]:.4f}, {savings[26]:.4f}], "
        f"{sum(savings > 0)}/40 faster, absolute risk error {abs(after - before):.3g}",
        flush=True,
    )


def main() -> None:
    print(
        f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}"
    )
    for months, n in ((252, 3), (600, 32)):
        data = returns_frame(months, n)
        weights = np.full(n, 1 / n)
        frontier = make_object(ok.EfficientFrontierSingle, data)
        pd.testing.assert_frame_equal(frontier.assets_ror, data, check_names=False, check_exact=True)
        print(f"{months} x {n} helper")
        measure(lambda w=weights, x=data: Frame.get_portfolio_risk(w, x), 100)
        print(f"{months} x {n} gmv_monthly")
        measure(lambda f=frontier: f.gmv_monthly, 5 if n == 3 else 1)
        print(f"{months} x {n} optimize_return")
        measure(frontier.optimize_return, 5 if n == 3 else 1)


if __name__ == "__main__":
    main()
