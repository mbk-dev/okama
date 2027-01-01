"""Run with one numerical thread via python -m analytics.benchmark_dcf_depletion.

Compare the pinned dev modules with the working tree. The fixture uses indexed
monthly withdrawals, normal returns, 30 years and seed 127. Each measurement
starts with a parity check and warm-up, then alternates the two implementations.
Peak traced allocations are measured in a separate invocation after timing.
"""

import logging
import platform
import tracemalloc
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
import pandas as pd

from analytics.benchmark_dcf_mc_acceleration import baseline_modules, make_pair, mc_pair, measure
from okama.portfolios import dcf_calculations

BASE = "b08495b2860e8feb653b2fe41e572b970e955a79"


def report(label: str, before: Callable[[], Any], after: Callable[[], Any]) -> None:
    result = measure(before, after, repeats=12)
    print(f"{label} max difference {result['max_absolute_difference']}")
    for name, call in (("baseline", before), ("candidate", after)):
        times = np.array(result["samples_seconds"][name]) * 1000
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        print(f"  {name} {np.median(times):.3f} [{times.min():.3f}, {times.max():.3f}] ms, {peak / 2**20:.3f} MiB")


def main() -> None:
    logging.disable(logging.INFO)
    print(f"Baseline {BASE}, Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}")
    baseline = baseline_modules(BASE)
    for paths in (128, 8192):
        old, new = make_pair(baseline, paths=paths)
        for cold in (True, False):
            report(
                f"{paths} {'fresh' if cold else 'prepared'}", partial(mc_pair, old, cold), partial(mc_pair, new, cold)
            )
        draws = new.mc.monte_carlo_returns_ts
        params = new.cashflow_parameters
        wealth = new.monte_carlo_wealth()
        report(
            f"{paths} mask",
            partial(baseline.dcf_calculations.zero_wealth_after_first_void, wealth),
            partial(dcf_calculations.zero_wealth_after_first_void, wealth),
        )
        report(
            f"{paths} simulation",
            partial(baseline.dcf_calculations._simulate_paths_mc, draws, params, new.discount_rate, compact_flows=True),
            partial(dcf_calculations._simulate_paths_mc, draws, params, new.discount_rate, compact_flows=True),
        )


if __name__ == "__main__":
    main()
