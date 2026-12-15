"""Repeatable offline library workload inventory for issue 176 (Linux)."""

import json
import os
import platform
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

import okama as ok
from analytics.benchmark_api_request_scope import SYMBOLS, offline_transport
from analytics.benchmark_calendar_batching import Currency, returns_frame
from analytics.benchmark_dcf_mc_acceleration import mc_pair
from analytics.benchmark_dcf_mc_opportunities import make_dcf
from analytics.benchmark_frontier_workflow import asset_payloads, load_assets
from analytics.benchmark_pair_frontier import tree_rss
from tests.helpers.factories import FakeAsset


def measure(call: Callable[[], Any]) -> dict[str, Any]:
    call()
    samples = []
    for _ in range(3):
        np.random.seed(127)
        start = time.perf_counter()
        call()
        samples.append((time.perf_counter() - start) * 1000)
    peak = [tree_rss()]
    stop = threading.Event()

    def sample() -> None:
        while not stop.wait(0.005):
            peak[0] = max(peak[0], tree_rss())

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        call()
        peak[0] = max(peak[0], tree_rss())
    finally:
        stop.set()
        thread.join()
    return {"ms": samples, "median_ms": float(np.median(samples)), "rss_bytes": peak[0]}


def run() -> dict[str, Any]:
    results = {}

    def record(name: str, call: Callable[[], Any]) -> None:
        results[name] = measure(call)
        print(name, round(results[name]["median_ms"], 3), flush=True)

    with patch("requests.Session.get", offline_transport()):
        record(
            "symbols_252x3",
            lambda: ok.EfficientFrontierSingle(SYMBOLS, first_date="2005-01", last_date="2025-12", inflation=False),
        )
    with patch("okama.asset.Asset", Currency), patch("okama.settings.resolve_n_jobs", return_value=1):
        data = returns_frame()
        payload = asset_payloads(data)
        assets = [FakeAsset(c, data[c]) for c in data]

        def single() -> Any:
            return ok.EfficientFrontierSingle(assets, inflation=False, n_points=12)

        def multi() -> Any:
            return ok.EfficientFrontier(
                assets, inflation=False, n_points=12, rebalancing_strategy=ok.Rebalance(period="year")
            )

        record("csv_252x3", lambda: load_assets(payload))
        record("ready_252x3", single)
        record("single_12", lambda: single().ef_points)
        record("multi_12", lambda: multi().ef_points)
        record("single_mdp", lambda: single().get_most_diversified_portfolio())
        record("multi_mdp", lambda: multi().get_most_diversified_portfolio())
        for name, frontier in (("single", single()), ("multi", multi())):
            record(f"{name}_mc", lambda f=frontier: f.get_monte_carlo(8192))
            record(f"{name}_grid", lambda f=frontier: f.get_grid_portfolios(step=0.01, max_points=6000))
        wide = load_assets(asset_payloads(returns_frame(600, 32)))
        record(
            "single_mdp_600x32",
            lambda: ok.EfficientFrontierSingle(wide, inflation=False).get_most_diversified_portfolio(),
        )
        record("single_20_600x32", lambda: ok.EfficientFrontierSingle(wide, inflation=False, n_points=20).ef_points)
        record("pairs_cold", lambda: multi()._get_pair_frontiers())
        parent = multi()

        def plot() -> None:
            ax = parent.plot_pair_ef()
            plt.close(ax.figure)

        record("pairs_repeat_plot", plot)
        ax = parent.plot_pair_ef()
        record("canvas_draw", ax.figure.canvas.draw)
        plt.close(ax.figure)
    for paths in (128, 8192):
        dcf = make_dcf(paths=paths)
        for cold in (True, False):
            record(f"dcf_{paths}_cold_{cold}", lambda d=dcf, c=cold: mc_pair(d, c))
    return results


if __name__ == "__main__":
    metadata = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "cpu": next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threads": {key: os.getenv(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT")},
    }
    print(json.dumps({"metadata": metadata, "results": run()}))
