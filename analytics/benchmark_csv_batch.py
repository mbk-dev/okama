"""Offline CSV parsing and complete AssetList construction against frozen dev (issue 316)."""

import hashlib
import platform
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from statistics import median
from types import ModuleType
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

import okama as ok
from analytics.benchmark_api_request_scope import offline_transport
from analytics.benchmark_calendar_batching import allocation_peak, returns_frame
from analytics.benchmark_frontier_workflow import asset_payloads
from okama.api.data_queries import QueryData

BASE = "b08495b2860e8feb653b2fe41e572b970e955a79"


def frozen(path: str) -> ModuleType:
    source = subprocess.check_output(["git", "show", f"{BASE}:{path}"], text=True)
    module = ModuleType(f"original_{Path(path).stem}")
    exec(compile(source, f"{BASE}:{path}", "exec"), module.__dict__)
    print(f"{path} candidate sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()}")
    return module


def measure(label: str, before: Callable[[], Any], after: Callable[[], Any]) -> None:
    left, right = before(), after()
    if label == "construct":
        pd.testing.assert_frame_equal(left.assets_ror, right.assets_ror, check_exact=True)
        left, right = [a.ror for a in left], [a.ror for a in right]
    for expected, actual in zip(left, right, strict=True):
        pd.testing.assert_series_equal(expected, actual, check_exact=True)
    samples = [[], []]
    calls = [before, after]
    for repeat in range(12):
        for i in (0, 1) if repeat % 2 == 0 else (1, 0):
            start = time.perf_counter()
            calls[i]()
            samples[i].append((time.perf_counter() - start) * 1000)
    for name, call, values in zip(("dev", "candidate"), calls, samples, strict=True):
        print(
            f"{label} {name} {median(values):.3f} ms [{min(values):.3f}, {max(values):.3f}] "
            f"{allocation_peak(call) / 2**20:.3f} MiB"
        )
    print(f"faster pairs {sum(y < x for x, y in zip(*samples, strict=True))}/12")


def main() -> None:
    print(f"dev {BASE}, Python {platform.python_version()}, pandas {pd.__version__}, numpy {np.__version__}")
    queries = frozen("okama/api/data_queries.py")
    asset = frozen("okama/asset.py")
    asset.data_queries = queries
    maker = frozen("okama/common/make_asset_list.py")
    maker.asset = asset
    maker.QueryData = queries.QueryData
    with patch("okama.common.make_asset_list", maker):
        baseline = frozen("okama/asset_list.py").AssetList

    def run_case(months: int, count: int) -> None:
        print(f"{months} x {count}")
        data = returns_frame(months, count)
        symbols = list(data)
        data["USD.FX"] = 0.0
        payloads = asset_payloads(data)
        texts = [payloads[s] for s in symbols]
        measure(
            "parse",
            lambda: [queries.QueryData.csv_to_series(text, "M") for text in texts],
            lambda: list(QueryData._monthly_histories(texts)),
        )
        with patch.object(requests.Session, "get", offline_transport(payloads)):
            measure(
                "construct", lambda: baseline(symbols, inflation=False), lambda: ok.AssetList(symbols, inflation=False)
            )

    run_case(252, 3)
    run_case(600, 32)


if __name__ == "__main__":
    main()
