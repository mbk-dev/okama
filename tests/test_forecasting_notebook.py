"""Exercise the published standalone example without running online notebook cells."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import okama as ok


def test_standalone_forecast_cell_runs_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    def deny(*args: object, **kwargs: object) -> None:
        pytest.fail("The standalone example must run without a portfolio")

    monkeypatch.setattr(ok.Portfolio, "__init__", deny)

    path = Path(__file__).resolve().parents[1] / "examples" / "10 forecasting.ipynb"
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    (cell,) = [c for c in cells if "standalone-mc" in c["metadata"].get("tags", [])]
    namespace = {}
    exec(compile("".join(cell["source"]), str(path), "exec"), namespace)

    returns = namespace["returns"]
    assert returns.shape == namespace["cash"].shape == (12, 3)
    assert returns.index.equals(pd.period_range("2027-01", periods=12, freq="M"))
    assert namespace["drawdown"].mc is namespace["saving"].mc is namespace["mc"]
    assert namespace["years"].shape == namespace["irr"].shape == (3,)
    closing = (1 + returns).prod() * 1_000
    for name in ("balances", "saving_balances"):
        balances = namespace[name]
        assert balances.shape == (13, 3)
        assert balances.index[0] == pd.Period("2026-12", freq="M")
        assert (balances.iloc[0] == 1_000).all()
    assert (namespace["balances"].iloc[-1] < closing).all()
    assert (namespace["saving_balances"].iloc[-1] > closing).all()
    np.testing.assert_allclose(
        [namespace["percentiles"][p] for p in (5, 50, 95)], (closing / 1_000 - 1).quantile([0.05, 0.50, 0.95])
    )
