"""Standalone Monte Carlo inputs and paths, independent of asset fixtures."""

from collections.abc import Callable
from operator import attrgetter, methodcaller

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import okama as ok
from okama.portfolios import mc as mc_module


@pytest.mark.parametrize(
    ("family", "params"),
    [("norm", (0.005, 0.03)), ("t", (4, 0.005, 0.03)), ("lognorm", (0.03, -1, 1.005))],
)
def test_standalone_draw_matches_generator(family: str, params: tuple[float, ...]) -> None:
    index = pd.period_range("2027-01", periods=12, freq="M")
    mc = ok.MonteCarlo(
        distribution=family, distribution_parameters=params, start="2027-01", period=1, mc_number=3, seed=42
    )
    expected = mc_module.generate_returns_ts(
        pd.Series([0.8, -0.4]), family, params, 3, index, np.random.default_rng(42)
    )
    pd.testing.assert_frame_equal(mc.monte_carlo_returns_ts, expected, check_exact=True)
    assert mc.get_parameters_for_distribution() == params


@pytest.mark.parametrize(
    ("family", "params", "message"),
    [
        ("norm", None, "parameters"),
        ("norm", (None, 0.03), "parameters"),
        ("norm", (0.01,), "length"),
        ("norm", (np.nan, 0.01), "finite"),
        ("norm", (0, np.inf), "finite"),
        ("norm", (False, 0), "parameters"),
        ("norm", (0, -0.01), "sigma"),
        ("t", (2, 0, 1), "df"),
        ("t", ("4", 0, 1), "parameters"),
        ("t", (3, None, 1), "parameters"),
        ("t", (3, 0, 0), "scale"),
        ("t", (np.inf, 0, 1), "finite"),
        ("lognorm", (0, -1, 1), "shape"),
        ("lognorm", (0.03, None, 1.005), "parameters"),
        ("lognorm", (0.03, 0, 1.005), "loc"),
        ("lognorm", (0.03, -1, -1), "scale"),
    ],
)
def test_standalone_parameters_are_complete(family: str, params: tuple | None, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ok.MonteCarlo(distribution=family, distribution_parameters=params)


def test_standalone_rejects_unknown_family() -> None:
    with pytest.raises(ValueError, match="distribution"):
        ok.MonteCarlo(distribution="cauchy", distribution_parameters=(0, 1))


def test_zero_sigma_has_flat_paths() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.0, 0.0), seed=0)
    assert (mc.monte_carlo_returns_ts == 0).all().all()


@pytest.mark.parametrize(
    ("name", "value"),
    [(field, value) for field in ("period", "mc_number") for value in (0, -1, True)]
    + [
        ("seed", -1),
        ("seed", True),
        ("period", 1.5),
        ("mc_number", "3"),
        ("start", "2027-13"),
        ("start", "2027-01-02"),
    ],
)
def test_standalone_calendar_and_counts(name: str, value: int | float | str) -> None:
    with pytest.raises((TypeError, ValueError), match=name):
        ok.MonteCarlo(distribution_parameters=(0.0, 0.0), **{name: value})


def test_portfolio_owns_the_start_month(mc_normal_small: ok.MonteCarlo) -> None:
    with pytest.raises(ValueError, match="start"):
        ok.MonteCarlo(mc_normal_small.parent, start="2027-01")


def test_current_month_is_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
    january = pd.Period("2027-01", freq="M")
    monkeypatch.setattr(mc_module, "_current_month", lambda: january, raising=False)
    mc = ok.MonteCarlo(distribution_parameters=(0, 0))
    monkeypatch.setattr(mc_module, "_current_month", lambda: january + 1)
    assert mc.monte_carlo_returns_ts.index[0] == january


def test_resolver_cannot_infer_missing_location_without_history() -> None:
    with pytest.raises(ValueError, match="parameters"):
        mc_module.resolve_distribution_parameters(None, "lognorm", (0.03, None, 1.005))


@pytest.mark.parametrize(("field", "minimum"), [("period", 1), ("mc_number", 1), ("seed", 0)])
def test_simulation_error_includes_valid_lower_bound(field: str, minimum: int) -> None:
    with pytest.raises(ValueError, match=rf"{field}.*at least {minimum}"):
        ok.MonteCarlo(distribution_parameters=(0.0, 0.0), **{field: minimum - 1})


def test_unseeded_draw_survives_rejected_edit() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03))
    first = mc.monte_carlo_returns_ts
    median = mc.percentile_distribution_cagr([50])
    with pytest.raises(ValueError, match="parameters"):
        mc.distribution_parameters = (None, 0.02)
    assert mc.monte_carlo_returns_ts is first
    assert mc.percentile_distribution_cagr([50]) == median
    assert mc.distribution_parameters == (0.005, 0.03)


def test_family_edit_preserves_draw() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03))
    first = mc.monte_carlo_returns_ts
    with pytest.raises(ValueError, match="distribution"):
        mc.distribution = "t"
    assert mc.distribution == "norm"
    assert mc.distribution_parameters == (0.005, 0.03)
    assert mc.monte_carlo_returns_ts is first


def test_standalone_cagr_refreshes_after_edit() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03))
    mc.percentile_distribution_cagr([50])
    mc.distribution_parameters = (0.0, 0.0)
    assert mc.percentile_distribution_cagr([5, 50, 95]) == {5: 0.0, 50: 0.0, 95: 0.0}
    assert mc.percentile_inverse_cagr(0.01) == 100


def test_seeded_standalone_percentiles_repeat() -> None:
    def draw() -> ok.MonteCarlo:
        return ok.MonteCarlo(distribution_parameters=(0.005, 0.03), seed=42, start="2027-01")

    a, b = draw(), draw()
    pd.testing.assert_frame_equal(a.monte_carlo_returns_ts, b.monte_carlo_returns_ts, check_exact=True)
    assert a.percentile_distribution_cagr([5, 50, 95]) == b.percentile_distribution_cagr([5, 50, 95])


@pytest.mark.parametrize(("field", "value"), [("period", 2), ("mc_number", 7), ("seed", 0)])
def test_standalone_draw_uses_new_settings(field: str, value: int) -> None:
    requested = {"period": 1, "mc_number": 3, "seed": 42}
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03), **requested)
    before = mc.monte_carlo_returns_ts
    requested[field] = value
    setattr(mc, field, value)
    assert {key: getattr(mc, key) for key in requested} == requested
    assert mc.monte_carlo_returns_ts is not before
    shape = (12 * requested["period"], requested["mc_number"])
    expected = np.random.default_rng(requested["seed"]).normal(0.005, 0.03, shape)
    np.testing.assert_array_equal(mc.monte_carlo_returns_ts, expected)


@pytest.mark.parametrize(("field", "invalid"), [("period", 0), ("mc_number", -1), ("seed", True)])
def test_bad_count_preserves_draw(field: str, invalid: int) -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03), period=1, mc_number=3, seed=None)
    first = mc.monte_carlo_returns_ts
    original = (mc.period, mc.mc_number, mc.seed, mc.distribution, mc.distribution_parameters)
    with pytest.raises((ValueError, TypeError), match=field):
        setattr(mc, field, invalid)
    assert (mc.period, mc.mc_number, mc.seed, mc.distribution, mc.distribution_parameters) == original
    assert mc.monte_carlo_returns_ts is first


def test_standalone_repr() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03), start="2027-01")
    assert "2027-01" in repr(mc)


@pytest.mark.parametrize(
    "operation",
    [
        methodcaller("backtesting_error"),
        methodcaller("optimize_df_for_students", 5),
        attrgetter("skewness"),
        methodcaller("skewness_rolling"),
        attrgetter("kurtosis"),
        methodcaller("kurtosis_rolling"),
        attrgetter("jarque_bera"),
        attrgetter("kstest"),
        attrgetter("kstest_for_all_distributions"),
        methodcaller("plot_qq"),
        methodcaller("plot_hist_fit"),
    ],
)
def test_history_operations_require_history(operation: Callable[[ok.MonteCarlo], object]) -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0.005, 0.03))
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="histor"):
        operation(mc)
    assert plt.get_fignums() == before
