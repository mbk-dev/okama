"""The extracted pure generator must reproduce MonteCarlo's own draw exactly.

`FinPlan` draws stage returns through `generate_returns_ts` instead of through
`MonteCarlo`, so any drift in how the random generator is consumed would change
every seeded result in the library without a test failing elsewhere.
"""

import numpy as np  # noqa: I001
import pandas as pd
import pytest
from pytest_mock import MockerFixture
import okama as ok
from okama.portfolios import mc


@pytest.mark.parametrize("distribution", ["norm", "lognorm", "t"])
def test_generate_returns_ts_reproduces_monte_carlo_returns_ts(distribution) -> None:
    pf = ok.Portfolio(["MCFTR.INDX"], ccy="RUB", inflation=False, symbol="pf.PF")
    pf.dcf.set_mc_parameters(distribution=distribution, period=2, mc_number=16, seed=42)
    expected = pf.dcf.mc.monte_carlo_returns_ts

    index = pd.period_range(pf.last_date.to_period("M"), periods=2 * 12, freq="M")
    result = mc.generate_returns_ts(
        ror=pf.ror,
        distribution=distribution,
        distribution_parameters=None,
        n_paths=16,
        index=index,
        rng=np.random.default_rng(42),
    )

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.parametrize("distribution", ["norm", "lognorm", "t"])
def test_resolve_distribution_parameters_matches_monte_carlo(distribution) -> None:
    pf = ok.Portfolio(["MCFTR.INDX"], ccy="RUB", inflation=False, symbol="pf.PF")
    pf.dcf.set_mc_parameters(distribution=distribution, period=2, mc_number=8, seed=0)

    expected = pf.dcf.mc.get_parameters_for_distribution()
    result = mc.resolve_distribution_parameters(pf.ror, distribution, None)

    assert result == expected


def test_resolve_distribution_parameters_rejects_unknown_distribution() -> None:
    ror = pd.Series([0.01, -0.02, 0.03], index=pd.period_range("2020-01", periods=3, freq="M"))
    with pytest.raises(ValueError, match="Unknown distribution"):
        mc.resolve_distribution_parameters(ror, "cauchy", None)


@pytest.mark.parametrize("distribution,params", [("t", (3.7, 0.005, 0.03)), ("lognorm", (0.03, -1.0, 1.005))])
def test_draw_preserves_scipy_stream_without_frozen_distribution(
    distribution: str, params: tuple, mocker: MockerFixture
) -> None:
    source = getattr(mc.scipy.stats, distribution)
    expected_rng = np.random.default_rng(127)
    expected = source(params[0], loc=params[1], scale=params[2]).rvs(size=[24, 17], random_state=expected_rng)
    constructor = mocker.spy(mc.scipy.stats, distribution)
    actual_rng = np.random.default_rng(127)
    index = pd.period_range("2000-01", periods=24, freq="M")
    actual = mc.generate_returns_ts(pd.Series(dtype=float), distribution, params, 17, index, actual_rng)
    np.testing.assert_array_equal(actual, expected)
    assert expected_rng.random() == actual_rng.random()
    assert constructor.call_count == 0


@pytest.mark.parametrize("distribution", ["t", "lognorm"])
def test_boolean_path_count_retains_scipy_behavior(distribution: str) -> None:
    index = pd.period_range("2020-01", periods=2, freq="M")
    result = mc.generate_returns_ts(
        pd.Series(dtype=float), distribution, (1.0, -1.0, 1.0), True, index, np.random.default_rng(1)
    )
    assert result.shape == (2, 1)


def test_custom_generator_keeps_ownership_of_its_sample() -> None:
    class CustomGenerator(np.random.Generator):
        def standard_normal(self, size: tuple, **kwargs: object) -> np.ndarray:
            sample = np.ones(size)
            sample.flags.writeable = False
            return sample

    index = pd.period_range("2020-01", periods=2, freq="M")
    result = mc.generate_returns_ts(
        pd.Series(dtype=float), "lognorm", (1.0, -1.0, 1.0), 1, index, CustomGenerator(np.random.PCG64(1))
    )
    np.testing.assert_array_equal(result, np.full((2, 1), np.exp(1.0) - 1))
