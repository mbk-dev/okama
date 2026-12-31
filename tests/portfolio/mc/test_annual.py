"""Annual simple return moments for monthly Monte Carlo draws."""

import pandas as pd
import pytest
from scipy import stats

import okama as ok
from okama.common.helpers.helpers import Float


@pytest.mark.parametrize("family", ["norm", "lognorm", "t"])
@pytest.mark.parametrize("mean", [0.07, -0.12])
def test_monthly_distribution_recovers_annual_moments(family: str, mean: float) -> None:
    inputs = (8, mean, 0.15) if family == "t" else (mean, 0.15)
    mc = ok.MonteCarlo(distribution=family, distribution_parameters=inputs, annual=True)
    model = getattr(stats, family)(*mc.distribution_parameters)
    assert Float.annualize_return(model.mean()) == pytest.approx(mean)
    assert Float.annualize_risk(model.std(), model.mean()) == pytest.approx(0.15)
    if family == "t":
        assert mc.distribution_parameters[0] == 8
    if family == "lognorm":
        assert mc.distribution_parameters[1] == -1


def test_annual_forecast_replays_from_monthly_parameters() -> None:
    settings = {"start": "2027-04", "seed": 12, "period": 2, "mc_number": 3}
    mc = ok.MonteCarlo(annual=True, distribution_parameters=(0.07, 0.15), **settings)
    assert mc.distribution_parameters == pytest.approx((0.005654145387405, 0.040515868795510))
    monthly = ok.MonteCarlo(distribution_parameters=mc.distribution_parameters, **settings)
    assert mc.monte_carlo_returns_ts.shape == (24, 3)
    pd.testing.assert_frame_equal(mc.monte_carlo_returns_ts, monthly.monte_carlo_returns_ts, check_exact=True)


def test_dcf_switches_between_annual_and_monthly_inputs() -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0, 0), start="2028-01")
    dcf = ok.PortfolioDCF(mc=mc)
    before = mc.monte_carlo_returns_ts.copy()
    dcf.set_mc_parameters(distribution_parameters=(0.07, 0), annual=True)
    assert mc.monte_carlo_returns_ts.index[0] == before.index[0]
    assert (mc.monte_carlo_returns_ts == mc.distribution_parameters[0]).all().all()
    assert mc.monte_carlo_returns_ts.iloc[0, 0] == pytest.approx(0.005654145387405)
    dcf.set_mc_parameters(distribution_parameters=(0.01, 0.02), annual=False)
    assert mc.distribution_parameters == (0.01, 0.02)


def test_portfolio_dcf_uses_explicit_annual_inputs_then_can_fit_history(mc_normal_small: ok.MonteCarlo) -> None:
    dcf = ok.PortfolioDCF(parent=mc_normal_small.parent.parent)
    fitted = dcf.mc.get_parameters_for_distribution()
    dcf.set_mc_parameters("lognorm", (0.07, 0.15), annual=True)
    model = stats.lognorm(*dcf.mc.get_parameters_for_distribution())
    assert Float.annualize_return(model.mean()) == pytest.approx(0.07)
    dcf.set_mc_parameters()
    assert dcf.mc.get_parameters_for_distribution() == fitted


@pytest.mark.parametrize(
    ("family", "inputs"),
    [
        ("norm", None),
        ("norm", (None, 0.15)),
        ("norm", (-1, 0.15)),
        ("norm", (-1.1, 0.15)),
        ("norm", (0, -0.1)),
        ("norm", (True, 0.15)),
        ("norm", (0, float("inf"))),
        ("lognorm", (0.07, 0)),
        ("lognorm", (0.1, -1, 1)),
        ("t", (2, 0, 0.1)),
        ("t", (8, 0, 0)),
        ("t", (0.07, 0.15)),
        ("unknown", (0, 0.15)),
    ],
)
def test_invalid_annual_update_preserves_draw(family: str, inputs: tuple | None) -> None:
    mc = ok.MonteCarlo(distribution_parameters=(0, 0.01), period=2, mc_number=2)
    dcf = ok.PortfolioDCF(mc=mc)
    before = mc.monte_carlo_returns_ts.copy()
    with pytest.raises(ValueError):
        dcf.set_mc_parameters(family, inputs, annual=True)
    assert mc.distribution == "norm"
    assert mc.distribution_parameters == (0, 0.01)
    pd.testing.assert_frame_equal(mc.monte_carlo_returns_ts, before)


def test_annual_requires_boolean() -> None:
    with pytest.raises(TypeError, match="annual.*bool"):
        ok.MonteCarlo(distribution_parameters=(0, 0.1), annual="False")


@pytest.mark.parametrize("risk", [1e-200, 1e200])
def test_unrepresentable_variance_does_not_corrupt_portfolio_model(mc_normal_small: ok.MonteCarlo, risk: float) -> None:
    dcf = ok.PortfolioDCF(parent=mc_normal_small.parent.parent)
    previous = dcf.mc.get_parameters_for_distribution()
    with pytest.raises(ValueError, match="risk"):
        dcf.set_mc_parameters("lognorm", (0.07, risk), annual=True)
    assert dcf.mc.distribution == "norm"
    assert dcf.mc.get_parameters_for_distribution() == previous


@pytest.mark.parametrize("inputs", [(0.1, -1, 1), (0.07, -0.15)])
def test_log_normal_error_describes_annual_inputs(inputs: tuple) -> None:
    with pytest.raises(ValueError, match="lognorm.*risk"):
        ok.MonteCarlo(distribution="lognorm", annual=True, distribution_parameters=inputs)
