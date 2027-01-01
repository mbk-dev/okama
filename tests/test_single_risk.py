"""Sample risk against hand calculations and the original covariance form."""

import math

import numpy as np
import pandas as pd
import pytest

from analytics.benchmark_calendar_batching import returns_frame
from okama.common.helpers.helpers import Frame


@pytest.mark.parametrize("shape", [(252, 3), (600, 32)])
def test_complete_risk_avoids_covariance(shape: tuple[int, int], monkeypatch: pytest.MonkeyPatch) -> None:
    data = returns_frame(*shape)
    weights = np.full(shape[1], 1 / shape[1])
    expected = math.sqrt(weights @ data.cov() @ weights)

    def unexpected_covariance() -> None:
        pytest.fail("Single risk constructed a covariance matrix")

    monkeypatch.setattr(data, "cov", unexpected_covariance)
    assert Frame.get_portfolio_risk(weights, data) == pytest.approx(expected, abs=1e-14, rel=0)


@pytest.mark.parametrize(
    "values,weights,expected",
    [
        ([[-0.1], [0.0], [0.1]], [1.0], 0.1),
        ([[0.0, 0.0], [0.4, 0.0], [0.2, 0.2]], [0.25, 0.75], 0.1),
        ([[0.0, 0.25], [0.0, 0.25], [0.0, 0.25]], [0.5, 0.5], 0.0),
        ([[-0.1, -0.1], [0.0, 1e-12], [0.1, 0.1]], [0.2, 0.8], 0.1),
    ],
)
def test_hand_calculated_monthly_risk(values: list[list[float]], weights: list[float], expected: float) -> None:
    data = pd.DataFrame(values)
    assert Frame.get_portfolio_risk(weights, data) == pytest.approx(expected, abs=1e-14, rel=0)
    assert math.sqrt(np.array(weights) @ data.cov() @ weights) == pytest.approx(expected, abs=1e-14, rel=0)


def test_missing_data_uses_pairwise_observations() -> None:
    data = pd.DataFrame({"a": [0.0, 0.1, 0.2, np.nan], "b": [0.0, 0.1, np.nan, 0.2]})
    # Both variances are .01, but only the first two rows contribute to covariance (.005).
    assert Frame.get_portfolio_risk([0.5, 0.5], data) == pytest.approx(math.sqrt(0.0075))


def test_series_ignores_weights_and_skips_missing_values() -> None:
    assert Frame.get_portfolio_risk([], pd.Series([-0.1, np.nan, 0.0, 0.1])) == pytest.approx(0.1)


def test_weights_follow_column_order_even_with_labeled_weights() -> None:
    data = pd.DataFrame({"b": [-0.4, 0.0, 0.4], "a": [0.0, 0.0, 0.0]})
    weights = pd.Series([0.25, 0.75], index=["a", "b"])
    assert Frame.get_portfolio_risk(weights, data) == pytest.approx(0.1)


def test_mismatched_weights_still_raise() -> None:
    with pytest.raises(ValueError):
        Frame.get_portfolio_risk([1.0], returns_frame())


def test_nonfinite_weight_preserves_nan() -> None:
    assert math.isnan(Frame.get_portfolio_risk([np.nan, 0.0, 1.0], returns_frame()))


def test_nearly_offsetting_assets_retain_covariance_rounding() -> None:
    data = returns_frame(252, 2)
    data.iloc[:, 1] = -data.iloc[:, 0] + 1e-6 * data.iloc[:, 1]
    weights = np.array([0.5, 0.5])
    expected = math.sqrt(weights @ data.cov() @ weights)
    assert Frame.get_portfolio_risk(weights, data) == expected


def test_indefinite_pairwise_covariance_keeps_domain_error() -> None:
    data = pd.DataFrame({"a": [-1.0, 1.0, 0.0, np.nan], "b": [1.0, -1.0, np.nan, 0.0]})
    with pytest.raises(ValueError):
        Frame.get_portfolio_risk([0.5, 0.5], data)


def test_nonnumeric_history_retains_conversion_error() -> None:
    with pytest.raises(ValueError):
        Frame.get_portfolio_risk([1.0], pd.DataFrame({"a": ["bad", "data"]}))


def test_nearly_hedged_risk_preserves_small_variance() -> None:
    data = pd.DataFrame([[1.0, -0.99975], [0.0, 0.0], [-1.0, 0.99975]])
    weights = np.array([0.5, 0.5])
    expected = math.sqrt(weights @ data.cov() @ weights)
    assert expected == pytest.approx(0.000125, abs=1e-13, rel=0)
    assert Frame.get_portfolio_risk(weights, data) == expected
