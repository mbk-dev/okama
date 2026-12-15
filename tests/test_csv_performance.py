"""Compatibility of the time-series CSV fast path with the original engine."""

from io import StringIO

import numpy as np
import pandas as pd
import pytest
from pytest_mock import MockerFixture

from okama.api.data_queries import QueryData


def test_regular_series_uses_c_engine(mocker: MockerFixture) -> None:
    reader = mocker.spy(pd, "read_csv")
    QueryData.csv_to_series("Date,A.US\n2020-01-01,0.01\n2020-02-01,-1.3e-5\n", "M")
    assert reader.call_args.kwargs["engine"] == "c"


@pytest.mark.parametrize("period", ["M", "D"])
@pytest.mark.parametrize(
    "csv",
    [
        "Date,SPY.US\n2020-01-01,0.12345678901234567\n2020-02-02,-1.11e-17\n",
        "Date,X\n2020-01-01,\n2020-02-01,NaN\n",
        "Date,X\n2020-01-01,1\n02/02/2020,2\n",
        "Date,X\n",
        "",
        'Date,X\n2020-01-01,"1\n',
        "Date,X\n2020-01-01,1\n2020-02-01,1,2\n",
        "Date,X\n2020-01-01,1\x002\n",
    ],
)
def test_csv_matches_original_engine(csv: str, period: str) -> None:
    try:
        expected = pd.read_csv(
            StringIO(csv), index_col=0, parse_dates=[0], date_format="mixed", dtype={1: np.float64}, engine="python"
        )
        if not expected.empty:
            expected.index = expected.index.to_period(period)
            expected = expected.squeeze("columns")
    except (ValueError, AttributeError) as error:
        with pytest.raises(type(error)):
            QueryData.csv_to_series(csv, period)
    else:
        result = QueryData.csv_to_series(csv, period)
        if isinstance(expected, pd.Series):
            pd.testing.assert_series_equal(result, expected, check_exact=True)
        else:
            pd.testing.assert_frame_equal(result, expected, check_exact=True)


def test_csv_integer_negative_zero_preserves_original_sign() -> None:
    result = QueryData.csv_to_series("Date,X\n2020-01-01,-0\n", "M")
    assert not np.signbit(result.iloc[0])


def test_csv_long_integers_keep_python_precision_on_supported_pandas(mocker: MockerFixture) -> None:
    reader = mocker.spy(pd, "read_csv")
    QueryData.csv_to_series("Date,X\n2020-01-01,999999999999999999\n", "M")
    assert reader.call_args.kwargs["engine"] == "python"
