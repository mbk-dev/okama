"""Various validators"""

import math
import numbers
import operator
from typing import Any

from okama import settings


def validate_integer(
    arg_name: str,
    arg_value: Any,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
    inclusive: bool = False,
    custom_min_message: str | None = None,
    custom_max_message: str | None = None,
):
    """
    Validate that `arg_value` is an integer, and optionally fall within specific bounds.

    A custom override error message can be provided when min/max bounds are exceeded.

    Parameters
    ----------
    arg_name : str
        The name of the argument (used in default error messages).
    arg_value : Any
        The value being validated.
    min_value : int, optional
        Optional, specifies the minimum value.
    max_value : int, optional
        Optional, specifies the maximum value.
    inclusive : bool, default False
        Specifies whether the bounds limits are included (inclusive). Default value in False.
    custom_min_message : str, optional
        Optional, custom message when value is less than minimum.
    custom_max_message : str, optional
        Optional, custom message when value is less than maximum.

    Returns
    -------
    None
        No exceptions raised if validation passes.

    Raises
    ------
    TypeError
        If `arg_value` is not an integer.
    ValueError
        If `arg_value` does not satisfy the bounds.
    """
    if not isinstance(arg_value, int):
        raise TypeError(f"{arg_name} must be an integer.")

    ops = {"<=": operator.le, ">=": operator.ge, ">": operator.gt, "<": operator.lt}

    if inclusive:
        operator_less = "<"
        operator_greater = ">"
    else:
        operator_less = "<="
        operator_greater = ">="

    if min_value is not None and ops[operator_less](arg_value, min_value):
        if custom_min_message is not None:
            raise ValueError(custom_min_message)
        raise ValueError(f"'{arg_name:s}' must be {operator_greater} {min_value:d}")

    if max_value is not None and ops[operator_greater](arg_value, max_value):
        if custom_max_message is not None:
            raise ValueError(custom_max_message)
        raise ValueError(f"'{arg_name:s}' must be {operator_less} {max_value:d}")


def validate_real(arg_name: str, arg_value: Any) -> None:
    """
    Validate that `arg_value` is a real number.

    Parameters
    ----------
    arg_name : str
        The name of the argument (used in default error messages).
    arg_value : Any
        The value being validated.

    Returns
    -------
    None
        No exceptions raised if validation passes.

    Raises
    ------
    TypeError
        If `arg_value` is not an integer.
    """
    if not isinstance(arg_value, numbers.Real):
        raise TypeError(f"{arg_name} should be a Real number.")


def validate_distribution(distribution: Any) -> None:
    """
    Validate that `distribution` has one of allowed values.
    """
    if distribution not in settings.distributions:
        raise ValueError(f"distribution must be in {settings.distributions}.")


def validate_distribution_parameters(distr: str, param: tuple) -> None:
    if param is None:
        return
    if not isinstance(param, (list, tuple)):
        raise ValueError(f"The parameter is neither a list nor a tuple. Its type is: {type(param)}")
    match distr:
        case "norm":
            if len(param) != 2:
                raise ValueError("The parameters for Normal distribution must be of length 2 (mu, sigma).")
        case "lognorm":
            if len(param) != 3:
                raise ValueError("The parameters for Lognormal distribution must be of length 3 (shape, loc, scale).")
        case "t":
            if len(param) != 3:
                raise ValueError("The parameters for Student's T-distribution must be of length 3 (df, loc, scale).")
            if param[0] is not None and param[0] <= 2:
                raise ValueError("Degrees of freedom (df) for Student's t-distribution must be > 2.")
        case _:
            raise ValueError("Unknown distribution.")


def _validate_complete_parameters(parameters: tuple | None) -> tuple[float, ...]:
    """Require finite numeric inputs for an explicitly specified model."""
    if not isinstance(parameters, (tuple, list)) or any(
        isinstance(x, bool) or not isinstance(x, numbers.Real) for x in parameters
    ):
        raise ValueError("Distribution parameters must be complete real numbers.")
    values = tuple(float(x) for x in parameters)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Distribution parameters must be finite.")
    return values


def validate_annual_parameters(distribution: str, parameters: tuple | None) -> tuple[float, ...]:
    """Validate explicit annual simple return moments before monthly conversion."""
    validate_distribution(distribution)
    values = _validate_complete_parameters(parameters)
    if distribution == "t":
        if len(values) != 3 or values[0] <= 2:
            raise ValueError("Annual t parameters must be (df, mean, risk) with df above 2.")
    elif len(values) != 2:
        raise ValueError(f"Annual {distribution} parameters must be (mean, risk).")
    mean, risk = values[-2:]
    if mean <= -1:
        raise ValueError("Annual mean return must be greater than -1.")
    if risk < 0 or (risk == 0 and distribution != "norm"):
        raise ValueError(f"Annual {distribution} risk must be positive. Only norm allows zero risk.")
    return values


def validate_standalone_parameters(distribution: str, parameters: tuple | None) -> tuple[float, ...]:
    """Validate a complete monthly model before any fitting or location normalization."""
    validate_distribution(distribution)
    values = _validate_complete_parameters(parameters)
    validate_distribution_parameters(distribution, values)
    if distribution == "norm" and values[1] < 0:
        raise ValueError("Normal sigma must be nonnegative.")
    if distribution == "lognorm":
        if values[0] <= 0:
            raise ValueError("Lognormal shape must be positive.")
        if values[1] != -1:
            raise ValueError("Lognormal loc must be -1.")
    if distribution in ("t", "lognorm") and values[2] <= 0:
        raise ValueError("Distribution scale must be positive.")
    return values
