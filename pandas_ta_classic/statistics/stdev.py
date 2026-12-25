# Standard Deviation (STDEV)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _name_tokens, _pos_int, nan_on_short_input

from .variance import variance


@nan_on_short_input
def stdev(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 30,  # variance needs at least two rows
    ddof: int | None = None,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Standard Deviation"""
    # Validate Arguments
    ddof = _pos_int(ddof, 0, "ddof", gt=None, ge=0, lt=length)
    # Same bound as variance(): the error must name stdev, the function called.
    min_periods = _pos_int(kwargs.pop("min_periods", None), length, "min_periods", gt=None, ge=1, lt=length + 1)
    close = verify_series(close, max(length, min_periods))
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    # TA-Lib cannot express a non-default ddof; run natively instead of ignoring it
    if Imports["talib"] and talib and ddof == 0 and min_periods == length:
        from talib import STDDEV

        stdev = STDDEV(close, length)
    else:
        _variance = variance(close=close, length=length, ddof=ddof, min_periods=min_periods, talib=False)
        if _variance is None:
            return None
        stdev = _variance.apply(np.sqrt)

    # Offset
    stdev = apply_offset(stdev, offset)

    stdev = apply_fill(stdev, **kwargs)

    # Name & Category
    stdev.name = f"STDEV_{length}" + _name_tokens(("ddof", ddof, 0))
    stdev.category = "statistics"

    return stdev


stdev.__doc__ = """Rolling Standard Deviation

Sources:

Calculation:
    Default Inputs:
        length=30, ddof=0
    VAR = Variance
    STDEV = VAR(close, length, ddof).apply(np.sqrt)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period, at least 2. Default: 30
    ddof (int): Delta Degrees of Freedom.
                The divisor used in calculations is N - ddof,
                where N represents the number of elements. Default: 0
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    min_periods (int): Minimum observations required. Default: length
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
