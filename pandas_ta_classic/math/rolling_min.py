from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import _TAL_MAX_PERIOD, Bound, Flag, nan_on_short_input


@nan_on_short_input
def rolling_min(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 30,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Rolling Minimum over *length* periods (TA-Lib: MIN)."""
    close = verify_series(close, length)
    offset = get_offset(offset)
    if Imports["talib"] and talib and 1 < length <= _TAL_MAX_PERIOD:
        from talib import MIN

        result = MIN(close, length)
    else:
        result = close.rolling(length).min()
    result = apply_offset(result, offset)
    result = apply_fill(result, **kwargs)
    result.name = f"MIN_{length}"
    result.category = "math"
    return result


rolling_min.__doc__ = """Rolling Minimum over *length* periods (TA-Lib: MIN)

Calculation:
    MIN = min(close, length)

Args:
    close (pd.Series): Series of input values
    length (int): The window length. Default: 30
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
