# Choppiness Index, true range box (CHOPTR)
import math
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _choptr_loop(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    """CHOPTR in the operations of ta_CHOPTR.c: each window's true ranges summed oldest to newest."""
    result = np.full(close.size, np.nan)
    log_period = math.log10(length)
    for today in range(length, close.size):
        # The box starts at today's own high and low, which its true high and low always enclose.
        highest, lowest = high[today], low[today]
        total = 0.0
        for i in range(length - 1, -1, -1):
            prev_close = close[today - i - 1]
            true_high = max(high[today - i], prev_close)
            true_low = min(low[today - i], prev_close)
            total += true_high - true_low
            highest = max(highest, true_high)
            lowest = min(lowest, true_low)
        # The box spans every true range in it, so it is zero only where they all are:
        # such a window reads 100, as TA-Lib's CHOPTR does. A NaN sum falls through to the log.
        result[today] = 100.0 if total <= 0.0 else 100.0 * (math.log10(total / (highest - lowest)) / log_period)
    return result


@nan_on_short_input
def choptr(
    high: Series,
    low: Series,
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 14,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Choppiness Index, true range box (CHOPTR)"""
    # Validate Arguments
    high = verify_series(high, length + 1)
    low = verify_series(low, length + 1)
    close = verify_series(close, length + 1)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import CHOPTR

        choptr = CHOPTR(high, low, close, length)
    else:
        values = _choptr_loop(*(x.to_numpy(dtype=float) for x in (high, low, close)), length)
        # A missing bar empties every window it is in; the comparisons above would skip a missing close.
        gap = high.isna() | low.isna() | close.shift(1).isna()
        choptr = Series(values, index=close.index).mask(gap.rolling(length).max() != 0)

    # Offset
    choptr = apply_offset(choptr, offset)

    choptr = apply_fill(choptr, **kwargs)

    # Name and Categorize it
    choptr.name = f"CHOPTR_{length}"
    choptr.category = "trend"

    return choptr


choptr.__doc__ = """Choppiness Index, true range box (CHOPTR)

The Choppiness Index with its box drawn around the true ranges: the highest
true high (the high or the previous close) less the lowest true low. Unlike
``chop``, whose box is the window's high-low range, a gap cannot push the
index above 100.

The native path computes as TA-Lib's CHOPTR does, operation for operation,
and returns its values bit for bit.

Sources:
    https://ta-lib.org/functions/  (CHOPTR)

Calculation:
    Default Inputs:
        length=14
    TRUE_HIGH = max(high, close[1]), TRUE_LOW = min(low, close[1])
    CHOPTR = 100 * log10(SUM(TR, length) / (MAX(TRUE_HIGH, length) - MIN(TRUE_LOW, length))) / log10(length)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): It's period, at least 2. Default: 14
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
