# Swiss Army Knife Butterworth Filter (SWAK_BUTTER)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import fma, njit
from pandas_ta_classic.utils._talib_stages import two_pole_alpha


@njit(cache=True)
def _swak_butter_loop(x: np.ndarray, c0: float, a1: float, a2: float) -> np.ndarray:
    """y = c0 * (x + 2 x[1] + x[2]) + a1 * y[1] + a2 * y[2], with every earlier input and output equal to x[0]."""
    result = np.empty(x.size)
    x1 = x2 = x[0]
    y1 = y2 = x[0]
    for i in range(x.size):
        y = fma(a1, y1, fma(a2, y2, c0 * (fma(2.0, x1, x[i]) + x2)))
        x2, x1 = x1, x[i]
        y2, y1 = y1, y
        result[i] = y
    return result


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def swak_butter(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 20,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Swiss Army Knife Butterworth Filter (SWAK_BUTTER)"""
    # Validate Arguments
    close = verify_series(close)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    # TA-Lib takes a length up to 10000; a longer one computes natively.
    if Imports["talib"] and talib and length <= 10000:
        from talib import SWAK_BUTTER

        butter = SWAK_BUTTER(close, length)
    else:
        alpha = two_pole_alpha(length)
        om = 1.0 - alpha
        butter = Series(_swak_butter_loop(close.to_numpy(dtype=float), alpha * alpha / 4.0, 2.0 * om, -(om * om)), index=close.index)

    # Offset
    butter = apply_offset(butter, offset)

    butter = apply_fill(butter, **kwargs)

    # Name and Categorize it
    butter.name = f"SWAKBUTTER_{length}"
    butter.category = "overlap"

    return butter


swak_butter.__doc__ = """Swiss Army Knife Butterworth Filter (SWAK_BUTTER)

John Ehlers' two-pole Butterworth low-pass filter from his "Swiss Army Knife"
family: a smoother of the close with little lag for its smoothness. Seeded as
TA-Lib's SWAK_BUTTER: the inputs and values before the first bar repeat the
first close, so it starts on the first close.

Sources:
    Ehlers, J. F. (2006), "Swiss Army Knife Indicator", Technical Analysis
    of Stocks & Commodities 24(1).

Calculation:
    Default Inputs:
        length=20
    B = 2.415 * (1 - cos(2 * pi / length)), ALPHA = -B + sqrt(B ** 2 + 2 * B)
    BUTTER = ALPHA ** 2 / 4 * (close + 2 * close[1] + close[2])
             + 2 * (1 - ALPHA) * BUTTER[1] - (1 - ALPHA) ** 2 * BUTTER[2]

Args:
    close (pd.Series): Series of 'close's
    length (int): The cutoff period. Default: 20
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
