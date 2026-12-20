# Swiss Army Knife High-Pass Filter (SWAK_HP)
import math
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import fma, njit


@njit(cache=True)
def _swak_hp_loop(x: np.ndarray, c0: float, a1: float) -> np.ndarray:
    """y = c0 * (x - x[1]) + a1 * y[1], with x[1] = x[0] and y[1] = 0 before the first bar."""
    result = np.empty(x.size)
    x1 = x[0]
    y1 = 0.0
    for i in range(x.size):
        y = fma(a1, y1, c0 * (x[i] - x1))
        x1 = x[i]
        y1 = y
        result[i] = y
    # Bar 0 is the seed (0.0 whatever the data), not a value; TA-Lib publishes it.
    result[0] = np.nan
    return result


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def swak_hp(
    close: Series,
    # TA-Lib's lower limit: at length 4, cos(pi / 4) = sin(pi / 4) zeroes the denominator of ALPHA.
    length: Annotated[int, Bound(gt=4)] = 20,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Swiss Army Knife High-Pass Filter (SWAK_HP)"""
    # Validate Arguments
    close = verify_series(close)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    # TA-Lib takes a length up to 100000; a longer one computes natively.
    if Imports["talib"] and talib and length <= 100000:
        from talib import SWAK_HP

        hp = SWAK_HP(close, length)
    else:
        h = math.pi / length
        sh, ch = math.sin(h), math.cos(h)
        alpha = 2.0 * sh * (ch - sh) / (1.0 - 2.0 * sh * sh)
        hp = Series(_swak_hp_loop(close.to_numpy(dtype=float), 1.0 - alpha / 2.0, 1.0 - alpha), index=close.index)

    # Offset
    hp = apply_offset(hp, offset)

    hp = apply_fill(hp, **kwargs)

    # Name and Categorize it
    hp.name = f"SWAKHP_{length}"
    hp.category = "cycles"

    return hp


swak_hp.__doc__ = """Swiss Army Knife High-Pass Filter (SWAK_HP)

John Ehlers' one-pole high-pass filter from his "Swiss Army Knife" family: it
removes the cycles longer than ``length`` bars, the trend. Seeded as TA-Lib's
SWAK_HP: the input before the first bar repeats the first close and the
filter's earlier value is 0. TA-Lib publishes that seed, 0.0, on bar 0;
here bar 0 reads NaN, and a constant reads 0 from bar 1 on.

Sources:
    Ehlers, J. F. (2006), "Swiss Army Knife Indicator", Technical Analysis
    of Stocks & Commodities 24(1).

Calculation:
    Default Inputs:
        length=20
    H = pi / length
    ALPHA = 2 * sin(H) * (cos(H) - sin(H)) / (1 - 2 * sin(H) ** 2)
    HP = (1 - ALPHA / 2) * (close - close[1]) + (1 - ALPHA) * HP[1]

Args:
    close (pd.Series): Series of 'close's
    length (int): The cutoff period, at least 5. Default: 20
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
