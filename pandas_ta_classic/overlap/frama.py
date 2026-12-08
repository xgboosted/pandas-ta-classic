# Fractal Adaptive Moving Average (FRAMA)
import math
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import fma, njit


@njit(cache=True)
def _frama_loop(price: np.ndarray, high1: np.ndarray, low1: np.ndarray, length: int) -> np.ndarray:
    """FRAMA in the operations of ta_FRAMA.c, from the extremes of each half window; seeded with the price on bar ``length - 1``."""
    half = length // 2
    exp_scale = -4.6 / 0.6931471805599453
    result = np.full(price.size, np.nan)
    previous = price[length - 1]
    for i in range(length, price.size):
        high2, low2 = high1[i - half], low1[i - half]  # the older half
        r1, r2 = high1[i] - low1[i], high2 - low2
        r = max(high1[i], high2) - min(low1[i], low2)
        # R1 + R2 <= R is the clamp at alpha 1, and a window without a range in either half
        # has no dimension: both follow the price, as TA-Lib's FRAMA does.
        if r1 > 0.0 and r2 > 0.0 and r1 + r2 > r:
            alpha = math.exp(exp_scale * math.log((r1 + r2) / r))
            previous = fma(1.0 - alpha, previous, alpha * price[i])
        else:
            previous = price[i]
        result[i] = previous
    return result


@nan_on_short_input
@skip_leading_nan("high", "low", interior=True)
def frama(
    high: Series,
    low: Series,
    length: Annotated[int, Bound(gt=1)] = 16,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Fractal Adaptive Moving Average (FRAMA)"""
    # Validate Arguments
    if length % 2:
        raise ValueError(f"frama() length must be an even integer, got {length}")
    high = verify_series(high, length + 1)
    low = verify_series(low, length + 1)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import FRAMA

        frama = FRAMA(high, low, length)
    else:
        half = length // 2
        price = (high + low) / 2.0
        # The extremes of the recent half; the older half's are these, half a window earlier.
        high1, low1 = high.rolling(half).max(), low.rolling(half).min()
        values = _frama_loop(*(x.to_numpy(dtype=float) for x in (price, high1, low1)), length)
        frama = Series(values, index=high.index)

    # Offset
    frama = apply_offset(frama, offset)

    frama = apply_fill(frama, **kwargs)

    # Name and Categorize it
    frama.name = f"FRAMA_{length}"
    frama.category = "overlap"

    return frama


frama.__doc__ = """Fractal Adaptive Moving Average (FRAMA)

John Ehlers' EMA whose smoothing follows the fractal dimension of the window:
fast in a trend (dimension near 1), slow in a range (near 2).

The native path computes as TA-Lib's FRAMA does, operation for operation,
and returns its values bit for bit.

Sources:
    Ehlers, J. F. (2005), "Fractal Adaptive Moving Average", Technical
    Analysis of Stocks & Commodities 23(10).

Calculation:
    Default Inputs:
        length=16 (even)
    N1 = (MAX(high, n/2) - MIN(low, n/2)) / (n/2) over the recent half
    N2 = the same over the older half, N3 = (MAX(high, n) - MIN(low, n)) / n
    D = (log(N1 + N2) - log(N3)) / log(2)
    ALPHA = exp(-4.6 * (D - 1)), clipped to 0.01..1
    FRAMA = ALPHA * (high + low) / 2 + (1 - ALPHA) * FRAMA[1]

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    length (int): It's period, an even number. Default: 16
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
