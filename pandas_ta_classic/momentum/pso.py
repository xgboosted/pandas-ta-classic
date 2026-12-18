# Premier Stochastic Oscillator (PSO)
import math
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit
from pandas_ta_classic.utils._talib_stages import ema_stage, ema_weights


@njit(cache=True)
def _pso_loop(close: np.ndarray, highest: np.ndarray, lowest: np.ndarray, length: int, smooth: int, beta: float, k: float) -> np.ndarray:
    """PSO in the operations of ta_PSO.c: the Fast-K centred and scaled, two EMA stages, tanh of half of it."""
    scaled = np.full(close.size, np.nan)
    for i in range(length - 1, close.size):
        window_range = highest[i] - lowest[i]
        # A window whose range is rounding next to its prices puts the close in the middle (50), as TA-Lib's PSO does.
        if abs(window_range) <= 1e-14 * (abs(highest[i]) + abs(lowest[i])):
            fast_k = 50.0
        else:
            fast_k = (close[i] - lowest[i]) / window_range * 100.0
        scaled[i] = 0.1 * (fast_k - 50.0)
    smoothed = ema_stage(ema_stage(scaled, length - 1, smooth, beta, k), length + smooth - 2, smooth, beta, k)
    result = np.full(close.size, np.nan)
    for i in range(length + 2 * smooth - 3, close.size):
        result[i] = math.tanh(0.5 * smoothed[i])
    return result


@nan_on_short_input
@skip_leading_nan("high", "low", "close", interior=True)
def pso(
    high: Series,
    low: Series,
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 8,
    smooth: Annotated[int, Bound(gt=0)] = 5,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Premier Stochastic Oscillator (PSO)"""
    # Validate Arguments
    _length = length + 2 * (smooth - 1)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import PSO

        pso = PSO(high, low, close, length, smooth)
    else:
        highest, lowest = high.rolling(length).max(), low.rolling(length).min()
        values = _pso_loop(*(x.to_numpy(dtype=float) for x in (close, highest, lowest)), length, smooth, *ema_weights(smooth))
        pso = Series(values, index=close.index)

    # Offset
    pso = apply_offset(pso, offset)

    pso = apply_fill(pso, **kwargs)

    # Name and Categorize it
    pso.name = f"PSO_{length}_{smooth}"
    pso.category = "momentum"

    return pso


pso.__doc__ = """Premier Stochastic Oscillator (PSO)

Lee Leibfarth's stochastic, normalized around zero, smoothed twice and
squashed into -1..1.

The native path computes as TA-Lib's PSO does, operation for operation,
and returns its values bit for bit.

Sources:
    Leibfarth, L. (2008), "Premier Stochastic Oscillator", Technical Analysis
    of Stocks & Commodities 26(8).

Calculation:
    Default Inputs:
        length=8, smooth=5
    NSK = 0.1 * (STOCHF %K(length) - 50)
    S = EMA(EMA(NSK, smooth), smooth)
    PSO = (exp(S) - 1) / (exp(S) + 1)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): The stochastic period. Default: 8
    smooth (int): The period of both EMAs. Default: 5
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
