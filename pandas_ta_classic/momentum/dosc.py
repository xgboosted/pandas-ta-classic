# Derivative Oscillator (DOSC)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import _TAL_MAX_PERIOD, Bound, Flag, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit
from pandas_ta_classic.utils._talib_stages import ema_stage, ema_weights, mean_stage


@njit(cache=True)
def _talib_rsi(close: np.ndarray, length: int) -> np.ndarray:
    """RSI as ta_DOSC.c computes it: Wilder's averages, scaled by 1 / length, from the first ``length`` changes."""
    result = np.full(close.size, np.nan)
    inv_period = 1.0 / length
    gain = loss = 0.0
    for i in range(1, length + 1):
        change = close[i] - close[i - 1]
        up = max(0.0, change)
        gain += up
        loss += up - change
    loss *= inv_period
    gain *= inv_period
    for i in range(length, close.size):
        if i > length:
            change = close[i] - close[i - 1]
            loss *= length - 1
            gain *= length - 1
            up = max(0.0, change)
            gain += up
            loss += up - change
            loss *= inv_period
            gain *= inv_period
        total = gain + loss
        # No change in the window: the RSI stands in the middle, as TA-Lib's DOSC reads it.
        result[i] = 100.0 * (gain / total) if total > 0.0 else 50.0
    return result


@njit(cache=True)
def _dosc_loop(
    close: np.ndarray, length: int, first: int, second: int, signal: int, first_w: tuple[float, float], second_w: tuple[float, float]
) -> np.ndarray:
    """DOSC in the operations of ta_DOSC.c: RSI, two EMA stages, less their running-sum SMA."""
    smoothed = ema_stage(_talib_rsi(close, length), length, first, *first_w)
    smoothed = ema_stage(smoothed, length + first - 1, second, *second_w)
    return smoothed - mean_stage(smoothed, length + first + second - 2, signal)


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def dosc(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 14,
    first: Annotated[int, Bound(gt=1)] = 5,
    second: Annotated[int, Bound(gt=1)] = 3,
    signal: Annotated[int, Bound(gt=1)] = 9,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Derivative Oscillator (DOSC)"""
    # Validate Arguments
    close = verify_series(close, length + first + second + signal - 2)
    offset = get_offset(offset)

    # Calculate Result
    if Imports["talib"] and talib and max(length, first, second, signal) <= _TAL_MAX_PERIOD:
        from talib import DOSC

        dosc = DOSC(close, length, first, second, signal)
    else:
        values = _dosc_loop(close.to_numpy(dtype=float), length, first, second, signal, ema_weights(first), ema_weights(second))
        dosc = Series(values, index=close.index)

    # Offset
    dosc = apply_offset(dosc, offset)

    dosc = apply_fill(dosc, **kwargs)

    # Name and Categorize it
    dosc.name = f"DOSC_{length}_{first}_{second}_{signal}"
    dosc.category = "momentum"

    return dosc


dosc.__doc__ = """Derivative Oscillator (DOSC)

Constance Brown's oscillator: an RSI smoothed twice by EMAs, less a simple
moving average of itself.

The native path computes as TA-Lib's DOSC does, operation for operation,
and returns its values bit for bit.

Sources:
    Brown, C. (1999), "Technical Analysis for the Trading Professional".

Calculation:
    Default Inputs:
        length=14, first=5, second=3, signal=9
    S = EMA(EMA(RSI(close, length), first), second)
    DOSC = S - SMA(S, signal)

Args:
    close (pd.Series): Series of 'close's
    length (int): The RSI period, at least 2. Default: 14
    first (int): The period of the first EMA, at least 2. Default: 5
    second (int): The period of the second EMA, at least 2. Default: 3
    signal (int): The period of the SMA subtracted, at least 2. Default: 9
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
