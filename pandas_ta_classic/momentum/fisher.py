# Fisher Transform (FISHER)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic.overlap.hl2 import hl2
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _fisher_loop(pos_arr, m, length):
    result = np.full(m, np.nan)
    v = 0.0
    previous = 0.0  # the recursion's seed, as in the source; not a value of any bar
    # Bar length - 1 holds the first full window, where TA-Lib's FISHER starts too.
    for i in range(length - 1, m):
        v = 0.66 * pos_arr[i] + 0.67 * v
        if v < -0.99:
            v = -0.999
        elif v > 0.99:
            v = 0.999
        previous = 0.5 * (np.log((1 + v) / (1 - v)) + previous)
        result[i] = previous
    return result


@nan_on_short_input
@skip_leading_nan("high", "low", interior=True)
def fisher(
    high: Series,
    low: Series,
    length: Annotated[int, Bound(gt=0)] = 9,
    signal: Annotated[int, Bound(gt=0)] = 1,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Fisher Transform (FISHT)"""
    # Validate Arguments
    _length = max(length, signal)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Calculate Result
    hl2_ = hl2(high, low)
    highest_hl2 = hl2_.rolling(length).max()
    lowest_hl2 = hl2_.rolling(length).min()

    # TradingView floors the range at 0.001 in price units, which decided the
    # result at small prices (#346). A window whose range is a float residue of
    # its price level is flat instead, and puts the price in the middle (0.0).
    hlr = highest_hl2 - lowest_hl2
    level = np.maximum(highest_hl2.abs(), lowest_hl2.abs())
    flat = hlr <= 1e-12 * level
    m = high.size

    pos_arr = ((hl2_ - lowest_hl2) / hlr.mask(flat) - 0.5).mask(flat, 0.0).to_numpy()
    fisher_arr = _fisher_loop(pos_arr, m, length)
    fisher = Series(fisher_arr, index=high.index)
    signalma = fisher.shift(signal)

    # Offset
    fisher, signalma = apply_offset([fisher, signalma], offset)

    fisher, signalma = apply_fill([fisher, signalma], **kwargs)

    # Name and Categorize it
    _props = f"_{length}_{signal}"
    fisher.name = f"FISHERT{_props}"
    signalma.name = f"FISHERTs{_props}"
    fisher.category = signalma.category = "momentum"

    # Prepare DataFrame to return
    data = {fisher.name: fisher, signalma.name: signalma}
    df = DataFrame(data)
    df.name = f"FISHERT{_props}"
    df.category = fisher.category

    return df


fisher.__doc__ = """Fisher Transform (FISHT)

Attempts to identify significant price reversals by normalizing prices over a
user-specified number of periods. A reversal signal is suggested when the
two lines cross.

TradingView floors the range of hl2 at 0.001 in price units, so its result
depends on the price unit. Here a window whose range is at most 1e-12 of its
price level is flat and puts the price in the middle of the range (position
0.0); every other window uses its exact range.

Sources:
    TradingView (Correlation >99%)

Calculation:
    Default Inputs:
        length=9, signal=1
    HL2 = hl2(high, low)
    HHL2 = HL2.rolling(length).max()
    LHL2 = HL2.rolling(length).min()

    HLR = HHL2 - LHL2
    position = ((HL2 - LHL2) / HLR) - 0.5
    position = 0.0 where HLR <= 1e-12 * max(|HHL2|, |LHL2|) (a flat window)

    v = 0
    previous = 0
    m = high.size
    FISHER = [np.nan for _ in range(0, length - 1)]
    for i in range(length - 1, m):
        v = 0.66 * position[i] + 0.67 * v
        if v < -0.99: v = -0.999
        if v >  0.99: v =  0.999
        previous = 0.5 * (np.log((1 + v) / (1 - v)) + previous)
        FISHER.append(previous)

    SIGNAL = FISHER.shift(signal)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    length (int): Fisher period. Default: 9
    signal (int): Fisher Signal period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: fisher, signal columns.
"""
