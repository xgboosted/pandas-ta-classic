# Ultimate Oscillator (UO)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, _name_tokens, _windows_in_order, nan_on_short_input


def _uo_native(high, low, close, fast, medium, slow, fast_w, medium_w, slow_w, drift):
    """Compute the Ultimate Oscillator without TA-Lib.

    Args:
        high (Series): High price series.
        low (Series): Low price series.
        close (Series): Close price series.
        fast (int): Fast period.
        medium (int): Medium period.
        slow (int): Slow period.
        fast_w (float): Fast period weight.
        medium_w (float): Medium period weight.
        slow_w (float): Slow period weight.
        drift (int): Periods to shift ``close`` for the previous-close column.

    Returns:
        Series: UO values scaled to 0-100.
    """
    prev_close = close.shift(drift)
    # maximum/minimum propagate NaN, so a missing previous close (the first
    # `drift` bars) yields a NaN true range instead of silently using high/low.
    # Otherwise bar 0 gets TR = high - low and publishes a value one bar before TA-Lib.
    max_h_or_pc = np.maximum(high, prev_close)
    min_l_or_pc = np.minimum(low, prev_close)

    bp = close - min_l_or_pc
    tr = max_h_or_pc - min_l_or_pc

    # A window with no true range has no buying pressure either, so each of
    # these divides 0/0. TA-Lib reads 0.0 there; see
    # tests/contracts/test_degenerate_input.py.
    def _pressure(length: int):
        denominator = tr.rolling(length).sum()
        return (bp.rolling(length).sum() / denominator).mask(denominator == 0, 0.0)

    fast_avg = _pressure(fast)
    medium_avg = _pressure(medium)
    slow_avg = _pressure(slow)

    total_weight = fast_w + medium_w + slow_w
    weights = (fast_w * fast_avg) + (medium_w * medium_avg) + (slow_w * slow_avg)
    return 100 * weights / total_weight


@nan_on_short_input
def uo(
    high: Series,
    low: Series,
    close: Series,
    fast: Annotated[int, Bound(gt=0)] = 7,
    medium: Annotated[int, Bound(gt=0)] = 14,
    slow: Annotated[int, Bound(gt=0)] = 28,
    fast_w: Annotated[float, Bound(gt=0)] = 4.0,
    medium_w: Annotated[float, Bound(gt=0)] = 2.0,
    slow_w: Annotated[float, Bound(gt=0)] = 1.0,
    talib: Annotated[bool, Flag()] = False,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Ultimate Oscillator (UO)"""
    # Validate arguments
    _windows_in_order("uo", fast=fast, medium=medium, slow=slow)
    _length = max(fast, medium, slow)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    drift = get_drift(drift)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    # TA-Lib cannot express a non-default drift, fast_w, medium_w, slow_w; run natively instead of ignoring it
    if Imports["talib"] and talib and fast_w == 4.0 and medium_w == 2.0 and slow_w == 1.0 and drift == 1:
        from talib import ULTOSC

        uo = ULTOSC(high, low, close, fast, medium, slow)
    else:
        uo = _uo_native(high, low, close, fast, medium, slow, fast_w, medium_w, slow_w, drift)

    # Offset
    uo = apply_offset(uo, offset)

    uo = apply_fill(uo, **kwargs)

    # Name and Categorize it
    uo.name = f"UO_{fast}_{medium}_{slow}" + _name_tokens(("fast_w", fast_w, 4.0), ("medium_w", medium_w, 2.0), ("slow_w", slow_w, 1.0))
    uo.category = "momentum"

    return uo


uo.__doc__ = """Ultimate Oscillator (UO)

The Ultimate Oscillator is a momentum indicator over three different
periods.  It attempts to correct false divergence trading signals.

Sources:
    https://www.tradingview.com/wiki/Ultimate_Oscillator_(UO)

Calculation:
    Default Inputs:
        fast=7, medium=14, slow=28,
        fast_w=4.0, medium_w=2.0, slow_w=1.0, drift=1
    min_low_or_pc  = close.shift(drift).combine(low, min)
    max_high_or_pc = close.shift(drift).combine(high, max)

    bp = buying pressure = close - min_low_or_pc
    tr = true range = max_high_or_pc - min_low_or_pc

    fast_avg = SUM(bp, fast) / SUM(tr, fast)
    medium_avg = SUM(bp, medium) / SUM(tr, medium)
    slow_avg = SUM(bp, slow) / SUM(tr, slow)

    total_weight = fast_w + medium_w + slow_w
    weights = (fast_w * fast_avg) + (medium_w * medium_avg) + (slow_w * slow_avg)
    UO = 100 * weights / total_weight

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    fast (int): The fast period. At most medium, which is at most slow. Default: 7
    medium (int): The medium period. Default: 14
    slow (int): The slow period. Default: 28
    fast_w (float): The weight of the fast average. Default: 4.0
    medium_w (float): The weight of the medium average. Default: 2.0
    slow_w (float): The weight of the slow average. Default: 1.0
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    drift (int): The difference period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
