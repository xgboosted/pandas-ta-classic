# KDJ (KDJ)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.rma import rma
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, nan_on_short_input


@nan_on_short_input
def kdj(
    high: Series | None = None,
    low: Series | None = None,
    close: Series | None = None,
    length: Annotated[int, Bound(gt=0)] = 9,
    signal: Annotated[int, Bound(gt=0)] = 3,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: KDJ (KDJ)"""
    # Validate Arguments
    _length = max(length, signal)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    highest_high = high.rolling(length).max()
    lowest_low = low.rolling(length).min()

    # A window with no range reads 0.0, TA-Lib's marker for a degenerate
    # window (see willr). The mask sits on the divisor, so a close outside a
    # zero range (malformed OHLC) reads 0.0 too rather than x/0.
    window_range = highest_high - lowest_low
    fastk = (100 * (close - lowest_low) / window_range).mask(window_range == 0, 0.0)

    k = rma(fastk, length=signal)
    if k is None:
        return None
    d = rma(k, length=signal)
    if d is None:
        return None
    j = 3 * k - 2 * d

    # Offset
    k, d, j = apply_offset([k, d, j], offset)

    k, d, j = apply_fill([k, d, j], **kwargs)

    # Name and Categorize it
    _params = f"_{length}_{signal}"
    k.name = f"K{_params}"
    d.name = f"D{_params}"
    j.name = f"J{_params}"
    k.category = d.category = j.category = "momentum"

    # Prepare DataFrame to return
    kdjdf = DataFrame({k.name: k, d.name: d, j.name: j})
    kdjdf.name = f"KDJ{_params}"
    kdjdf.category = "momentum"

    return kdjdf


kdj.__doc__ = """KDJ (KDJ)

The KDJ indicator is actually a derived form of the Slow
Stochastic with the only difference being an extra line
called the J line. The J line represents the divergence
of the %D value from the %K. The value of J can go
beyond [0, 100] for %K and %D lines on the chart.

Sources:
    https://www.prorealcode.com/prorealtime-indicators/kdj/
    https://docs.anychart.com/Stock_Charts/Technical_Indicators/Mathematical_Description#kdj

Calculation:
    Default Inputs:
        length=9, signal=3
    LL = low for last length periods
    HH = high for last length periods

    FAST_K = 100 * (close - LL) / (HH - LL)

    K = RMA(FAST_K, signal)
    D = RMA(K, signal)
    J = 3K - 2D

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): The FAST_K period. Default: 9
    signal (int): The smoothing period of K and D. Default: 3
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: K, D, J columns.
"""
