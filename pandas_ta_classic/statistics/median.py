# Median (MEDIAN)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _pos_int, _sorted_window_pairs, nan_on_short_input


@nan_on_short_input
def median(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 30,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Median"""
    # Validate Arguments
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=1, lt=length + 1)
    close = verify_series(close, max(length, min_periods))
    offset = get_offset(offset)

    # Pure numpy for cross-version determinism.
    values = close.values.astype(np.float64)
    n = len(values)
    result_arr = np.full(n, np.nan, dtype=np.float64)
    # The middle value of an odd window, the mean of the two middle values of an even one
    pairs = _sorted_window_pairs(values, length, (length - 1) // 2)
    result_arr[length - 1 :] = pairs[:, : 2 - length % 2].mean(axis=1)
    if min_periods < length:
        for pos in range(min_periods - 1, length - 1):
            result_arr[pos] = np.median(values[: pos + 1])
    median = Series(result_arr, index=close.index, dtype=np.float64)

    # Offset
    median = apply_offset(median, offset)

    median = apply_fill(median, **kwargs)

    # Name & Category
    median.name = f"MEDIAN_{length}"
    median.category = "statistics"

    return median


median.__doc__ = """Rolling Median

Rolling Median over 'n' periods. Sibling of a Simple Moving Average.

Sources:
    https://www.incrediblecharts.com/indicators/median_price.php

Calculation:
    Default Inputs:
        length=30
    MEDIAN = close.rolling(length).median()

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 30
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    min_periods (int): Minimum observations required. Default: length
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
