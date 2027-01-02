# Quantile (QUANTILE)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _pos_int, _sorted_window_pairs, nan_on_short_input


@nan_on_short_input
def quantile(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 30,
    q: Annotated[float, Bound(gt=0, lt=1)] = 0.5,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Quantile"""
    # Validate Arguments
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=1, lt=length + 1)
    close = verify_series(close, max(length, min_periods))
    offset = get_offset(offset)

    # Pure numpy for cross-version determinism.
    values = close.values.astype(np.float64)
    n = len(values)
    result_arr = np.full(n, np.nan, dtype=np.float64)
    # np.quantile interpolates between the two values around position (length - 1) * q of the sorted window
    position = (length - 1) * q
    pairs = _sorted_window_pairs(values, length, int(position))
    result_arr[length - 1 :] = np.quantile(pairs, position - int(position), axis=1)
    if min_periods < length:
        for pos in range(min_periods - 1, length - 1):
            result_arr[pos] = np.quantile(values[: pos + 1], q)
    quantile = Series(result_arr, index=close.index, dtype=np.float64)

    # Offset
    quantile = apply_offset(quantile, offset)

    quantile = apply_fill(quantile, **kwargs)

    # Name & Category
    quantile.name = f"QTL_{length}_{q}"
    quantile.category = "statistics"

    return quantile


quantile.__doc__ = """Rolling Quantile

Sources:

Calculation:
    Default Inputs:
        length=30, q=0.5
    QUANTILE = close.rolling(length).quantile(q)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 30
    q (float): The quantile. Default: 0.5
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    min_periods (int): Minimum observations required. Default: length
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
