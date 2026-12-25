# Mean Absolute Deviation (MAD)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _pos_int, nan_on_short_input


@nan_on_short_input
def mad(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 30,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Mean Absolute Deviation"""
    # Validate Arguments
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=1, lt=length + 1)
    close = verify_series(close, max(length, min_periods))
    offset = get_offset(offset)

    if close is None:
        return None

    # Pure numpy for cross-version determinism.
    values = close.values.astype(np.float64)
    n = len(values)
    result_arr = np.full(n, np.nan, dtype=np.float64)
    if n >= length:
        windows = np.lib.stride_tricks.sliding_window_view(values, length)
        means = windows.mean(axis=1, keepdims=True)
        result_arr[length - 1 :] = np.abs(windows - means).mean(axis=1)
    if min_periods < length:
        for pos in range(min_periods - 1, min(length - 1, n)):
            w = values[: pos + 1]
            result_arr[pos] = np.abs(w - w.mean()).mean()
    mad = Series(result_arr, index=close.index, dtype=np.float64)

    # Offset
    mad = apply_offset(mad, offset)

    mad = apply_fill(mad, **kwargs)

    # Name & Category
    mad.name = f"MAD_{length}"
    mad.category = "statistics"

    return mad


mad.__doc__ = """Rolling Mean Absolute Deviation

Sources:

Calculation:
    Default Inputs:
        length=30
    mad = close.rolling(length).apply(lambda x: abs(x - x.mean()).mean())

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
