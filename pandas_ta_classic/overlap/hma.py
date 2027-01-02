# Hull Moving Average (HMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, nan_on_short_input
from pandas_ta_classic.utils._njit import njit

from .wma import _wma_nb


@njit(cache=True)
def _hma_nb(arr: np.ndarray, length: int, half_length: int, sqrt_length: int) -> np.ndarray:
    """Fused three-stage WMA pipeline for HMA in a single kernel call."""
    n = arr.size
    if length + sqrt_length - 1 > n:
        return np.full(n, np.nan)
    wmaf = _wma_nb(arr, half_length, True, 0)
    wmas = _wma_nb(arr, length, True, 0)
    for i in range(length - 1, n):
        a = wmaf[i]
        b = wmas[i]
        if a == b and np.isinf(a):
            wmaf[i] = np.nan
        else:
            wmaf[i] = 2.0 * a - b
    return _wma_nb(wmaf, sqrt_length, True, length - 1)


@nan_on_short_input
def hma(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 10,  # the half-length WMA needs length >= 2
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Hull Moving Average (HMA)"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    half_length = int(length / 2)
    sqrt_length = int(np.sqrt(length))

    hma = Series(_hma_nb(close.to_numpy(dtype=np.float64), length, half_length, sqrt_length), index=close.index)

    # Offset
    hma = apply_offset(hma, offset)

    hma = apply_fill(hma, **kwargs)

    # Name & Category
    hma.name = f"HMA_{length}"
    hma.category = "overlap"

    return hma


hma.__doc__ = """Hull Moving Average (HMA)

The Hull Moving Average attempts to reduce or remove lag in moving
averages.

Sources:
    https://alanhull.com/hull-moving-average

Calculation:
    Default Inputs:
        length=10
    WMA = Weighted Moving Average
    half_length = int(0.5 * length)
    sqrt_length = int(sqrt(length))

    wmaf = WMA(close, half_length)
    wmas = WMA(close, length)
    HMA = WMA(2 * wmaf - wmas, sqrt_length)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
