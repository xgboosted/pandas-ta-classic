# Laguerre Relative Strength Index (Laguerre RSI)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _name_tokens, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _lrsi_loop(c_arr, n, gamma):
    l0 = np.empty(n)
    l1 = np.empty(n)
    l2 = np.empty(n)
    l3 = np.empty(n)
    l0[0] = l1[0] = l2[0] = l3[0] = c_arr[0]
    for i in range(1, n):
        l0[i] = (1 - gamma) * c_arr[i] + gamma * l0[i - 1]
        l1[i] = -gamma * l0[i] + l0[i - 1] + gamma * l1[i - 1]
        l2[i] = -gamma * l1[i] + l1[i - 1] + gamma * l2[i - 1]
        l3[i] = -gamma * l2[i] + l2[i - 1] + gamma * l3[i - 1]
    return l0, l1, l2, l3


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def lrsi(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 14,
    gamma: Annotated[float, Bound(gt=0, lt=1)] = 0.5,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Laguerre RSI (LRSI)"""
    # Validate arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    c_arr = close.to_numpy(dtype=float)
    n = len(close)

    l0, l1, l2, l3 = _lrsi_loop(c_arr, n, gamma)

    # Calculate Laguerre RSI components (vectorized)
    cu = np.zeros(n)
    cd = np.zeros(n)

    cu += np.maximum(l0 - l1, 0)
    cd += np.maximum(l1 - l0, 0)
    cu += np.maximum(l1 - l2, 0)
    cd += np.maximum(l2 - l1, 0)
    cu += np.maximum(l2 - l3, 0)
    cd += np.maximum(l3 - l2, 0)

    denominator = cu + cd
    denominator = np.where(denominator == 0, 1, denominator)
    values = 100 * cu / denominator
    # Bar 0 seeds every filter with the close itself, so cu = cd = 0: no value yet.
    values[:1] = np.nan
    lrsi = Series(values, index=close.index)

    # Offset
    lrsi = apply_offset(lrsi, offset)

    lrsi = apply_fill(lrsi, **kwargs)

    # Name and Categorize it
    lrsi.name = f"LRSI_{length}" + _name_tokens(("gamma", gamma, 0.5))
    lrsi.category = "momentum"

    return lrsi


lrsi.__doc__ = """Laguerre RSI (LRSI)

The Laguerre RSI is a modified RSI indicator that uses Laguerre polynomials to
reduce lag and provide earlier signals. It adapts to price changes more quickly
than the standard RSI while maintaining smooth oscillations.

Sources:
    https://www.tradingview.com/script/w0hoT58L-Laguerre-RSI/
    https://www.mesasoftware.com/papers/Laguerre%20Filters.pdf

Calculation:
    Default Inputs:
        length=14, gamma=0.5

    Apply Laguerre filter with gamma coefficient:
    L0 = (1 - gamma) * Close + gamma * L0[1]
    L1 = -gamma * L0 + L0[1] + gamma * L1[1]
    L2 = -gamma * L1 + L1[1] + gamma * L2[1]
    L3 = -gamma * L2 + L2[1] + gamma * L3[1]

    Calculate ups and downs:
    CU = sum of (L0-L1, L1-L2, L2-L3) when positive
    CD = sum of (L0-L1, L1-L2, L2-L3) when negative (absolute)

    LRSI = 100 * CU / (CU + CD)

Args:
    close (pd.Series): Series of 'close's
    length (int): Used in the column name only: gamma alone sets the
        smoothing. Default: 14
    gamma (float): Laguerre filter coefficient (0 to 1). Default: 0.5
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
