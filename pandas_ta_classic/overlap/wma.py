# Weighted Moving Average (WMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _name_tokens, nan_on_short_input
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _wma_exact_window(arr: np.ndarray, start: int, length: int, asc: bool) -> tuple[float, float]:
    s = 0.0
    w = 0.0
    if asc:
        for j in range(length):
            x = arr[start + j]
            s += x
            w += (j + 1) * x
    else:
        for j in range(length):
            x = arr[start + j]
            s += x
            w += (length - j) * x
    return s, w


@njit(cache=True)
def _wma_nonfinite_window(arr: np.ndarray, start: int, length: int, asc: bool, total_weight: float) -> float:
    acc = 0.0
    for j in range(length):
        x = arr[start + j]
        if np.isnan(x):
            return np.nan
        acc += ((j + 1) if asc else (length - j)) * x
    return acc / total_weight


@njit(cache=True)
def _wma_step_exact(arr: np.ndarray, start: int, length: int, asc: bool) -> tuple[float, float, bool]:
    """Exact window sum and weighted sum plus whether every element in the window is finite."""
    s = 0.0
    w = 0.0
    all_fin = True
    if asc:
        for j in range(length):
            x = arr[start + j]
            if not np.isfinite(x):
                all_fin = False
            s += x
            w += (j + 1) * x
    else:
        for j in range(length):
            x = arr[start + j]
            if not np.isfinite(x):
                all_fin = False
            s += x
            w += (length - j) * x
    return s, w, all_fin


@njit(cache=True)
def _wma_needs_refresh(x_old: float, s: float, s_rem: float, length: int, inv_l_minus_1: float) -> bool:
    """True when dropping ``x_old`` cancels more than ~3 digits against the remaining sum."""
    if length < 4:
        return False
    ax = abs(x_old)
    return ax > 0.5 * abs(s) and ax * inv_l_minus_1 > 1e3 * abs(s_rem)


@njit(cache=True)
def _wma_nb(arr: np.ndarray, length: int, asc: bool, start: int = 0) -> np.ndarray:
    """O(N) sliding recurrence for WMA with periodic and spike-triggered exact refresh.

    Handles NaN and +-inf inline on the affected bars without branching on later
    values, so every bar ``i`` depends strictly on ``arr[:i + 1]``.
    """
    n = arr.size
    out = np.full(n, np.nan)
    if start + length > n:
        return out
    if length == 1:
        for i in range(start, n):
            out[i] = arr[i]
        return out

    total_weight = 0.5 * length * (length + 1)
    Lf = float(length)
    inv_l_minus_1 = 1.0 / (Lf - 1.0)
    s, w, finite = _wma_step_exact(arr, start, length, asc)
    out[start + length - 1] = (w / total_weight) if finite else _wma_nonfinite_window(arr, start, length, asc, total_weight)

    refresh = 256
    steps = 0
    for i in range(start + length, n):
        x_new = arr[i]
        x_old = arr[i - length]
        if finite and np.isfinite(x_new) and np.isfinite(x_old):
            steps += 1
            s_rem = s - x_old
            if steps == refresh or _wma_needs_refresh(x_old, s, s_rem, length, inv_l_minus_1):
                s, w, finite = _wma_step_exact(arr, i - length + 1, length, asc)
                steps = 0
            elif asc:
                w = w + Lf * x_new - s
                s = s_rem + x_new
            else:
                s_next = s_rem + x_new
                w = w + s_next - Lf * x_old
                s = s_next
            out[i] = w / total_weight
        else:
            out[i] = _wma_nonfinite_window(arr, i - length + 1, length, asc, total_weight)
            if np.isfinite(x_new):
                s, w, finite = _wma_step_exact(arr, i - length + 1, length, asc)
                steps = 0
            else:
                finite = False
    return out


@nan_on_short_input
def wma(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    asc: Annotated[bool, Flag()] = True,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Weighted Moving Average (WMA)"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    if Imports["talib"] and talib and asc:  # TA-Lib WMA has no descending weights
        from talib import WMA

        wma = WMA(close, length)
    else:
        wma = Series(_wma_nb(close.to_numpy(dtype=np.float64), length, asc), index=close.index)

    # Offset
    wma = apply_offset(wma, offset)

    wma = apply_fill(wma, **kwargs)

    # Name & Category
    wma.name = f"WMA_{length}" + _name_tokens(("asc", asc, True))
    wma.category = "overlap"

    return wma


wma.__doc__ = """Weighted Moving Average (WMA)

The Weighted Moving Average where the weights are linearly increasing and
the most recent data has the heaviest weight.

Sources:
    https://en.wikipedia.org/wiki/Moving_average#Weighted_moving_average

Calculation:
    Default Inputs:
        length=10, asc=True
    total_weight = 0.5 * length * (length + 1)
    weights_ = [1, 2, ..., length]  # Ascending
    weights = weights_ if asc else weights_[::-1]

    def linear_weights(w):
        def _compute(x):
            return (w * x).sum() / total_weight
        return _compute

    WMA = close.rolling(length).apply(linear_weights(weights), raw=True)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
    asc (bool): True: recent values weigh more. False: older values weigh
        more (computed natively, even with talib=True). Default: True
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
