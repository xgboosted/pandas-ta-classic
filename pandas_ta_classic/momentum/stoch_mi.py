# Stochastic Momentum Index (STOCH_MI)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _windows_in_order, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit
from pandas_ta_classic.utils._talib_stages import ema_stage, ema_weights


@njit(cache=True)
def _stoch_mi_loop(
    distance: np.ndarray,
    window_range: np.ndarray,
    start: int,
    fast: int,
    slow: int,
    signal: int,
    slow_w: tuple[float, float],
    fast_w: tuple[float, float],
    signal_w: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """SMI and its signal, in the operations of ta_SMI.c."""
    # The slow EMA first, then the fast one, as TA-Lib's SMI: the order decides the seeds.
    numerator = ema_stage(ema_stage(distance, start, slow, *slow_w), start + slow - 1, fast, *fast_w)
    denominator = ema_stage(ema_stage(window_range, start, slow, *slow_w), start + slow - 1, fast, *fast_w)
    first = start + slow + fast - 2
    smi = np.full(distance.size, np.nan)
    for i in range(first, distance.size):
        half_range = 0.5 * denominator[i]
        # A window that never had a range reads 0, as TA-Lib's SMI does.
        smi[i] = 100.0 * numerator[i] / half_range if half_range > 0.0 else 0.0
    return smi, ema_stage(smi, first, signal, *signal_w)


@nan_on_short_input
@skip_leading_nan("high", "low", "close", interior=True)
def stoch_mi(
    high: Series,
    low: Series,
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 13,
    fast: Annotated[int, Bound(gt=1)] = 2,
    slow: Annotated[int, Bound(gt=1)] = 25,
    signal: Annotated[int, Bound(gt=1)] = 9,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Stochastic Momentum Index (STOCH_MI)"""
    # Validate Arguments
    _windows_in_order("stoch_mi", fast=fast, slow=slow)
    _length = length + fast + slow + signal - 3
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import SMI

        smi, smi_signal = SMI(high, low, close, length, fast, slow, signal)
    else:
        highest = high.rolling(length).max()
        lowest = low.rolling(length).min()
        distance = (close - (highest + lowest) * 0.5).to_numpy(dtype=float)
        window_range = (highest - lowest).to_numpy(dtype=float)
        weights = ema_weights(slow), ema_weights(fast), ema_weights(signal)
        smi_values, signal_values = _stoch_mi_loop(distance, window_range, length - 1, fast, slow, signal, *weights)
        smi, smi_signal = Series(smi_values, index=close.index), Series(signal_values, index=close.index)

    # Offset
    smi, smi_signal = apply_offset([smi, smi_signal], offset)

    smi, smi_signal = apply_fill([smi, smi_signal], **kwargs)

    # Name and Categorize it
    _props = f"_{length}_{fast}_{slow}_{signal}"
    smi.name = f"STOCHMI{_props}"
    smi_signal.name = f"STOCHMIs{_props}"
    smi.category = smi_signal.category = "momentum"

    df = DataFrame({smi.name: smi, smi_signal.name: smi_signal})
    df.name = f"STOCHMI{_props}"
    df.category = "momentum"

    return df


stoch_mi.__doc__ = """Stochastic Momentum Index (STOCH_MI)

William Blau's Stochastic Momentum Index: the close's distance from the
middle of the window's range, as a percentage of half that range, both
smoothed by two EMAs. TA-Lib calls it SMI; ``smi`` here is a different
indicator, Blau's SMI Ergodic of the TSI.

The native path computes as TA-Lib's SMI does, operation for operation,
and returns its values bit for bit.

Sources:
    Blau, W. (1993), "Stochastic Momentum", Technical Analysis of Stocks &
    Commodities 11(1).

Calculation:
    Default Inputs:
        length=13, fast=2, slow=25, signal=9
    HH = MAX(high, length), LL = MIN(low, length)
    STOCHMI = 100 * EMA(EMA(close - (HH + LL) / 2, slow), fast)
                  / (0.5 * EMA(EMA(HH - LL, slow), fast))
    STOCHMIs = EMA(STOCHMI, signal)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): The window of the highest high and lowest low, at least 2. Default: 13
    fast (int): The period of the second EMA, at least 2. Default: 2
    slow (int): The period of the first EMA, at least 2. Default: 25
    signal (int): The period of the signal EMA, at least 2. Default: 9
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: STOCHMI and STOCHMIs columns.
"""
