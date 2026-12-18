# WaveTrend Oscillator (WAVETREND)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit
from pandas_ta_classic.utils._talib_stages import ema_stage, ema_weights, mean_stage


@njit(cache=True)
def _wavetrend_loop(
    typical: np.ndarray, channel: int, average: int, signal: int, channel_w: tuple[float, float], average_w: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """WT and its signal from the typical price, in the operations of ta_WAVETREND.c."""
    esa = ema_stage(typical, 0, channel, *channel_w)
    first_distance = channel - 1  # esa's seed bar
    distance = np.full(typical.size, np.nan)
    for i in range(first_distance, typical.size):
        distance[i] = typical[i] - esa[i]
        # On a price that stands still the EMA settles up to a few ulps beside it and stops. That residue is
        # no distance, but divided by its own average it reads +-1 / 0.015; TA-Lib's WAVETREND drops it too.
        if i >= channel and typical[i] == typical[i - 1] and esa[i] == esa[i - 1]:
            distance[i] = 0.0
    deviation = ema_stage(np.abs(distance), first_distance, channel, *channel_w)
    first_ci = 2 * first_distance  # deviation's seed bar
    ci = np.full(typical.size, np.nan)
    for i in range(first_ci, typical.size):
        scaled = 0.015 * deviation[i]
        # A price that never left its average has no deviation: CI reads 0, as TA-Lib's WAVETREND does.
        ci[i] = distance[i] / scaled if scaled > 0.0 else 0.0
    wt = ema_stage(ci, first_ci, average, *average_w)
    return wt, mean_stage(wt, first_ci + average - 1, signal)


@nan_on_short_input
@skip_leading_nan("high", "low", "close", interior=True)
def wavetrend(
    high: Series,
    low: Series,
    close: Series,
    channel: Annotated[int, Bound(gt=1)] = 10,
    average: Annotated[int, Bound(gt=0)] = 21,
    signal: Annotated[int, Bound(gt=0)] = 4,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: WaveTrend Oscillator (WAVETREND)"""
    # Validate Arguments
    _length = 2 * channel + average + signal - 3
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import WAVETREND

        wt, wt_signal = WAVETREND(high, low, close, channel, average, signal)
    else:
        typical = ((high + low + close) / 3.0).to_numpy(dtype=float)
        wt_values, signal_values = _wavetrend_loop(typical, channel, average, signal, ema_weights(channel), ema_weights(average))
        wt, wt_signal = Series(wt_values, index=close.index), Series(signal_values, index=close.index)

    # Offset
    wt, wt_signal = apply_offset([wt, wt_signal], offset)

    wt, wt_signal = apply_fill([wt, wt_signal], **kwargs)

    # Name and Categorize it
    _props = f"_{channel}_{average}_{signal}"
    wt.name = f"WT{_props}"
    wt_signal.name = f"WTs{_props}"
    wt.category = wt_signal.category = "momentum"

    df = DataFrame({wt.name: wt, wt_signal.name: wt_signal})
    df.name = f"WAVETREND{_props}"
    df.category = "momentum"

    return df


wavetrend.__doc__ = """WaveTrend Oscillator (WAVETREND)

LazyBear's WaveTrend: the typical price's distance from its EMA in units of
its mean deviation, as in a CCI, smoothed by an EMA, with an SMA signal line.

The native path computes as TA-Lib's WAVETREND does, operation for operation,
and returns its values bit for bit.

Sources:
    https://www.tradingview.com/script/2KE8wTuF-Indicator-WaveTrend-Oscillator-WT/

Calculation:
    Default Inputs:
        channel=10, average=21, signal=4
    AP = (high + low + close) / 3
    ESA = EMA(AP, channel)
    D = EMA(|AP - ESA|, channel)
    CI = (AP - ESA) / (0.015 * D)
    WT = EMA(CI, average)
    WTs = SMA(WT, signal)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    channel (int): The period of ESA and D, at least 2. Default: 10
    average (int): The period of the EMA of CI. Default: 21
    signal (int): The period of the signal SMA. Default: 4
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: WT and WTs columns.
"""
