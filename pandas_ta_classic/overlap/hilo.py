# Gann High-Low Activator (HILO)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, OneOf, nan_on_short_input
from pandas_ta_classic.utils._njit import njit

from .ma import _ma_windows, ma


@njit(cache=True)
def _hilo_loop(close: np.ndarray, high_ma: np.ndarray, low_ma: np.ndarray):
    """Stateful Gann HiLo switch: a breakout picks the side, and the line follows that side's MA.

    Between breakouts the side holds while its MA moves on. NaN comparisons resolve to False just like
    pandas, so nothing is published before the first breakout.
    """
    m = close.shape[0]
    hilo = np.full(m, np.nan)
    long = np.full(m, np.nan)
    short = np.full(m, np.nan)
    side = 0
    for i in range(1, m):
        if close[i] > high_ma[i - 1]:
            side = 1
        elif close[i] < low_ma[i - 1]:
            side = -1
        if side == 1:
            hilo[i] = long[i] = low_ma[i]
        elif side == -1:
            hilo[i] = short[i] = high_ma[i]
    return hilo, long, short


@nan_on_short_input
def hilo(
    high: Series,
    low: Series,
    close: Series,
    high_length: Annotated[int, Bound(gt=0)] = 13,
    low_length: Annotated[int, Bound(gt=0)] = 21,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'sma',
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Gann HiLo (HiLo)"""
    # Validate Arguments
    _ma_windows(mamode, high_length=high_length, low_length=low_length)
    _length = max(high_length, low_length)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    high_ma = ma(mamode, high, length=high_length)
    if high_ma is None:
        return None
    low_ma = ma(mamode, low, length=low_length)
    if low_ma is None:
        return None

    hilo_arr, long_arr, short_arr = _hilo_loop(close.to_numpy(dtype=float), high_ma.to_numpy(dtype=float), low_ma.to_numpy(dtype=float))
    hilo = Series(hilo_arr, index=close.index)
    long = Series(long_arr, index=close.index)
    short = Series(short_arr, index=close.index)

    # A bar whose input is missing has no value; the state carries across it.
    missing = (high.isna() | low.isna() | close.isna()).to_numpy()
    hilo, long, short = (s.mask(missing) for s in (hilo, long, short))

    # Offset
    hilo, long, short = apply_offset([hilo, long, short], offset)
    hilo, long, short = apply_fill([hilo, long, short], **kwargs)

    # Name & Category
    _props = f"_{high_length}_{low_length}"
    data = {f"HILO{_props}": hilo, f"HILOl{_props}": long, f"HILOs{_props}": short}
    df = DataFrame(data, index=close.index)

    df.name = f"HILO{_props}"
    df.category = "overlap"

    return df


hilo.__doc__ = """Gann HiLo Activator(HiLo)

The Gann High Low Activator Indicator was created by Robert Krausz in a 1998
issue of Stocks & Commodities Magazine. It is a moving average based trend
indicator consisting of two different simple moving averages.

The indicator tracks both curves (of the highs and the lows). The close of the
bar defines which of the two gets plotted.

Increasing high_length and decreasing low_length better for short trades,
vice versa for long positions.

Sources:
    https://www.sierrachart.com/index.php?page=doc/StudiesReference.php&ID=447&Name=Gann_HiLo_Activator
    https://www.tradingtechnologies.com/help/x-study/technical-indicator-definitions/simple-moving-average-sma/
    https://www.tradingview.com/script/XNQSLIYb-Gann-High-Low/

Calculation:
    Default Inputs:
        high_length=13, low_length=21, mamode="sma"
    EMA = Exponential Moving Average
    HMA = Hull Moving Average
    SMA = Simple Moving Average # Default

    if "ema":
        high_ma = EMA(high, high_length)
        low_ma = EMA(low, low_length)
    elif "hma":
        high_ma = HMA(high, high_length)
        low_ma = HMA(low, low_length)
    else: # "sma"
        high_ma = SMA(high, high_length)
        low_ma = SMA(low, low_length)

    # A close above the previous bar's high_ma turns the side long, one below the
    # previous bar's low_ma short; between breakouts the side holds. The line
    # follows the current low_ma while long and the current high_ma while short.
    hilo, long, short = (Series(np.nan, index=close.index) for _ in range(3))
    side = 0
    for i in range(1, m):
        if close.iloc[i] > high_ma.iloc[i - 1]:
            side = 1
        elif close.iloc[i] < low_ma.iloc[i - 1]:
            side = -1
        if side == 1:
            hilo.iloc[i] = long.iloc[i] = low_ma.iloc[i]
        elif side == -1:
            hilo.iloc[i] = short.iloc[i] = high_ma.iloc[i]

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    high_length (int): It's period. Default: 13
    low_length (int): It's period. Default: 21
    mamode (str): See ```help(ta.ma)```. Default: 'sma'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: HILO (line), HILOl (the line while long), HILOs (the line while short) columns.
"""
