# Accumulation/Distribution Oscillator (ADOSC)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _windows_in_order, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit

from .ad import ad


@njit(cache=True)
def _adosc_loop(ad_arr, fastk, slowk, slow):
    m = ad_arr.shape[0]
    fast_ema = ad_arr[0]
    slow_ema = ad_arr[0]
    result = np.full(m, np.nan)
    for i in range(1, m):
        fast_ema = fastk * ad_arr[i] + (1 - fastk) * fast_ema
        slow_ema = slowk * ad_arr[i] + (1 - slowk) * slow_ema
        if i >= slow - 1:
            result[i] = fast_ema - slow_ema
    return result


@nan_on_short_input
@skip_leading_nan("high", "low", "close", "volume", interior=True)
def adosc(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    open_: Series | None = None,
    fast: Annotated[int, Bound(gt=0)] = 3,
    slow: Annotated[int, Bound(gt=0)] = 10,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Accumulation/Distribution Oscillator"""
    # Validate Arguments
    _windows_in_order("adosc", fast=fast, slow=slow)
    _length = max(fast, slow)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    volume = verify_series(volume, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib and open_ is None and fast > 1:
        from talib import ADOSC

        adosc = ADOSC(high, low, close, volume, fast, slow)
    else:
        ad_ = ad(high=high, low=low, close=close, volume=volume, open_=open_)
        ad_arr = ad_.to_numpy(dtype=float)

        # TA-Lib ADOSC: seed both EMAs with AD[0] (scalar seed, not SMA)
        fastk = 2.0 / (fast + 1)
        slowk = 2.0 / (slow + 1)
        result = _adosc_loop(ad_arr, fastk, slowk, slow)

        adosc = Series(result, index=close.index)

    # Offset
    adosc = apply_offset(adosc, offset)

    adosc = apply_fill(adosc, **kwargs)

    # Name and Categorize it
    adosc.name = f"ADOSC_{fast}_{slow}"
    adosc.category = "volume"

    return adosc


adosc.__doc__ = """Accumulation/Distribution Oscillator or Chaikin Oscillator

Accumulation/Distribution Oscillator indicator utilizes
Accumulation/Distribution and treats it similarly to MACD
or APO.

Sources:
    https://www.investopedia.com/articles/active-trading/031914/understanding-chaikin-oscillator.asp

Calculation:
    Default Inputs:
        fast=3, slow=10
    AD = Accum/Dist
    ad = AD(high, low, close, volume, open)
    fast_ad = EMA(ad, fast)
    slow_ad = EMA(ad, slow)
    ADOSC = fast_ad - slow_ad

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    open_ (pd.Series, optional): Series of 'open's. When given, close - open
        replaces the close location value. Default: None
    volume (pd.Series): Series of 'volume's
    fast (int): The short period. At most slow. Default: 3
    slow (int): The long period. Default: 10
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
