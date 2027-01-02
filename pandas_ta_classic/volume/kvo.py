# Klinger Volume Oscillator (KVO)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic.overlap.hlc3 import hlc3
from pandas_ta_classic.overlap.ma import _ma_windows, ma
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    signed_series,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, OneOf, _on_valid_rows, _windows_in_order, nan_on_short_input, skip_leading_nan


@nan_on_short_input
@skip_leading_nan("high", "low", "close", "volume")
def kvo(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    fast: Annotated[int, Bound(gt=0)] = 34,
    slow: Annotated[int, Bound(gt=0)] = 55,
    signal: Annotated[int, Bound(gt=0)] = 13,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'ema',
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame:
    """Indicator: Klinger Volume Oscillator (KVO)"""
    # Validate arguments
    _windows_in_order("kvo", fast=fast, slow=slow)
    _ma_windows(mamode, fast=fast, signal=signal)
    _length = max(fast, slow, signal)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    volume = verify_series(volume, _length)
    offset = get_offset(offset)

    # Calculate Result
    typical_price = hlc3(high, low, close)
    previous_price = typical_price.shift(1)
    change = typical_price - previous_price
    # Equal typical prices can round apart; a difference within this share of the two
    # prices is no direction.
    tie = change.abs() <= 1e-14 * (typical_price.abs() + previous_price.abs())
    signed_volume = volume * signed_series(typical_price).mask(tie & np.isfinite(change), 0.0)
    _kvo_fast = _on_valid_rows(signed_volume, lambda s: ma(mamode, s, length=fast))
    _kvo_slow = _on_valid_rows(signed_volume, lambda s: ma(mamode, s, length=slow))
    kvo = _kvo_fast - _kvo_slow
    kvo_signal = _on_valid_rows(kvo, lambda s: ma(mamode, s, length=signal))

    # Offset
    kvo, kvo_signal = apply_offset([kvo, kvo_signal], offset)

    kvo, kvo_signal = apply_fill([kvo, kvo_signal], **kwargs)

    # Name and Categorize it
    _props = f"_{fast}_{slow}_{signal}"
    kvo.name = f"KVO{_props}"
    kvo_signal.name = f"KVOs{_props}"
    kvo.category = kvo_signal.category = "volume"

    # Prepare DataFrame to return
    data = {kvo.name: kvo, kvo_signal.name: kvo_signal}
    df = DataFrame(data)
    df.name = f"KVO{_props}"
    df.category = kvo.category

    return df


kvo.__doc__ = """Klinger Volume Oscillator (KVO)

This indicator was developed by Stephen J. Klinger. It is designed to predict
price reversals in a market by comparing volume to price.

Sources:
    https://www.investopedia.com/terms/k/klingeroscillator.asp
    https://www.daytrading.com/klinger-volume-oscillator

Calculation:
    Default Inputs:
        fast=34, slow=55, signal=13
    EMA = Exponential Moving Average

    SV = volume * signed_series(HLC3)  # NaN on the first bar: no direction yet
    Equal typical prices have no direction (SV = 0); a difference within 1e-14 of
    the sum of the two prices is rounding and reads as equal.
    KVO = EMA(SV, fast) - EMA(SV, slow)
    Signal = EMA(KVO, signal)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    fast (int): The fast period. At most slow. Default: 34
    slow (int): The slow period. Default: 55
    signal (int): The signal period. Default: 13
    mamode (str): See ```help(ta.ma)```. Default: 'ema'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: KVO and Signal columns.
"""
