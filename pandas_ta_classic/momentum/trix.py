# TRIX (TRIX)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.ema import ema
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, _positive_inputs, nan_on_short_input


@nan_on_short_input
@_positive_inputs("close")
def trix(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 30,
    signal: Annotated[int, Bound(gt=0)] = 9,
    scalar: Annotated[float, Bound()] = 100,
    talib: Annotated[bool, Flag()] = False,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Trix (TRIX)"""
    # Validate Arguments
    close = verify_series(close, max(length, signal))
    drift = get_drift(drift)
    offset = get_offset(offset)
    # The fill applies to the result only: forwarded, it filled the inner warm-up and changed real values
    fill_kwargs = {key: kwargs.pop(key) for key in ("fillna", "fill_method") if key in kwargs}

    if close is None:
        return None

    # Calculate Result — propagate talib to EMA so all three stages use same backend
    ema1 = ema(close=close, length=length, talib=talib, **kwargs)
    ema2 = ema(close=ema1, length=length, talib=talib, **kwargs)
    ema3 = ema(close=ema2, length=length, talib=talib, **kwargs)
    if ema1 is None or ema2 is None or ema3 is None:
        return None
    trix = scalar * (ema3 / ema3.shift(drift) - 1)

    trix_signal = trix.rolling(signal).mean()

    # Offset
    trix, trix_signal = apply_offset([trix, trix_signal], offset)

    trix, trix_signal = apply_fill([trix, trix_signal], **fill_kwargs)

    # Name & Category
    trix.name = f"TRIX_{length}_{signal}"
    trix_signal.name = f"TRIXs_{length}_{signal}"
    trix.category = trix_signal.category = "momentum"

    # Prepare DataFrame to return
    df = DataFrame({trix.name: trix, trix_signal.name: trix_signal})
    df.name = f"TRIX_{length}_{signal}"
    df.category = "momentum"

    return df


trix.__doc__ = """Trix (TRIX)

TRIX is a momentum oscillator to identify divergences.

Sources:
    https://www.tradingview.com/support/solutions/43000502331-trix/

Calculation:
    Default Inputs:
        length=30, signal=9, scalar=100, drift=1
    EMA = Exponential Moving Average
    SMA = Simple Moving Average
    ema1 = EMA(close, length)
    ema2 = EMA(ema1, length)
    ema3 = EMA(ema2, length)
    TRIX = scalar * (ema3 / ema3.shift(drift) - 1)
    Signal = SMA(TRIX, signal)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 30
    signal (int): The signal period. Default: 9
    scalar (float): How much to magnify. Default: 100
    drift (int): The difference period. Default: 1
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    adjust (bool, optional): Forwarded to each ema(). Default: False
    sma (bool, optional): Forwarded to each ema(): seed it with an SMA.
        Default: True
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: trix, signal columns.
"""
