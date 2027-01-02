# Double Exponential Moving Average (DEMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, Options, nan_on_short_input

from .ema import _ema_chain, _ema_chain_weighted


@nan_on_short_input
def dema(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Annotated[Any, Options(adjust=Flag(False), sma=Flag(True))],
) -> Series:
    """Indicator: Double Exponential Moving Average (DEMA)"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)
    # The fill applies to the result only: forwarded, it filled the inner warm-up and changed real values
    fill_kwargs = {key: kwargs.pop(key) for key in ("fillna", "fill_method") if key in kwargs}
    # ema's options, forwarded to both ema() of the chain, as tema does; TA-Lib
    # cannot express them. dema accepted and ignored them (#340).
    adjust = kwargs.get("adjust")
    seed_sma = kwargs.get("sma")

    # Calculate Result
    if Imports["talib"] and talib and not adjust and seed_sma:
        from talib import DEMA

        dema = DEMA(close, length)
    else:
        if adjust:
            emas = _ema_chain(close, length, 2, **kwargs)
            ema1, ema2 = emas[0], emas[1]
            dema = 2 * ema1 - ema2
        else:
            arr = close.to_numpy(dtype=np.float64, na_value=np.nan)
            out = _ema_chain_weighted(arr, length, 2, 0, np.array([2.0, -1.0], dtype=np.float64), bool(seed_sma))
            dema = Series(out, index=close.index)

    # Offset
    dema = apply_offset(dema, offset)
    dema = apply_fill(dema, **fill_kwargs)

    # Name & Category
    dema.name = f"DEMA_{length}"
    dema.category = "overlap"

    return dema


dema.__doc__ = """Double Exponential Moving Average (DEMA)

The Double Exponential Moving Average attempts to a smoother average with less
lag than the normal Exponential Moving Average (EMA).

Sources:
    https://ta-lib.org/functions/dema.html

Calculation:
    Default Inputs:
        length=10
    EMA = Exponential Moving Average
    ema1 = EMA(close, length)
    ema2 = EMA(ema1, length)

    DEMA = 2 * ema1 - ema2

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    adjust (bool): ema's adjust, for both EMAs. Default: False
    sma (bool): ema's sma seed, for both EMAs. Default: True
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
