# Triple Exponential Moving Average (TEMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, Options, nan_on_short_input

from .ema import _ema_chain, _ema_chain_weighted


@nan_on_short_input
def tema(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Annotated[Any, Options(adjust=Flag(False), sma=Flag(True))],
) -> Series:
    """Indicator: Triple Exponential Moving Average (TEMA)"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)
    # The fill applies to the result only: forwarded, it filled the inner warm-up and changed real values
    fill_kwargs = {key: kwargs.pop(key) for key in ("fillna", "fill_method") if key in kwargs}
    # ema's options, forwarded to every ema() of the chain; TA-Lib cannot express them
    adjust = kwargs.get("adjust")
    seed_sma = kwargs.get("sma")

    # Calculate Result
    if Imports["talib"] and talib and not adjust and seed_sma:
        from talib import TEMA

        tema = TEMA(close, length)
    else:
        if adjust:
            emas = _ema_chain(close, length, 3, **kwargs)
            ema1, ema2, ema3 = emas[0], emas[1], emas[2]
            tema = 3 * (ema1 - ema2) + ema3
        else:
            arr = close.to_numpy(dtype=np.float64, na_value=np.nan)
            out = _ema_chain_weighted(arr, length, 3, 0, np.array([3.0, -3.0, 1.0], dtype=np.float64), bool(seed_sma))
            tema = Series(out, index=close.index)

    # Offset
    tema = apply_offset(tema, offset)

    tema = apply_fill(tema, **fill_kwargs)

    # Name & Category
    tema.name = f"TEMA_{length}"
    tema.category = "overlap"

    return tema


tema.__doc__ = """Triple Exponential Moving Average (TEMA)

A less laggy Exponential Moving Average.

Sources:
    https://ta-lib.org/functions/tema.html

Calculation:
    Default Inputs:
        length=10
    EMA = Exponential Moving Average
    ema1 = EMA(close, length)
    ema2 = EMA(ema1, length)
    ema3 = EMA(ema2, length)
    TEMA = 3 * (ema1 - ema2) + ema3

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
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
    pd.Series: New feature generated.
"""
