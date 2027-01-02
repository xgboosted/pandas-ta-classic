# T3 (T3)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, Options, nan_on_short_input

from .ema import _ema_chain, _ema_chain_weighted


@nan_on_short_input
def t3(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    a: Annotated[float, Bound(gt=0, lt=1)] = 0.7,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Annotated[Any, Options(adjust=Flag(False), sma=Flag(True))],
) -> Series:
    """Indicator: T3"""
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
        from talib import T3

        t3 = T3(close, length, a)
    else:
        c1 = -a * a**2
        c2 = 3 * a**2 + 3 * a**3
        c3 = -6 * a**2 - 3 * a - 3 * a**3
        c4 = a**3 + 3 * a**2 + 3 * a + 1

        if adjust:
            emas = _ema_chain(close, length, 6, **kwargs)
            _, _, e3, e4, e5, e6 = emas
            t3 = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
        else:
            arr = close.to_numpy(dtype=np.float64, na_value=np.nan)
            weights = np.array([0.0, 0.0, c4, c3, c2, c1], dtype=np.float64)
            out = _ema_chain_weighted(arr, length, 6, 2, weights, bool(seed_sma))
            t3 = Series(out, index=close.index)

    # Offset
    t3 = apply_offset(t3, offset)

    t3 = apply_fill(t3, **fill_kwargs)

    # Name & Category
    t3.name = f"T3_{length}_{a}"
    t3.category = "overlap"

    return t3


t3.__doc__ = """Tim Tillson's T3 Moving Average (T3)

Tim Tillson's T3 Moving Average is considered a smoother and more responsive
moving average relative to other moving averages.

Sources:
    http://www.binarytribune.com/forex-trading-indicators/t3-moving-average-indicator/

Calculation:
    Default Inputs:
        length=10, a=0.7
    c1 = -a^3
    c2 = 3a^2 + 3a^3 = 3a^2 * (1 + a)
    c3 = -6a^2 - 3a - 3a^3
    c4 = a^3 + 3a^2 + 3a + 1

    ema1 = EMA(close, length)
    ema2 = EMA(ema1, length)
    ema3 = EMA(ema2, length)
    ema4 = EMA(ema3, length)
    ema5 = EMA(ema4, length)
    ema6 = EMA(ema5, length)
    T3 = c1 * ema6 + c2 * ema5 + c3 * ema4 + c4 * ema3

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
    a (float): 0 < a < 1. Default: 0.7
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
