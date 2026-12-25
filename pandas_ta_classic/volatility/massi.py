# Mass Index (MASSI)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.ema import ema
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, _windows_in_order, nan_on_short_input


@nan_on_short_input
def massi(
    high: Series,
    low: Series,
    fast: Annotated[int, Bound(gt=0)] = 9,
    slow: Annotated[int, Bound(gt=0)] = 25,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Mass Index (MASSI)"""
    # Validate arguments
    _windows_in_order("massi", fast=fast, slow=slow)
    _length = max(fast, slow)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    offset = get_offset(offset)
    # The fill applies to the result only: forwarded, it filled the inner warm-up and changed real values
    fill_kwargs = {key: kwargs.pop(key) for key in ("fillna", "fill_method") if key in kwargs}

    if high is None or low is None:
        return None

    # Calculate Result
    # An epsilon range made both EMAs epsilon and their ratio exactly 1, so a
    # window with no range at all summed to `slow` -- 25 by default, an entirely
    # ordinary MASSI reading and indistinguishable from one. Exact zeros divide
    # 0/0, and the window reads 0.0 instead: the convention TA-Lib applies for a
    # degenerate window; see tests/contracts/test_degenerate_input.py. The divisor alone
    # carries the mask, because an EMA of non-negative ranges is zero only where
    # every range feeding it is.
    high_low_range = high - low
    hl_ema1 = ema(close=high_low_range, length=fast, **kwargs)
    hl_ema2 = ema(close=hl_ema1, length=fast, **kwargs)
    if hl_ema1 is None or hl_ema2 is None:
        return None

    hl_ratio = (hl_ema1 / hl_ema2.where(hl_ema2 != 0)).mask(hl_ema2 == 0, 0.0)
    massi = hl_ratio.rolling(slow, min_periods=slow).sum()

    # Offset
    massi = apply_offset(massi, offset)

    massi = apply_fill(massi, **fill_kwargs)

    # Name and Categorize it
    massi.name = f"MASSI_{fast}_{slow}"
    massi.category = "volatility"

    return massi


massi.__doc__ = """Mass Index (MASSI)

The Mass Index is a non-directional volatility indicator that utilitizes the
High-Low Range to identify trend reversals based on range expansions.

Sources:
    https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/mass-index
    mi = sum(ema(high - low, 9) / ema(ema(high - low, 9), 9), length)

Calculation:
    Default Inputs:
        fast: 9, slow: 25
    EMA = Exponential Moving Average
    hl = high - low
    hl_ema1 = EMA(hl, fast)
    hl_ema2 = EMA(hl_ema1, fast)
    hl_ratio = hl_ema1 / hl_ema2
    MASSI = SUM(hl_ratio, slow)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    fast (int): The short period. At most slow. Default: 9
    slow (int): The long period. Default: 25
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    adjust (bool, optional): Forwarded to each ema(). Default: False
    sma (bool, optional): Forwarded to each ema(): seed it with an SMA.
        Default: True
    talib (bool, optional): Forwarded to each ema(). Default: False
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
