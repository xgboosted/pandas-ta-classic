# Wilder Swing Index (SI)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _name_tokens, nan_on_short_input


def _greater(a: Series, b: Series) -> Series:
    """C's ``max(a, b)`` macro, ``a > b ? a : b``: the operands' order decides a tie of signed zeros."""
    return a.where(a > b, b)


def _swing_index(open_: Series, high: Series, low: Series, close: Series, limit: float) -> Series:
    """Wilder's swing index of each bar against the bar before it, in the operations of ta_SI.c."""
    prev_close, prev_open = close.shift(1), open_.shift(1)
    body, prev_body = close - open_, prev_close - prev_open
    move = close - prev_close + 0.5 * body + 0.25 * prev_body
    to_high = (high - prev_close).abs()
    to_low = (low - prev_close).abs()
    k = _greater(to_high, to_low)
    # Wilder's three cases of R are this one max, since the bar's range is to_high + to_low or |to_high - to_low|.
    r = _greater(_greater(to_high - 0.5 * to_low, to_low - 0.5 * to_high), (high - low).abs()) + 0.25 * prev_body.abs()
    # A bar with no move to weigh (R == 0) swings by nothing, as TA-Lib's SI reads.
    si = (50.0 * (move / r.where(r != 0)) * (k / limit)).mask(r == 0, 0.0)
    return si.mask(prev_close.isna() | r.isna())


@nan_on_short_input
def si(
    open_: Series,
    high: Series,
    low: Series,
    close: Series,
    limit: Annotated[float, Bound(ge=1e-8)] = 3.0,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Wilder Swing Index (SI)"""
    # Validate Arguments
    open_ = verify_series(open_, 2)
    high = verify_series(high, 2)
    low = verify_series(low, 2)
    close = verify_series(close, 2)
    offset = get_offset(offset)

    if open_ is None or high is None or low is None or close is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import SI

        si = SI(open_, high, low, close, float(limit))
    else:
        si = _swing_index(open_, high, low, close, limit)

    # Offset
    si = apply_offset(si, offset)

    si = apply_fill(si, **kwargs)

    # Name and Categorize it
    si.name = "SI" + _name_tokens(("limit", limit, 3.0))
    si.category = "momentum"

    return si


si.__doc__ = """Wilder Swing Index (SI)

J. Welles Wilder's measure of each bar's swing against the bar before it,
from the opens, highs, lows and closes, scaled by the limit move.

The native path computes as TA-Lib's SI does, operation for operation,
and returns its values bit for bit.

Sources:
    Wilder, J. W. (1978), "New Concepts in Technical Trading Systems".

Calculation:
    Default Inputs:
        limit=3.0
    A = |high - close[1]|, B = |low - close[1]|, C = high - low, D = |close[1] - open[1]|
    R = A - B / 2 + D / 4 if A is the largest, B - A / 2 + D / 4 if B is,
        else C + D / 4
    K = max(A, B)
    SI = 50 * (close - close[1] + (close - open) / 2 + (close[1] - open[1]) / 4) / R * K / limit

Args:
    open_ (pd.Series): Series of 'open's
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    limit (float): The limit move of the market, at least 1e-8 as on TA-Lib.
        Default: 3.0
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
