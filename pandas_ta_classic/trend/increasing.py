# Increasing (INCREASING)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input


@nan_on_short_input
def increasing(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 1,
    strict: Annotated[bool, Flag()] = False,
    asint: Annotated[bool, Flag()] = True,
    percent: Annotated[float | None, Bound(ge=0)] = None,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Increasing"""
    # Validate Arguments
    close = verify_series(close, length)
    drift = get_drift(drift)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    close_ = (1 + 0.01 * percent) * close if percent else close
    if strict:
        # Returns value as float64? Have to cast to bool
        increasing = close > close_.shift(drift)
        known = close.notna() & close_.shift(drift).notna()
        # Every one-bar step in the window. These shifts leave drift out: with it
        # they turned negative from drift=3 on and read later bars.
        for x in range(2, length + 1):
            increasing = increasing & (close.shift(x - 2) > close_.shift(x - 1))
            known &= close.shift(x - 2).notna() & close_.shift(x - 1).notna()

        increasing.fillna(0, inplace=True)
        increasing = increasing.astype(bool)
    else:
        increasing = close > close_.shift(length)
        known = close.notna() & close_.shift(length).notna()

    if asint:
        # 1.0 / 0.0, and NaN until the compared bars exist: it read 0 there
        increasing = increasing.astype(float).where(known)

    # Offset
    increasing = apply_offset(increasing, offset)

    increasing = apply_fill(increasing, **kwargs)

    # Name and Categorize it
    _percent = f"_{0.01 * percent}" if percent else ""
    _props = f"{'S' if strict else ''}INC{'p' if percent else ''}"
    increasing.name = f"{_props}_{length}{_percent}"
    increasing.category = "trend"

    return increasing


increasing.__doc__ = """Increasing

Returns True if the series is increasing over a period, False otherwise.
If the kwarg 'strict' is True, it returns True if it is continuously increasing
over the period. With 'asint' (the default) it returns 1.0 for True and 0.0
for False as float64, NaN until the compared bars exist.

Calculation:
    if strict:
        increasing = all(close.shift(x) > close.shift(x + 1) for x in range(max(length - 1, 1)))
    else:
        increasing = close > close.shift(length)  # close.shift(length) * (1 + percent / 100) with percent

    if asint:
        increasing = increasing.astype(float)  # NaN until the compared bars exist

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 1
    strict (bool): If True, checks if the series is continuously increasing over the last length bars. Default: False
    percent (float): In percent, 5 for 5%: the close must rise by more than this
        percent over the period (at each step with 'strict'). Default: None
    asint (bool): Return 1.0 / 0.0 (float64, NaN until the compared bars
        exist) instead of booleans (False there). Default: True
    drift (int): With 'strict', the close must also have risen from this many
        bars back; not used without it. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
