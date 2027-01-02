# Money Flow Index (MFI)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.overlap.hlc3 import hlc3
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, _positive_inputs, nan_on_short_input, skip_leading_nan


@nan_on_short_input
@_positive_inputs("high", "low", "close")
@skip_leading_nan("high", "low", "close", "volume")
def mfi(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    length: Annotated[int, Bound(gt=1)] = 14,
    talib: Annotated[bool, Flag()] = False,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Money Flow Index (MFI)"""
    # Validate arguments
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    drift = get_drift(drift)
    offset = get_offset(offset)

    # Calculate Result
    # TA-Lib cannot express a non-default drift; run natively instead of ignoring it
    if Imports["talib"] and talib and drift == 1:
        from talib import MFI

        mfi = MFI(high, low, close, volume, length)
    else:
        typical_price = hlc3(high=high, low=low, close=close)
        raw_money_flow = typical_price * volume

        # where(), not a .loc assignment: assigning a Series aligns it by label,
        # which raises on a duplicated index label.
        previous_price = typical_price.shift(drift)
        change = typical_price - previous_price
        # Equal typical prices can round apart; TA-Lib reads a difference within this
        # share of the two prices as no move.
        tie = change.abs() <= 1e-14 * (typical_price.abs() + previous_price.abs())
        change = change.mask(tie & np.isfinite(change), 0.0)
        positive_flow = raw_money_flow.where(change > 0, 0.0)
        negative_flow = raw_money_flow.where(change < 0, 0.0)
        # The first `drift` bars have no previous price, so their flow is undefined,
        # not zero; a window that includes them is incomplete (TA-Lib and tulipy
        # start at bar `length`).
        positive_flow.iloc[:drift] = np.nan
        negative_flow.iloc[:drift] = np.nan

        psum = positive_flow.rolling(length).sum()
        nsum = negative_flow.rolling(length).sum()
        # A window with no price movement has no money flow in either
        # direction, so this divides 0/0. TA-Lib reads 0.0 there; see
        # tests/contracts/test_degenerate_input.py.
        denominator = psum + nsum
        mfi = (100 * psum / denominator).mask(denominator == 0, 0.0)

    # A bar whose input is missing has no value; the state carries across it.
    mfi = mfi.mask((high.isna() | low.isna() | close.isna() | volume.isna()).to_numpy())

    # Offset
    mfi = apply_offset(mfi, offset)

    mfi = apply_fill(mfi, **kwargs)

    # Name and Categorize it
    mfi.name = f"MFI_{length}"
    mfi.category = "volume"

    return mfi


mfi.__doc__ = """Money Flow Index (MFI)

Money Flow Index is an oscillator indicator that is used to measure buying and
selling pressure by utilizing both price and volume.

Sources:
    https://www.tradingview.com/wiki/Money_Flow_(MFI)

Calculation:
    Default Inputs:
        length=14, drift=1
    tp = typical_price = hlc3 = (high + low + close) / 3
    rmf = raw_money_flow = tp * volume

    pmf = pos_money_flow = SUM(rmf, length) if tp.diff(drift) > 0 else 0
    nmf = neg_money_flow = SUM(rmf, length) if tp.diff(drift) < 0 else 0
    Equal typical prices add to neither; a difference within 1e-14 of the sum of
    the two prices is rounding and reads as equal, as in TA-Lib.

    MFR = money_flow_ratio = pmf / nmf
    MFI = money_flow_index = 100 * pmf / (pmf + nmf)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    length (int): The sum period, at least 2. Default: 14
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    drift (int): The difference period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
