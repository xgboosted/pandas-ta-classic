# Vertical Horizontal Filter (VHF)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, nan_on_short_input


@nan_on_short_input
def vhf(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 28,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Vertical Horizontal Filter (VHF)"""
    # Validate arguments
    close = verify_series(close, length)
    drift = get_drift(drift)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    hcp = close.rolling(length).max()
    lcp = close.rolling(length).min()
    diff = np.fabs(close.diff(drift))
    movement = diff.rolling(length).sum()
    # A window with neither movement nor range divides 0/0 and reads 0.0, the
    # convention TA-Lib applies throughout for a degenerate window; see
    # tests/contracts/test_degenerate_input.py. non_zero_range() cannot mark it here,
    # because the zero is in the numerator: it substituted an epsilon for
    # HCP - LCP and returned eps / 0 == inf.
    #
    # Both conditions are required, not just the divisor. At the default
    # drift=1 no movement does imply HCP == LCP, but at drift >= 2 an exactly
    # periodic close (1,2,1,2,... at drift=2) has every diff zero while the
    # window keeps its range; that is a real division by zero, and 0.0 -- which
    # reads as "not trending" -- is the one answer it must not give.
    #
    # HCP - LCP needs no abs(): a rolling max is never below the rolling min of
    # the same window, which is why the docstring formula has none.
    vhf = ((hcp - lcp) / movement).mask((movement == 0) & (hcp == lcp), 0.0)

    # Offset
    vhf = apply_offset(vhf, offset)

    vhf = apply_fill(vhf, **kwargs)

    # Name and Categorize it
    vhf.name = f"VHF_{length}"
    vhf.category = "trend"

    return vhf


vhf.__doc__ = """Vertical Horizontal Filter (VHF)

VHF was created by Adam White to identify trending and ranging markets.

Sources:
    https://www.incrediblecharts.com/indicators/vertical_horizontal_filter.php

Calculation:
    Default Inputs:
        length=28, drift=1
    HCP = Highest Close Price in Period
    LCP = Lowest Close Price in Period
    Change = abs(close - close.shift(drift))
    VHF = (HCP - LCP) / RollingSum[length] of Change

Args:
    close (pd.Series): Series of prices (usually close).
    length (int): The period length. Default: 28
    drift (int): The difference period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
