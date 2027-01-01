# Short Run (SHORT_RUN)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, nan_on_short_input

from .decreasing import decreasing
from .increasing import increasing


@nan_on_short_input
def short_run(
    fast: Series,
    slow: Series,
    length: Annotated[int, Bound(gt=0)] = 2,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Short Run"""
    # Validate Arguments
    fast = verify_series(fast, length)
    slow = verify_series(slow, length)
    offset = get_offset(offset)

    # Calculate Result
    pt = decreasing(fast, length, asint=False) & increasing(slow, length, asint=False)  # potential top or top
    bd = decreasing(fast, length, asint=False) & decreasing(slow, length, asint=False)  # fast and slow are decreasing
    # NaN until both averages have `length` bars to compare: it read 0 there
    known = fast.diff(length).notna() & slow.diff(length).notna()
    short_run = (pt | bd).astype(float).where(known)

    # Offset
    short_run = apply_offset(short_run, offset)

    short_run = apply_fill(short_run, **kwargs)

    # Name and Categorize it
    short_run.name = f"SR_{length}"
    short_run.category = "trend"

    return short_run


short_run.__doc__ = """Short Run

Identifies potential short (bearish) trend conditions: 1 where the fast moving
average is lower than ``length`` bars ago, 0 where it is not.

The direction of the slow moving average does not matter: a rising one
(potential top) and a falling one (confirmed downtrend) both count. It affects
the result only through its warm-up, and where it is exactly flat over
``length`` bars, which reads 0. To require a downtrend, combine the result with
``fast < slow``.

Sources:
    Used in AMAT (Archer Moving Averages Trends) indicator

Calculation:
    Default Inputs:
        length=2
    
    PT = DECREASING(fast, length) AND INCREASING(slow, length)  # Potential top
    BD = DECREASING(fast, length) AND DECREASING(slow, length)  # Both decreasing
    SHORT_RUN = PT OR BD  # DECREASING(fast, length), unless slow is exactly flat

Args:
    fast (pd.Series): Fast moving average Series (e.g. EMA(5)). Pre-computed,
        not a period length.
    slow (pd.Series): Slow moving average Series (e.g. EMA(20)). Pre-computed,
        not a period length.
    length (int): Lookback period. Default: 2
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Example:
    fast_ma = df.ta.ema(length=5)
    slow_ma = df.ta.ema(length=20)
    sr = ta.short_run(fast_ma, slow_ma)

Returns:
    pd.Series: 1.0 / 0.0 (float64), NaN until both averages have the
        bars the comparison needs.
"""
