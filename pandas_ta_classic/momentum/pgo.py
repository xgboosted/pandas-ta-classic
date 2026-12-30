# Pretty Good Oscillator (PGO)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.ema import ema
from pandas_ta_classic.overlap.sma import sma
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, nan_on_short_input
from pandas_ta_classic.volatility.true_range import true_range


@nan_on_short_input
def pgo(
    high: Series,
    low: Series,
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 14,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Pretty Good Oscillator (PGO)"""
    # Validate arguments
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    if high is None or low is None or close is None:
        return None

    # Calculate Result
    tr = true_range(high, low, close)
    if tr is None:
        return None
    pgo = close - sma(close, length)
    # A window with no true range divides 0/0: the close never moved, so it sits
    # on its own average. It reads 0.0, the convention TA-Lib applies for a
    # degenerate window; see tests/contracts/test_degenerate_input.py.
    average_range = ema(tr, length)
    pgo /= average_range
    pgo = pgo.mask(average_range == 0, 0.0)

    # Offset
    pgo = apply_offset(pgo, offset)

    pgo = apply_fill(pgo, **kwargs)

    # Name and Categorize it
    pgo.name = f"PGO_{length}"
    pgo.category = "momentum"

    return pgo


pgo.__doc__ = """Pretty Good Oscillator (PGO)

The Pretty Good Oscillator indicator was created by Mark Johnson to measure the distance of the current close from its N-day Simple Moving Average, expressed in terms of an average true range over a similar period. Johnson's approach was to
use it as a breakout system for longer term trades. Long if greater than 3.0 and
short if less than -3.0.

Sources:
    https://web.archive.org/web/20241004174701/https://library.tradingtechnologies.com/trade/chrt-ti-pretty-good-oscillator.html

Calculation:
    Default Inputs:
        length=14
    TR = True Range
    SMA = Simple Moving Average
    EMA = Exponential Moving Average

    PGO = (close - SMA(close, length)) / EMA(TR(high, low, close), length)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 14
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
