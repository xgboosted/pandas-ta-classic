# Chande Kroll Stop (CKSP)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _pos_float, _pos_int, nan_on_short_input
from pandas_ta_classic.volatility.atr import atr


@nan_on_short_input
def cksp(
    high: Series,
    low: Series,
    close: Series,
    p: Annotated[int, Bound(gt=0)] = 10,
    x: float | None = None,
    q: int | None = None,
    tvmode: Annotated[bool, Flag()] = True,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Chande Kroll Stop (CKSP)"""
    # Validate Arguments
    # TV defaults=(10,1,9), book defaults = (10,3,20); tvmode decides which, so validate it first
    x = _pos_float(x, 1 if tvmode is True else 3, "x")
    q = _pos_int(q, 9 if tvmode is True else 20, "q")
    _length = max(p, q, x)

    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    if high is None or low is None or close is None:
        return None

    offset = get_offset(offset)
    mamode = "rma" if tvmode is True else "sma"

    # Calculate Result
    atr_ = atr(high=high, low=low, close=close, length=p, mamode=mamode)
    if atr_ is None:
        return None

    long_stop_ = high.rolling(p).max() - x * atr_
    long_stop = long_stop_.rolling(q).max()

    short_stop_ = low.rolling(p).min() + x * atr_
    short_stop = short_stop_.rolling(q).min()

    # Offset
    long_stop, short_stop = apply_offset([long_stop, short_stop], offset)

    long_stop, short_stop = apply_fill([long_stop, short_stop], **kwargs)

    # Name and Categorize it
    _props = f"_{p}_{x}_{q}"
    long_stop.name = f"CKSPl{_props}"
    short_stop.name = f"CKSPs{_props}"
    long_stop.category = short_stop.category = "trend"

    # Prepare DataFrame to return
    ckspdf = DataFrame({long_stop.name: long_stop, short_stop.name: short_stop})
    ckspdf.name = f"CKSP{_props}"
    ckspdf.category = long_stop.category

    return ckspdf


cksp.__doc__ = """Chande Kroll Stop (CKSP)

By Tushar Chande and Stanley Kroll, in their book
“The New Technical Trader”. It is a trend-following indicator,
identifying your stop by calculating the average true range of
the recent market volatility. The indicator defaults to the implementation
found on tradingview but it provides the original book implementation as well,
which differs by the default periods and moving average mode. While the trading
view implementation uses the Welles Wilder moving average, the book uses a
simple moving average.

Sources:
    https://www.tradingview.com/support/solutions/43000589105-chande-kroll-stop/
    "The New Technical Trader", Wiley 1st ed. ISBN 9780471597803, page 95

Calculation:
    Default Inputs:
        p=10, x=1, q=9, tvmode=True
    ATR = Average True Range

    LS0 = high.rolling(p).max() - x * ATR(length=p)
    LS = LS0.rolling(q).max()

    SS0 = low.rolling(p).min() + x * ATR(length=p)
    SS = SS0.rolling(q).min()

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    p (int): ATR and first stop period. Default: 10 in both modes
    x (float): ATR scalar. Default: 1 in TV mode, 3 otherwise
    q (int): Second stop period. Default: 9 in TV mode, 20 otherwise
    tvmode (bool): Trading View or book implementation mode. Default: True
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: long and short columns.
"""
