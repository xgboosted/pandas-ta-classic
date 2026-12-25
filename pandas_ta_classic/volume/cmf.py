# Chaikin Money Flow (CMF)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, _pos_int, nan_on_short_input


@nan_on_short_input
def cmf(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    open_: Series | None = None,
    length: Annotated[int, Bound(gt=0)] = 20,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Chaikin Money Flow (CMF)"""
    # Validate Arguments
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=0, lt=length + 1)
    _length = max(length, min_periods)
    high = verify_series(high, _length)
    low = verify_series(low, _length)
    close = verify_series(close, _length)
    volume = verify_series(volume, _length)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Calculate Result
    if open_ is not None:
        open_ = verify_series(open_)
        if open_ is None:
            return None
        ad = close - open_  # AD with Open
    else:
        ad = 2 * close - (high + low)  # AD with High, Low, Close

    # A bar with high == low reads 0.0 rather than dividing by an epsilon; see
    # the note in ad(), which this shares the Open form with.
    high_low_range = high - low
    ad = (ad * (volume / high_low_range.where(high_low_range != 0))).mask(high_low_range == 0, 0.0)
    cmf = ad.rolling(length, min_periods=min_periods).sum()
    cmf /= volume.rolling(length, min_periods=min_periods).sum()

    # Offset
    cmf = apply_offset(cmf, offset)

    cmf = apply_fill(cmf, **kwargs)

    # Name and Categorize it
    cmf.name = f"CMF_{length}"
    cmf.category = "volume"

    return cmf


cmf.__doc__ = """Chaikin Money Flow (CMF)

Chaikin Money Flow measures the amount of money flow volume over a specific
period in conjunction with Accumulation/Distribution.

Sources:
    https://www.tradingview.com/wiki/Chaikin_Money_Flow_(CMF)
    https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/chaikin-money-flow-cmf

Calculation:
    Default Inputs:
        length=20
    if open_ is given:
        ad = close - open
    else:
        ad = 2 * close - high - low

    hl_range = high - low
    ad = ad * volume / hl_range
    CMF = SUM(ad, length) / SUM(volume, length)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    open_ (pd.Series): Series of 'open's. Default: None
    length (int): The period of the sums. Default: 20
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    min_periods (int): Minimum observations required. Default: length
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Zero volume:
    A window with no volume is 0/0 and reads NaN: like a volume-weighted
    price, a volume-weighted money flow is undefined where nothing traded.
    See "Zero Volume" in the indicator reference.

Returns:
    pd.Series: New feature generated.
"""
