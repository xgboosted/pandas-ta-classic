# HL2 (HL2)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Flag, nan_on_short_input


@nan_on_short_input
def hl2(
    high: Series,
    low: Series,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: HL2"""
    # Validate Arguments
    high = verify_series(high)
    low = verify_series(low)
    offset = get_offset(offset)

    if high is None or low is None:
        return None

    # Calculate Result
    if Imports["talib"] and talib:
        from talib import MEDPRICE

        hl2 = Series(MEDPRICE(high, low), index=high.index)
    else:
        hl2 = 0.5 * (high + low)

    # Offset
    hl2 = apply_offset(hl2, offset)
    hl2 = apply_fill(hl2, **kwargs)

    # Name & Category
    hl2.name = "HL2"
    hl2.category = "overlap"

    return hl2


hl2.__doc__ = """HL2 (Median Price)

HL2 calculates the median price, which is the average of the High and Low 
prices for each period. This indicator is commonly used to represent the 
mid-point of a period's price range and is often used in technical analysis 
as a reference point for price action.

Sources:
    https://ta-lib.org/functions/medprice.html
    https://www.investopedia.com/terms/m/median.asp
    https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/median-price

Calculation:
    Default Inputs:
        None (uses raw high and low prices)
    
    HL2 = (High + Low) / 2

Args:
    high (pd.Series): Series of 'high' prices
    low (pd.Series): Series of 'low' prices
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
