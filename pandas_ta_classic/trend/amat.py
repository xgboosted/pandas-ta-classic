# Archer Moving Averages Trends (AMAT)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.ma import _ma_windows, ma
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, OneOf, _windows_in_order, nan_on_short_input

from .long_run import long_run
from .short_run import short_run


@nan_on_short_input
def amat(
    close: Series,
    fast: Annotated[int, Bound(gt=0)] = 8,
    slow: Annotated[int, Bound(gt=0)] = 21,
    lookback: Annotated[int, Bound(gt=0)] = 2,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'ema',
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame:
    """Indicator: Archer Moving Averages Trends (AMAT)"""
    # Validate Arguments
    _windows_in_order("amat", fast=fast, slow=slow)
    _ma_windows(mamode, fast=fast)
    close = verify_series(close, max(fast, slow, lookback))
    offset = get_offset(offset)
    # The fill applies to the result only: forwarded, it filled the inner warm-up and changed real values
    fill_kwargs = {key: kwargs.pop(key) for key in ("fillna", "fill_method") if key in kwargs}

    # # Calculate Result
    fast_ma = ma(mamode, close, length=fast, **kwargs)
    slow_ma = ma(mamode, close, length=slow, **kwargs)

    mas_long = long_run(fast_ma, slow_ma, length=lookback)
    mas_short = short_run(fast_ma, slow_ma, length=lookback)

    # Offset
    mas_long, mas_short = apply_offset([mas_long, mas_short], offset)

    # Handle fills
    mas_long, mas_short = apply_fill([mas_long, mas_short], **fill_kwargs)

    # Prepare DataFrame to return
    amatdf = DataFrame(
        {
            f"AMAT{mamode[0]}_LR_{fast}_{slow}_{lookback}": mas_long,
            f"AMAT{mamode[0]}_SR_{fast}_{slow}_{lookback}": mas_short,
        }
    )

    # Name and Categorize it
    amatdf.name = f"AMAT{mamode[0]}_{fast}_{slow}_{lookback}"
    amatdf.category = "trend"

    return amatdf


amat.__doc__ = """Archer Moving Averages Trends (AMAT)

The Archer Moving Averages Trends indicator reads the trend from the direction of
the fast moving average: the long run is 1 where it is higher than ``lookback``
bars ago, the short run is 1 where it is lower.

The two averages are not compared with each other. ``slow`` sets the warm-up and
the column names; it changes a signal only where the slow average is exactly flat
over ``lookback`` bars, which reads 0 in both columns (see ``long_run`` and
``short_run``).

Sources:
    https://www.tradingview.com/script/w8HQj6kR-Trade-Archer-Moving-Averages-v1/

Calculation:
    Default Inputs:
        fast=8, slow=21, lookback=2, mamode="ema"
    
    FAST_MA = MA(close, fast, mamode)
    SLOW_MA = MA(close, slow, mamode)
    
    AMAT_LR = LONG_RUN(FAST_MA, SLOW_MA, lookback)
    AMAT_SR = SHORT_RUN(FAST_MA, SLOW_MA, lookback)

Args:
    close (pd.Series): Series of 'close's
    fast (int): Fast MA period. At most slow. Default: 8
    slow (int): Slow MA period. Sets the warm-up, not the signals. Default: 21
    lookback (int): Lookback period for trend detection. Default: 2
    mamode (str): See ```help(ta.ma)```. Default: 'ema'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: AMAT_LR and AMAT_SR columns.
"""
