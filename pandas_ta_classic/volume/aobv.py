# Archer On Balance Volume (AOBV)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic.overlap.ma import _ma_windows, ma
from pandas_ta_classic.trend.long_run import long_run
from pandas_ta_classic.trend.short_run import short_run
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import (
    Bound,
    OneOf,
    Options,
    _name_tokens,
    _windows_in_order,
    nan_on_short_input,
    skip_leading_nan,
)

from .obv import obv


@nan_on_short_input
@skip_leading_nan("close", "volume")
def aobv(
    close: Series,
    volume: Series,
    fast: Annotated[int, Bound(gt=0)] = 4,
    slow: Annotated[int, Bound(gt=0)] = 12,
    max_lookback: Annotated[int, Bound(gt=0)] = 2,
    min_lookback: Annotated[int, Bound(gt=0)] = 2,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'ema',
    offset: int | None = None,
    **kwargs: Annotated[Any, Options(run_length=Bound(gt=0, default=2, integer=True))],
) -> DataFrame:
    """Indicator: Archer On Balance Volume (AOBV)"""
    # Validate arguments
    _windows_in_order("aobv", fast=fast, slow=slow)
    _ma_windows(mamode, fast=fast)
    run_length = kwargs.pop("run_length")
    _length = max(fast, slow, max_lookback, min_lookback, run_length)
    close = verify_series(close, _length)
    volume = verify_series(volume, _length)
    offset = get_offset(offset)
    # The fill applies to the result only: forwarded, it filled the inner warm-up and changed real values
    fill_kwargs = {key: kwargs.pop(key) for key in ("fillna", "fill_method") if key in kwargs}

    # Calculate Result
    obv_ = obv(close=close, volume=volume, **kwargs)
    maf = ma(mamode, obv_, length=fast, **kwargs)
    mas = ma(mamode, obv_, length=slow, **kwargs)

    # When MAs are long and short
    obv_long = long_run(maf, mas, length=run_length)
    obv_short = short_run(maf, mas, length=run_length)

    # The bounds are rolled off OBV before the offset and the fill: derived after
    # them, their own warmup row would never see `fillna`.
    obv_min = obv_.rolling(min_lookback).min()
    obv_max = obv_.rolling(max_lookback).max()

    # Offset
    obv_, obv_min, obv_max, maf, mas, obv_long, obv_short = apply_offset([obv_, obv_min, obv_max, maf, mas, obv_long, obv_short], offset)

    # Handle fills
    obv_, obv_min, obv_max, maf, mas, obv_long, obv_short = apply_fill([obv_, obv_min, obv_max, maf, mas, obv_long, obv_short], **fill_kwargs)

    # Prepare DataFrame to return
    _mode = mamode.lower()[0] if len(mamode) else ""
    data = {
        obv_.name: obv_,
        f"OBV_min_{min_lookback}": obv_min,
        f"OBV_max_{max_lookback}": obv_max,
        f"OBV{_mode}_{fast}": maf,
        f"OBV{_mode}_{slow}": mas,
        # The runs take the fast and the slow MA as input, so their periods name them too.
        f"AOBV_LR_{run_length}" + _name_tokens(("fast", fast, 4), ("slow", slow, 12)): obv_long,
        f"AOBV_SR_{run_length}" + _name_tokens(("fast", fast, 4), ("slow", slow, 12)): obv_short,
    }
    aobvdf = DataFrame(data)

    # Name and Categorize it
    aobvdf.name = f"AOBV{_mode}_{fast}_{slow}_{min_lookback}_{max_lookback}_{run_length}"
    aobvdf.category = "volume"

    return aobvdf


aobv.__doc__ = """Archer On Balance Volume (AOBV)

Archer On Balance Volume enhances the traditional OBV indicator by applying moving
averages and detecting long/short run trends. It provides multiple signals including
OBV with min/max bounds, fast/slow moving averages of OBV, and trend direction signals.

The run signals follow the direction of the fast average over ``run_length`` bars.
The slow average has its own column, but it changes a run signal only through its
warm-up and where it is exactly flat over ``run_length`` bars, which reads 0 (see
``long_run`` and ``short_run``).

Sources:
    Derived from OBV (On Balance Volume)
    https://www.investopedia.com/terms/o/onbalancevolume.asp

Calculation:
    Default Inputs:
        fast=4, slow=12, max_lookback=2, min_lookback=2, mamode="ema", run_length=2
    
    OBV = On Balance Volume(close, volume)
    OBV_MIN = ROLLING_MIN(OBV, min_lookback)
    OBV_MAX = ROLLING_MAX(OBV, max_lookback)
    FAST_MA = MA(OBV, fast, mamode)
    SLOW_MA = MA(OBV, slow, mamode)
    AOBV_LR = LONG_RUN(FAST_MA, SLOW_MA, run_length)
    AOBV_SR = SHORT_RUN(FAST_MA, SLOW_MA, run_length)

Args:
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    fast (int): Fast MA period. At most slow. Default: 4
    slow (int): Slow MA period. Default: 12
    max_lookback (int): Max lookback period. Default: 2
    min_lookback (int): Min lookback period. Default: 2
    mamode (str): See ```help(ta.ma)```. Default: 'ema'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    run_length (int, optional): Lookback for long/short run. Default: 2
    talib (bool, optional): Forwarded to both moving averages.
        Default: False
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: OBV, OBV_min, OBV_max, fast MA, slow MA, AOBV_LR, AOBV_SR columns.
"""
