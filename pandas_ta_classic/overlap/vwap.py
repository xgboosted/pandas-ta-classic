# Volume Weighted Average Price (VWAP)
from typing import Any

from pandas import DatetimeIndex, Series

from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import _str_param, nan_on_short_input

from .hlc3 import hlc3


@nan_on_short_input
def vwap(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    anchor: str | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Volume Weighted Average Price (VWAP)"""
    # Validate Arguments
    high = verify_series(high)
    low = verify_series(low)
    close = verify_series(close)
    volume = verify_series(volume)
    anchor_given = _str_param(anchor, "D", "anchor", lower=False)
    anchor = anchor_given.upper()
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None
    if not isinstance(close.index, DatetimeIndex):
        # anchoring groups rows by calendar period; without timestamps this used to raise
        # AttributeError: 'RangeIndex' object has no attribute 'to_period'
        raise TypeError(f"vwap() needs a DatetimeIndex to anchor by {anchor!r}, got {type(close.index).__name__}")

    typical_price = hlc3(high=high, low=low, close=close)
    # Cumulative sums per anchor period assume time order; an unordered index
    # used to produce wrong values with only a warning.
    for label, series in (("high/low/close", typical_price), ("volume", volume)):
        if not series.index.is_monotonic_increasing:
            raise ValueError(f"vwap() {label} index must be in ascending time order; sort it first (df.sort_index())")

    # Calculate Result
    wp = typical_price * volume
    # Periods follow the index's wall-clock calendar; dropping the time zone first
    # does what to_period() does anyway, without its warning on every call.
    wall_clock = wp.index.tz_localize(None) if wp.index.tz is not None else wp.index
    try:
        periods = wall_clock.to_period(anchor)
    except ValueError as error:  # pandas' message names neither vwap() nor anchor
        raise ValueError(f"vwap() anchor must be a pandas period frequency such as 'D', 'W' or 'M', got {anchor_given!r}") from error
    vwap = wp.groupby(periods, observed=True).cumsum()
    vwap /= volume.groupby(periods, observed=True).cumsum()

    # Offset
    vwap = apply_offset(vwap, offset)

    vwap = apply_fill(vwap, **kwargs)

    # Name & Category
    vwap.name = f"VWAP_{anchor}"
    vwap.category = "overlap"

    return vwap


vwap.__doc__ = """Volume Weighted Average Price (VWAP)

The Volume Weighted Average Price measures the average typical price
by volume.  It is typically used with intraday charts to identify general
direction.

Sources:
    https://www.tradingview.com/wiki/Volume_Weighted_Average_Price_(VWAP)
    https://ta-lib.org/functions/vwap.html
    https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/volume-weighted-average-price-vwap

Calculation:
    tp = typical_price = hlc3(high, low, close)
    tpv = tp * volume
    # each sum restarts with every anchor period
    VWAP = tpv.cumsum() / volume.cumsum()

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    anchor (str): How to anchor VWAP. Depending on the index values, it will
        implement various Timeseries Offset Aliases as listed here:
        https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#timeseries-offset-aliases
        Default: "D".
        The anchor follows the calendar of the index's own time zone. A
        session that crosses midnight in UTC but not locally (NZX on a UTC
        index) needs the index converted to the exchange's time zone first:
        local = df.tz_convert("Pacific/Auckland"). A session that opens
        before local midnight (CME, 18:00 New York time) also needs the open
        moved to 00:00 of the trade date, and the index restored afterwards:
            ny = df.tz_convert("America/New_York")
            ny = ny.set_axis(ny.index + pd.Timedelta(hours=6))
            vwap = ta.vwap(ny.high, ny.low, ny.close, ny.volume).set_axis(df.index)
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
