# Ease of Movement (EOM)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.hl2 import hl2
from pandas_ta_classic.overlap.sma import sma
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, nan_on_short_input


@nan_on_short_input
def eom(
    high: Series,
    low: Series,
    close: Series,
    volume: Series,
    length: Annotated[int, Bound(gt=0)] = 14,
    divisor: Annotated[float, Bound(gt=0)] = 100000000,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Ease of Movement (EOM)"""
    # Validate arguments
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    volume = verify_series(volume, length)
    drift = get_drift(drift)
    offset = get_offset(offset)

    if high is None or low is None or close is None or volume is None:
        return None

    # Calculate Result
    # The range is a numerator factor, as in emv(): a bar that traded at one
    # price moved nothing and reads 0.0 outright, which is the value rather
    # than a marker. The mask only keeps the zero out of the reciprocal.
    high_low_range = high - low
    distance = hl2(high=high, low=low)
    distance -= hl2(high=high.shift(drift), low=low.shift(drift))
    box_ratio = volume / divisor
    box_ratio /= high_low_range.where(high_low_range != 0)
    eom = (distance / box_ratio).mask(high_low_range == 0, 0.0)
    eom = sma(eom, length=length)

    # Offset
    eom = apply_offset(eom, offset)

    eom = apply_fill(eom, **kwargs)

    # Name and Categorize it
    eom.name = f"EOM_{length}_{divisor}"
    eom.category = "volume"

    return eom


eom.__doc__ = """Ease of Movement (EOM)

Ease of Movement is a volume based oscillator that is designed to measure the
relationship between price and volume fluctuating across a zero line.

Sources:
    https://www.tradingview.com/wiki/Ease_of_Movement_(EOM)
    https://www.motivewave.com/studies/ease_of_movement.htm
    https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-indicators/ease-of-movement-emv

Calculation:
    Default Inputs:
        length=14, divisor=100000000, drift=1
    SMA = Simple Moving Average
    hl_range = high - low
    distance = 0.5 * (high - high.shift(drift) + low - low.shift(drift))
    box_ratio = (volume / divisor) / hl_range
    eom = distance / box_ratio
    EOM = SMA(eom, length)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    volume (pd.Series): Series of 'volume's
    length (int): The period of the SMA. Default: 14
    divisor (float): Scales the volume. Default: 100000000
    drift (int): The diff period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Zero volume:
    A bar that moved on no volume divides by zero, and every window that
    contains it reads NaN; see "Zero Volume" in the indicator reference.

Returns:
    pd.Series: New feature generated.
"""
