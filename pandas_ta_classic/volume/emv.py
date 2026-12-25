# Ease of Movement (EMV)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Options, nan_on_short_input


@nan_on_short_input
def emv(
    high: Series,
    low: Series,
    volume: Series,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Annotated[Any, Options(divisor=Bound(gt=0, default=10000))],
) -> Series | None:
    """Indicator: Ease of Movement (EMV)

    Raw (unsmoothed) Ease of Movement oscillator.
    Formula: ((H+L)/2 - prev(H+L)/2) / (Volume / (H-L))

    tulipy name: EMV.  See also ta.eom which applies SMA smoothing.
    """
    high = verify_series(high)
    low = verify_series(low)
    volume = verify_series(volume)
    drift = get_drift(drift)
    offset = get_offset(offset)

    if high is None or low is None or volume is None:
        return None

    # divisor=10000 matches tulipy's EMV scaling convention
    divisor = kwargs.pop("divisor")
    # The range is a numerator factor -- EMV reduces to
    # distance * range * divisor / volume -- so a bar that traded at one price
    # moved nothing and reads 0.0 outright; that is the value, not a marker.
    # non_zero_range() had reported an epsilon of movement instead. The mask
    # only keeps the zero out of the reciprocal.
    hl_range = high - low
    midpoint = 0.5 * (high + low)
    distance = midpoint - midpoint.shift(drift)
    box_ratio = (volume / divisor) / hl_range.where(hl_range != 0)
    result = (distance / box_ratio).mask(hl_range == 0, 0.0)

    # Offset
    result = apply_offset(result, offset)
    result = apply_fill(result, **kwargs)

    result.name = "EMV"
    result.category = "volume"
    return result


emv.__doc__ = """Ease of Movement (EMV)

Raw (unsmoothed) Ease of Movement.  Higher values indicate price is moving
up with ease on low volume; lower values indicate the opposite.

Formula:
    midpoint  = (High + Low) / 2
    distance  = midpoint - midpoint.shift(drift)
    box_ratio = (Volume / divisor) / (High - Low)
    EMV       = distance / box_ratio

See ta.eom for the SMA-smoothed version.
tulipy name: EMV.

Args:
    high (pd.Series): Series of 'high' prices
    low (pd.Series): Series of 'low' prices
    volume (pd.Series): Series of volume
    drift (int): Difference period. Default: 1
    offset (int): Periods to offset. Default: 0

Kwargs:
    divisor (float): Scales the volume, as in tulipy. Default: 10000
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Zero volume:
    A bar that moved on no volume divides by zero and reads +-inf. A bar
    with no range reads 0.0; a bar with a range whose midpoint did not
    change reads NaN (0/0). See "Zero Volume" in the indicator reference.

Returns:
    pd.Series
"""
