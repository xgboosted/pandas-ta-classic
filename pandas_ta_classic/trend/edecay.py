# Exponential Decay (EDECAY)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, nan_on_short_input, skip_leading_nan


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def edecay(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 5,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Exponential Decay (EDECAY)

    Multiplicative exponential decay that floors at the current close.
    Formula: result[i] = max(close[i], result[i-1] * (1 - 1/length))
    tulipy name: EDECAY.
    """
    close = verify_series(close, length)
    offset = get_offset(offset)

    factor = 1.0 - 1.0 / length
    arr = close.to_numpy(float)
    result = arr.copy()
    for i in range(1, len(arr)):
        result[i] = arr[i] if arr[i] >= result[i - 1] * factor else max(arr[i], result[i - 1] * factor)

    result = Series(result, index=close.index)

    # Offset
    result = apply_offset(result, offset)
    result = apply_fill(result, **kwargs)

    result.name = f"EDECAY_{length}"
    result.category = "trend"
    return result


edecay.__doc__ = """Exponential Decay (EDECAY)

At each bar the value decays multiplicatively from the previous bar,
floored at the current close price.
Formula: result[i] = max(close[i], result[i-1] * (1 - 1/length))
tulipy name: EDECAY.

Args:
    close (pd.Series): Series of 'close' prices.
    length (int): Period. Default: 5.
    offset (int): Number of periods to offset the result. Default: 0.

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: Exponential decay series.
"""
