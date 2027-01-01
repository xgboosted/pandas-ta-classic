# Linear Decay (DECAY)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, nan_on_short_input, skip_leading_nan


def _linear_decay(values: np.ndarray, step: float) -> np.ndarray:
    """Tulip's decay: each bar steps down from the previous result, floored at the input and 0.

    A missing bar reads NaN; the state carries across it.
    """
    result = np.full(values.size, np.nan)
    last = np.nan
    for i, value in enumerate(values):
        if np.isnan(value):
            continue
        last = max(value, 0.0) if np.isnan(last) else max(value, last - step, 0.0)
        result[i] = last
    return result


@nan_on_short_input
@skip_leading_nan("close")
def decay(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 5,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Decay"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    ld = Series(_linear_decay(close.to_numpy(dtype=float), 1 / length), index=close.index)

    # Offset
    ld = apply_offset(ld, offset)

    ld = apply_fill(ld, **kwargs)

    # Name and Categorize it
    ld.name = f"LDECAY_{length}"
    ld.category = "trend"

    return ld


decay.__doc__ = """Decay

Creates a linear decay moving forward from prior signals like crosses. For an
exponential decay see ``edecay``.

Sources:
    https://tulipindicators.org/decay

Calculation:
    Default Inputs:
        length=5

    DECAY = max(close, DECAY[-1] - (1 / length), 0)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 5
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
