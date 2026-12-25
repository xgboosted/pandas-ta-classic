# Linear Decay (DECAY)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, OneOf, nan_on_short_input, skip_leading_nan


def _linear_decay(values: np.ndarray, step: float) -> np.ndarray:
    """Tulip's decay: each bar steps down from the previous result, floored at the input and 0."""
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
    kind: Annotated[str, OneOf(tuple(sorted({'linear', 'exp', 'exponential'})))] = 'linear',
    length: Annotated[int, Bound(gt=0)] = 5,
    mode: Annotated[str, OneOf(tuple(sorted({'linear', 'exp', 'exponential'})))] = 'linear',
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Decay"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    _mode = "L"
    if mode in ("exp", "exponential") or kind in ("exp", "exponential"):
        _mode = "EXP"
        diff = close.shift(1) - np.exp(-length)
        diff.iloc[0] = close.iloc[0]
        tdf = DataFrame({"close": close, "diff": diff, "0": 0})
        ld = tdf.max(axis=1)
    else:  # "linear"
        ld = Series(_linear_decay(close.to_numpy(dtype=float), 1 / length), index=close.index)

    # A bar whose input is missing has no value; the state carries across it.
    ld = ld.mask((close.isna()).to_numpy())

    # Offset
    ld = apply_offset(ld, offset)

    ld = apply_fill(ld, **kwargs)

    # Name and Categorize it
    ld.name = f"{_mode}DECAY_{length}"
    ld.category = "trend"

    return ld


decay.__doc__ = """Decay

Creates a decay moving forward from prior signals like crosses. The default is
"linear". Exponential is optional as "exponential" or "exp".

Sources:
    https://tulipindicators.org/decay

Calculation:
    Default Inputs:
        kind='linear', length=5, mode='linear'

    if mode or kind is "exponential" or "exp":
        max(close, close[-1] - exp(-length), 0)
    else:
        DECAY = max(close, DECAY[-1] - (1 / length), 0)

Args:
    close (pd.Series): Series of 'close's
    kind (str): Same as mode; either one selects the exponential decay.
        Default: 'linear'
    length (int): It's period. Default: 5
    mode (str): 'linear', or 'exp' / 'exponential'. Default: 'linear'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
