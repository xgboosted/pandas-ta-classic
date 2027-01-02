# Skew (SKEW)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    np_rolling_moments,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, _pos_int, nan_on_short_input
from pandas_ta_classic.utils._rolling_moments import _skew_from_moments_nb


@nan_on_short_input
def skew(
    close: Series,
    length: Annotated[int, Bound(gt=2)] = 30,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Skew"""
    # Validate Arguments
    # The adjusted Fisher-Pearson skew divides by (n - 2), so it is undefined
    # below three points; length == 2 used to return a column of +-inf.
    # min_periods below 1 read the loop start as -1 and made the last bar NaN;
    # above length it was silently ignored. Both are caller errors.
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=1, lt=length + 1)
    close = verify_series(close, max(length, min_periods))
    offset = get_offset(offset)

    # Pure numpy rolling skewness (adjusted Fisher-Pearson) for cross-version
    # determinism.
    m2, m3 = np_rolling_moments(close.to_numpy(dtype=np.float64), length, 2, 3, min_periods=min_periods)
    result = _skew_from_moments_nb(m2, m3, length, min_periods)
    skew = Series(result, index=close.index, dtype=np.float64)

    # Offset
    skew = apply_offset(skew, offset)

    skew = apply_fill(skew, **kwargs)

    # Name & Category
    skew.name = f"SKEW_{length}"
    skew.category = "statistics"

    return skew


skew.__doc__ = """Rolling Skew

Sources:

Calculation:
    Default Inputs:
        length=30
    SKEW = close.rolling(length).skew()

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Must be > 2, the narrowest window a skew is
        defined on. Default: 30
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    min_periods (int): Minimum observations required. Default: length
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
