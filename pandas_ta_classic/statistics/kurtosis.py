# Kurtosis (KURTOSIS)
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
from pandas_ta_classic.utils._rolling_moments import _kurtosis_from_moments_nb


@nan_on_short_input
def kurtosis(
    close: Series,
    length: Annotated[int, Bound(gt=3)] = 30,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Kurtosis"""
    # Validate Arguments
    # Excess kurtosis divides by (n - 2)(n - 3), so it is undefined below four
    # points; length <= 3 used to return an all-NaN column.
    # min_periods below 1 read the loop start as -1 and made the last bar NaN;
    # above length it was silently ignored. Both are caller errors.
    min_periods = _pos_int(kwargs.get("min_periods"), length, "min_periods", gt=None, ge=1, lt=length + 1)
    close = verify_series(close, max(length, min_periods))
    offset = get_offset(offset)

    # Pure numpy rolling excess kurtosis (Fisher) for cross-version determinism.
    m2, m4 = np_rolling_moments(close.to_numpy(dtype=np.float64), length, 2, 4, min_periods=min_periods)
    result = _kurtosis_from_moments_nb(m2, m4, length, min_periods)
    kurtosis = Series(result, index=close.index, dtype=np.float64)

    # Offset
    kurtosis = apply_offset(kurtosis, offset)

    kurtosis = apply_fill(kurtosis, **kwargs)

    # Name & Category
    kurtosis.name = f"KURT_{length}"
    kurtosis.category = "statistics"

    return kurtosis


kurtosis.__doc__ = """Rolling Kurtosis

Sources:

Calculation:
    Default Inputs:
        length=30
    KURTOSIS = close.rolling(length).kurt()

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Must be > 3, the narrowest window an excess
        kurtosis is defined on. Default: 30
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    min_periods (int): Minimum observations required. Default: length
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
