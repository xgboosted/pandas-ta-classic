# Percent Return (PERCENT_RETURN)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _positive_inputs, nan_on_short_input


@nan_on_short_input
@_positive_inputs("close")
def percent_return(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 1,
    cumulative: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Percent Return"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    if cumulative:
        valid = np.flatnonzero(close.notna().to_numpy())
        pct_return = (close / close.iloc[valid[0]]) - 1 if valid.size else Series(np.nan, index=close.index, dtype=float)
    else:
        pct_return = (close / close.shift(length)) - 1

    # Offset
    pct_return = apply_offset(pct_return, offset)

    pct_return = apply_fill(pct_return, **kwargs)

    # Name & Category
    pct_return.name = f"{'CUM' if cumulative else ''}PCTRET_{length}"
    pct_return.category = "performance"

    return pct_return


percent_return.__doc__ = """Percent Return

Calculates the percent return of a Series.

Sources:
    https://stackoverflow.com/questions/31287552/logarithmic-returns-in-pandas-dataframe

Calculation:
    Default Inputs:
        length=1, cumulative=False
    PCTRET = close / close.shift(length) - 1
    CUMPCTRET = close / close[0] - 1 if cumulative

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 1
    cumulative (bool): If True, returns the return since the first bar;
        length then only names the column. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
