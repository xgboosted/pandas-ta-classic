# Log Return (LOG_RETURN)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _positive_inputs, nan_on_short_input


@nan_on_short_input
@_positive_inputs("close")
def log_return(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 1,
    cumulative: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Log Return"""
    # Validate Arguments
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    if cumulative:
        valid = np.flatnonzero(close.notna().to_numpy())
        log_return = np.log(close / close.iloc[valid[0]]) if valid.size else Series(np.nan, index=close.index, dtype=float)
    else:
        log_return = np.log(close / close.shift(length))  # np.log(close).diff(length)

    # Offset
    log_return = apply_offset(log_return, offset)

    log_return = apply_fill(log_return, **kwargs)

    # Name & Category
    log_return.name = f"{'CUM' if cumulative else ''}LOGRET_{length}"
    log_return.category = "performance"

    return log_return


log_return.__doc__ = """Log Return

Calculates the logarithmic return of a Series.

Sources:
    https://stackoverflow.com/questions/31287552/logarithmic-returns-in-pandas-dataframe

Calculation:
    Default Inputs:
        length=1, cumulative=False
    LOGRET = log(close / close.shift(length))
    CUMLOGRET = log(close / close[0]) if cumulative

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
