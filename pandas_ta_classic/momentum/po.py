# Projection Oscillator (PO)
from collections.abc import Callable
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.overlap.linregslope import linregslope
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _window_blocks, nan_on_short_input


def _projected_extreme(series: Series, length: int, extreme: Callable) -> np.ndarray:
    """*extreme* of each window of *series*, its bars moved along the window's regression slope to its last bar."""
    slopes = linregslope(series, length=length).to_numpy(dtype=float)[length - 1 :]
    bars_ahead = np.arange(length - 1, -1, -1, dtype=float)
    result = np.empty(slopes.size)
    for rows, windows in _window_blocks(series.to_numpy(dtype=float), length):
        result[rows] = extreme(windows + slopes[rows, None] * bars_ahead, axis=1)
    return result


@nan_on_short_input
def po(
    high: Series,
    low: Series,
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 14,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Projection Oscillator (PO)"""
    # Validate arguments
    high = verify_series(high, length)
    low = verify_series(low, length)
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    upper = _projected_extreme(high, length, np.max)
    lower = _projected_extreme(low, length, np.min)
    band_width = upper - lower
    # Bands that meet leave 0/0, or the rounding of the projection: bars without a
    # range on a straight line. They read 0.0, the convention TA-Lib applies for a
    # degenerate window; see tests/contracts/test_degenerate_input.py.
    degenerate = np.abs(band_width) <= 1e-12 * (np.abs(upper) + np.abs(lower))
    position = 100 * (close.to_numpy(dtype=float)[length - 1 :] - lower) / np.where(degenerate, 1.0, band_width)
    po = Series(np.concatenate([np.full(length - 1, np.nan), np.where(degenerate, 0.0, position)]), index=close.index)

    # Offset
    po = apply_offset(po, offset)

    po = apply_fill(po, **kwargs)

    # Name and Categorize it
    po.name = f"PO_{length}"
    po.category = "momentum"

    return po


po.__doc__ = """Projection Oscillator (PO)

The Projection Oscillator by Mel Widner shows where the close sits between the
two projection bands, from 0 at the lower band to 100 at the upper one. The
bands take the highs and the lows of the window, move each of them along the
regression slope of its series to the current bar, and keep the highest high and
the lowest low. It reads like a Stochastic that is adjusted for the trend.

Sources:
    Mel Widner, Technical Analysis of Stocks & Commodities, July 1995
    https://docs.motivewave.com/studies/o-p#projection-oscillator

Calculation:
    Default Inputs:
        length=14

    mH = Linear Regression Slope(high, length)
    mL = Linear Regression Slope(low, length)
    For i = 0 (the current bar) to length - 1 bars back:
        UPPER = highest of high[i] + mH * i
        LOWER = lowest of low[i] + mL * i

    PO = 100 * (close - LOWER) / (UPPER - LOWER)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): The period. Default: 14
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
