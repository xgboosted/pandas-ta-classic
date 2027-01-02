# Linear Regression (LINREG)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, degenerate_zero, get_offset, verify_series
from pandas_ta_classic.utils._core import _TAL_MAX_PERIOD, Bound, Flag, Options, _window_blocks, nan_on_short_input

# TA-Lib dispatch map: (angle, intercept, slope, tsf) → (module, function)
_TALIB_DISPATCH = {
    (True, False, False, False): ("talib", "LINEARREG_ANGLE"),
    (False, True, False, False): ("talib", "LINEARREG_INTERCEPT"),
    (False, False, True, False): ("talib", "LINEARREG_SLOPE"),
    (False, False, False, True): ("talib", "TSF"),
    (False, False, False, False): ("talib", "LINEARREG"),
}


def _linreg_output(
    windows,
    x_arr,
    x_sum,
    x2_sum,
    divisor,
    length,
    slope,
    intercept,
    angle,
    degrees,
    r,
    tsf,
):
    """Compute the requested linear-regression output over *windows*.

    All mode flags are mutually exclusive; the first truthy flag wins.  When
    no flag is set the default end-point regression value is returned.

    Args:
        windows (np.ndarray): Shape ``(rows, length)``, a block of the sliding view.
        x_arr (np.ndarray): ``[0, 1, …, length-1]`` index array.
        x_sum (float): Precomputed sum of *x_arr*.
        x2_sum (float): Precomputed sum of squares of *x_arr*.
        divisor (float): ``length * x2_sum - x_sum ** 2``.
        length (int): Regression window length.
        slope (bool): Return OLS slope.
        intercept (bool): Return OLS intercept.
        angle (bool): Return slope angle.
        degrees (bool): Angle in degrees (``True``) or radians (``False``).
        r (bool): Return Pearson correlation coefficient.
        tsf (bool): Return Time Series Forecast (one step ahead).

    Returns:
        np.ndarray: 1-D array of regression values for each window.
    """
    y_sums = windows.sum(axis=1)
    xy_sums = (windows * x_arr).sum(axis=1)
    m_slopes = (length * xy_sums - x_sum * y_sums) / divisor

    if slope:
        return m_slopes

    bs = (y_sums * x2_sum - x_sum * xy_sums) / divisor

    if intercept:
        return bs
    if angle:
        theta = np.arctan(m_slopes)
        if degrees:
            theta *= 180 / np.pi
        return theta
    if r:
        # The sums run over the window less its mean: length*sum(y**2) - sum(y)**2
        # on raw prices cancelled the digits a price of 100 carries over a small
        # move, 6.7e-9 relative off the exact correlation where TA-Lib is 4.6e-11.
        # Centred, both terms lose nothing; x is centred too, so the rounding of
        # the window's mean, the same shift on every y_c, drops out of the sum
        # with x_c. disc is still a variance: clamp to >= 0, then mask on it, not
        # on rd -- rd is its square root, too large for the tolerance. A
        # degenerate window reads 0.0, TA-Lib's marker; see
        # tests/contracts/test_degenerate_input.py. cti() is a wrapper for this path.
        centred = windows - windows.mean(axis=1, keepdims=True)
        rn = length * (centred * (x_arr - x_sum / length)).sum(axis=1)
        disc = np.maximum(length * (centred * centred).sum(axis=1), 0.0)
        rd = (divisor * disc) ** 0.5
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(degenerate_zero(disc), 0.0, rn / rd)
    if tsf:
        return m_slopes * length + bs
    return m_slopes * (length - 1) + bs


@nan_on_short_input
def linreg(
    close: Series,
    length: Annotated[int, Bound(gt=1)] = 14,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Annotated[
        Any, Options(angle=Flag(False), intercept=Flag(False), degrees=Flag(True), r=Flag(False), slope=Flag(False), tsf=Flag(False))
    ],
) -> Series:
    """Indicator: Linear Regression"""
    # Validate arguments
    close = verify_series(close, length)
    offset = get_offset(offset)
    angle = kwargs.pop("angle")
    intercept = kwargs.pop("intercept")
    degrees = kwargs.pop("degrees")
    r = kwargs.pop("r")
    slope = kwargs.pop("slope")
    tsf = kwargs.pop("tsf")

    # TA-Lib dispatch (not available for `r` or angle-in-radians).
    _use_talib = Imports["talib"] and talib and not r and not (angle and not degrees) and length <= _TAL_MAX_PERIOD
    if _use_talib:
        _close_arr = np.array(close, dtype=float)
        _talib_fn = _TALIB_DISPATCH.get((angle, intercept, slope, tsf))
        if _talib_fn is not None:
            from importlib import import_module

            mod_name, fn_name = _talib_fn
            mod = import_module(mod_name)
            _talib_out = getattr(mod, fn_name)(_close_arr, timeperiod=length)
            linreg = Series(np.array(_talib_out, dtype=float), index=close.index)
        else:
            _use_talib = False  # fall through to native

    if not _use_talib:
        # Calculate Result — fully vectorised OLS over all windows at once.
        # x = [0, 1, ..., L-1] matches TA-Lib convention; precompute scalar sums.
        x_arr = np.arange(length, dtype=float)
        x_sum = 0.5 * length * (length - 1)
        x2_sum = length * (length - 1) * (2 * length - 1) / 6
        divisor = length * x2_sum - x_sum * x_sum

        if length > close.size:
            # Not a single full window fits, so every position is undefined.
            linreg = Series(np.nan, index=close.index)
        else:
            result = np.full(close.size, np.nan)
            full = result[length - 1 :]
            for rows, windows in _window_blocks(np.array(close, dtype=float), length):
                full[rows] = _linreg_output(
                    windows,
                    x_arr,
                    x_sum,
                    x2_sum,
                    divisor,
                    length,
                    slope,
                    intercept,
                    angle,
                    degrees,
                    r,
                    tsf,
                )

            linreg = Series(result, index=close.index)

    # Offset
    linreg = apply_offset(linreg, offset)

    linreg = apply_fill(linreg, **kwargs)

    # Name and Categorize it
    name = "LR"
    if slope:
        name += "m"
    if intercept:
        name += "b"
    if angle:
        name += "a"
    if r:
        name += "r"
    name += f"_{length}"
    linreg.name = name
    linreg.category = "overlap"

    return linreg


linreg.__doc__ = """Linear Regression Moving Average (linreg)

Linear Regression Moving Average (LINREG). This is a simplified version of a
Standard Linear Regression. LINREG is a rolling regression of one variable. A
Standard Linear Regression is between two or more variables.

Source: TA Lib

Calculation:
    Default Inputs:
        length=14
    x = [0, 1, ..., n-1]  (matches TA-Lib convention)
    x_sum = 0.5 * length * (length - 1)
    x2_sum = length * (length - 1) * (2 * length - 1) / 6
    divisor = length * x2_sum - x_sum * x_sum

    lr(series):
        y_sum = series.sum()
        xy_sum = (x * series).sum()

        m = (length * xy_sum - x_sum * y_sum) / divisor
        b = (y_sum * x2_sum - x_sum * xy_sum) / divisor
        return m * (length - 1) + b

    linreg = close.rolling(length).apply(lr)

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period.  Default: 14
    offset (int): How many periods to offset the result.  Default: 0
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False

Kwargs:
    angle (bool, optional): If True, returns the angle of the slope.
        Default: False.
    degrees (bool, optional): If True, returns the angle in degrees;
        if False, in radians. Default: True (matches TA-Lib convention).
    intercept (bool, optional): If True, returns the intercept 'b', the
        value of the line at the oldest bar of the window. Default: False.
    r (bool, optional): If True, returns its correlation 'r'. Default: False.
    slope (bool, optional): If True, returns the slope. Default: False.
    tsf (bool, optional): If True, returns the Time Series Forecast value,
        the line one bar past the window.
        Default: False.
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
