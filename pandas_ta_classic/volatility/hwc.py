# Holt-Winter Channel (HWC)
from typing import Annotated, Any

import numpy as np
from pandas import DataFrame, Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, _name_tokens, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _hwc_loop(c_arr, m, na, nb, nc, nd, scalar):
    result_arr = np.empty(m)
    upper_arr = np.empty(m)
    lower_arr = np.empty(m)
    last_a = 0.0
    last_v = 0.0
    last_var = 0.0
    last_f = c_arr[0]
    last_price = c_arr[0]
    last_result = c_arr[0]
    for i in range(m):
        F = (1.0 - na) * (last_f + last_v + 0.5 * last_a) + na * c_arr[i]
        V = (1.0 - nb) * (last_v + last_a) + nb * (F - last_f)
        A = (1.0 - nc) * last_a + nc * (V - last_v)
        result_arr[i] = F + V + 0.5 * A
        var = (1.0 - nd) * last_var + nd * (last_price - last_result) * (last_price - last_result)
        stddev = last_var**0.5
        upper_arr[i] = result_arr[i] + scalar * stddev
        lower_arr[i] = result_arr[i] - scalar * stddev
        last_price = c_arr[i]
        last_a = A
        last_f = F
        last_v = V
        last_var = var
        last_result = result_arr[i]
    return result_arr, upper_arr, lower_arr


def _hwc_build_df(hwc_s, upper_s, lower_s, width_s, pctwidth_s, channel_eval, _props):
    """Assemble and name the HWC result DataFrame.

    Args:
        hwc_s (Series): Centre channel series.
        upper_s (Series): Upper band series.
        lower_s (Series): Lower band series.
        width_s (Series | None): Channel width (only when *channel_eval* is True).
        pctwidth_s (Series | None): Percent width (only when *channel_eval* is True).
        channel_eval (bool): Whether to include width / pctwidth columns.
        _props (str): Name tokens of the non-default smoothing factors.

    Returns:
        DataFrame: Named HWC result frame.
    """
    hwc_s.name = f"HWM{_props}"
    upper_s.name = f"HWU{_props}"
    lower_s.name = f"HWL{_props}"
    hwc_s.category = upper_s.category = lower_s.category = "volatility"

    data = {hwc_s.name: hwc_s, upper_s.name: upper_s, lower_s.name: lower_s}
    if channel_eval:
        width_s.name = f"HWW{_props}"
        pctwidth_s.name = f"HWPCT{_props}"
        data[width_s.name] = width_s
        data[pctwidth_s.name] = pctwidth_s

    df = DataFrame(data)
    df.name = f"HWC{_props}"
    df.category = hwc_s.category
    return df


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def hwc(
    close: Series,
    na: Annotated[float, Bound(gt=0)] = 0.2,
    nb: Annotated[float, Bound(gt=0)] = 0.1,
    nc: Annotated[float, Bound(gt=0)] = 0.1,
    nd: Annotated[float, Bound(gt=0)] = 0.1,
    scalar: Annotated[float, Bound(gt=0)] = 1,
    channel_eval: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Holt-Winter Channel"""
    # Validate Arguments
    close = verify_series(close)
    if close is None:
        return None
    offset = get_offset(offset)

    # Calculate Result
    m = close.size
    c_arr = close.to_numpy(dtype=float)
    result_arr, upper_arr, lower_arr = _hwc_loop(c_arr, m, na, nb, nc, nd, scalar)

    # Aggregate
    hwc_s = Series(result_arr, index=close.index)
    hwc_upper = Series(upper_arr, index=close.index)
    hwc_lower = Series(lower_arr, index=close.index)
    hwc_width = hwc_pctwidth = None
    if channel_eval:
        hwc_width = Series(upper_arr - lower_arr, index=close.index)
        denom = upper_arr - lower_arr
        numer = c_arr - lower_arr
        pct_arr = np.full(m, np.nan, dtype=float)
        np.divide(numer, denom, out=pct_arr, where=denom != 0.0)
        # A channel with no width around a close on it is a degenerate window:
        # 0.0, the convention of tests/contracts/test_degenerate_input.py. A close off a
        # zero-width channel (the warm-up bars, before any variance) stays NaN.
        pct_arr[(denom == 0.0) & (numer == 0.0)] = 0.0
        hwc_pctwidth = Series(pct_arr, index=close.index)

    # Offset
    hwc_s, hwc_upper, hwc_lower = apply_offset([hwc_s, hwc_upper, hwc_lower], offset)
    if channel_eval:
        hwc_width, hwc_pctwidth = apply_offset([hwc_width, hwc_pctwidth], offset)

    # Handle fills
    hwc_s, hwc_upper, hwc_lower = apply_fill([hwc_s, hwc_upper, hwc_lower], **kwargs)
    if channel_eval:
        hwc_width, hwc_pctwidth = apply_fill([hwc_width, hwc_pctwidth], **kwargs)

    _props = _name_tokens(("na", na, 0.2), ("nb", nb, 0.1), ("nc", nc, 0.1), ("nd", nd, 0.1))
    return _hwc_build_df(hwc_s, hwc_upper, hwc_lower, hwc_width, hwc_pctwidth, channel_eval, _props)


hwc.__doc__ = """HWC (Holt-Winter Channel)

Channel indicator HWC (Holt-Winters Channel) based on HWMA - a three-parameter
moving average calculated by the method of Holt-Winters.

This version has been implemented for Pandas TA by rengel8 based on a
publication for MetaTrader 5 extended by width and percentage price position
against width of channel.

Sources:
    https://www.mql5.com/en/code/20857

Calculation:
    HWMA[i] = F[i] + V[i] + 0.5 * A[i]
    where..
    F[i] = (1-na) * (F[i-1] + V[i-1] + 0.5 * A[i-1]) + na * Price[i]
    V[i] = (1-nb) * (V[i-1] + A[i-1]) + nb * (F[i] - F[i-1])
    A[i] = (1-nc) * A[i-1] + nc * (V[i] - V[i-1])

    Top = HWMA + scalar * StDt
    Bottom = HWMA - scalar * StDt
    where..
    StDt[i] = Sqrt(Var[i-1])
    Var[i] = (1-nd) * Var[i-1] + nd * (Price[i-1] - HWMA[i-1]) * (Price[i-1] - HWMA[i-1])

Args:
    close (pd.Series): Series of 'close's
    na (float): Smoothed series parameter (from 0 to 1). Default: 0.2
    nb (float): Trend parameter (from 0 to 1). Default: 0.1
    nc (float): Seasonality parameter (from 0 to 1). Default: 0.1
    nd (float): Channel variance parameter (from 0 to 1). Default: 0.1
    scalar (float): Multiplier for the width of the channel. Default: 1
    channel_eval (bool): Also return the channel width and the position of the
        price in it. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method
Returns:
    pd.DataFrame: HWM (Mid), HWU (Upper), HWL (Lower) columns, and HWW (width), HWPCT
        (price position) with channel_eval.
"""
