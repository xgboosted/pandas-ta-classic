# Stochastic RSI (STOCHRSI)
from typing import Annotated, Any

from pandas import DataFrame, Series

from pandas_ta_classic import Imports
from pandas_ta_classic.overlap.ma import _ma_windows, ma
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, OneOf, degenerate_zero, nan_on_short_input

from .rsi import rsi


def _stochrsi_result_df(k_series, d_series, length, rsi_length, k, d):
    """Attach names/categories and return a result :class:`~pandas.DataFrame`.

    Extracted to avoid repeating the identical naming block in both the
    TA-Lib and the pure-Python code paths.

    Args:
        k_series (Series): Stochastic %K series.
        d_series (Series): Stochastic %D series.
        length (int): STOCHRSI look-back period.
        rsi_length (int): RSI look-back period.
        k (int): %K smoothing period.
        d (int): %D smoothing period.

    Returns:
        DataFrame: Two columns ``STOCHRSIk_…`` and ``STOCHRSId_…``.
    """
    _name = "STOCHRSI"
    _props = f"_{length}_{rsi_length}_{k}_{d}"
    k_series.name = f"{_name}k{_props}"
    d_series.name = f"{_name}d{_props}"
    k_series.category = d_series.category = "momentum"
    data = {k_series.name: k_series, d_series.name: d_series}
    df = DataFrame(data)
    df.name = f"{_name}{_props}"
    df.category = k_series.category
    return df


@nan_on_short_input
def stochrsi(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 14,
    rsi_length: Annotated[int, Bound(gt=0)] = 14,
    k: Annotated[int, Bound(gt=0)] = 3,
    d: Annotated[int, Bound(gt=0)] = 3,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'sma',
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Any,
) -> DataFrame | None:
    """Indicator: Stochastic RSI Oscillator (STOCHRSI)"""
    # Validate arguments
    close = verify_series(close, max(length, rsi_length, k, d))
    offset = get_offset(offset)
    _ma_windows(mamode, k=k, d=d)

    if close is None:
        return None

    # TA-Lib STOCHRSI folds the %K range and its smoothing into one period
    # (fastk_period), so it can only express the native path when k == 1 (no
    # %K smoothing).  Its timeperiod is the RSI period (rsi_length), its
    # fastk_period the stochastic range (length), and fastd_period the %D
    # smoothing (d).  Any other k or mamode, or an RSI period of 1 (TA-Lib rejects it), runs natively.
    if Imports["talib"] and talib and mamode == "sma" and k == 1 and rsi_length > 1:
        from talib import STOCHRSI as _STOCHRSI

        fastk, fastd = _STOCHRSI(close, timeperiod=rsi_length, fastk_period=length, fastd_period=d)
        stochrsi_k = Series(fastk, index=close.index)
        stochrsi_d = Series(fastd, index=close.index)
        stochrsi_k, stochrsi_d = apply_offset([stochrsi_k, stochrsi_d], offset)
        stochrsi_k, stochrsi_d = apply_fill([stochrsi_k, stochrsi_d], **kwargs)
        return _stochrsi_result_df(stochrsi_k, stochrsi_d, length, rsi_length, k, d)

    # Calculate Result
    rsi_ = rsi(close, length=rsi_length)
    if rsi_ is None:
        return None
    lowest_rsi = rsi_.rolling(length).min()
    highest_rsi = rsi_.rolling(length).max()

    # A window with no RSI range reads 0.0, TA-Lib's marker (see willr). On a
    # flat price run the RSI is constant in exact arithmetic but its Wilder
    # averages wobble by ~1e-14, and %K divided that wobble by itself into
    # noise anywhere in 0..100. RSI has a fixed 0..100 scale, so a range below
    # degenerate_zero()'s 1e-12 is that residue, never a real move.
    rsi_range = highest_rsi - lowest_rsi
    stoch = (100 * (rsi_ - lowest_rsi) / rsi_range).mask(degenerate_zero(rsi_range), 0.0)

    stochrsi_k = ma(mamode, stoch, length=k)
    if stochrsi_k is None:
        return None
    stochrsi_d = ma(mamode, stochrsi_k, length=d)
    if stochrsi_d is None:
        return None

    # Offset
    stochrsi_k, stochrsi_d = apply_offset([stochrsi_k, stochrsi_d], offset)

    stochrsi_k, stochrsi_d = apply_fill([stochrsi_k, stochrsi_d], **kwargs)

    return _stochrsi_result_df(stochrsi_k, stochrsi_d, length, rsi_length, k, d)


stochrsi.__doc__ = """Stochastic (STOCHRSI)

"Stochastic RSI and Dynamic Momentum Index" was created by Tushar Chande and Stanley Kroll and published in Stock & Commodities V.11:5 (189-199)

It is a range-bound oscillator with two lines moving between 0 and 100.
The first line (%K) displays the current RSI in relation to the period's
high/low range. The second line (%D) is a Simple Moving Average of the %K line.
The most common choices are a 14 period %K and a 3 period SMA for %D.

Sources:
    https://www.tradingview.com/wiki/Stochastic_(STOCH)

    On a flat run after real movement the RSI is constant in exact arithmetic
    but wobbles by about 1e-14. A window whose RSI range is below 1e-12 has no
    range and reads 0.0 here, as in TA-Lib 0.8; TA-Lib's STOCHRSI before 0.8
    divides the wobble by itself and reads noise anywhere in 0..100.

Calculation:
    Default Inputs:
        length=14, rsi_length=14, k=3, d=3
    RSI = Relative Strength Index
    SMA = Simple Moving Average (or the one mamode selects)

    RSI = RSI(close, rsi_length)
    LL  = lowest RSI for last length periods
    HH  = highest RSI for last length periods

    STOCHRSI  = 100 * (RSI - LL) / (HH - LL)
    STOCHRSIk = SMA(STOCHRSI, k)
    STOCHRSId = SMA(STOCHRSIk, d)

Args:
    close (pd.Series): Series of 'close's
    length (int): The STOCHRSI period. Default: 14
    rsi_length (int): RSI period. Default: 14
    k (int): The %K period, the smoothing of STOCHRSI. Default: 3
    d (int): The %D period, the smoothing of STOCHRSIk. Default: 3
    mamode (str): See ```help(ta.ma)```. Default: 'sma'
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. TA Lib does not smooth %K, so it runs only with k=1,
        mamode='sma' and rsi_length above 1; anything else runs natively. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.DataFrame: RSI %K, RSI %D columns.
"""
