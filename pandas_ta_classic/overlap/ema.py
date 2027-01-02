# Exponential Moving Average (EMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import _TAL_MAX_PERIOD, Bound, Flag, Options, _ShortInput, nan_on_short_input, pad_positions


@nan_on_short_input
def ema(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 10,
    talib: Annotated[bool, Flag()] = False,
    offset: int | None = None,
    **kwargs: Annotated[Any, Options(adjust=Flag(False), sma=Flag(True))],
) -> Series:
    """Indicator: Exponential Moving Average (EMA)"""
    # Validate Arguments
    adjust = kwargs.pop("adjust")
    sma = kwargs.pop("sma")
    close = verify_series(close, length)
    offset = get_offset(offset)

    # Calculate Result
    if Imports["talib"] and talib and not adjust and sma and length <= _TAL_MAX_PERIOD:
        from talib import EMA

        ema = EMA(close, length)
    else:
        missing = close.isna()
        if sma:
            close = close.copy()
            # Find the first valid (non-NaN) position so the SMA seed is
            # computed from exactly `length` consecutive valid values — matching
            # TA-Lib's EMA lookback behaviour for chained/lagged inputs.
            first_valid = close.first_valid_index()
            fv_pos = None if first_valid is None else close.index.get_loc(first_valid)
            if fv_pos is not None and fv_pos + length <= close.size:
                sma_nth = close.iloc[fv_pos : fv_pos + length].mean()
                close.iloc[: fv_pos + length - 1] = np.nan
                close.iloc[fv_pos + length - 1] = sma_nth
            elif fv_pos is not None:
                # Fewer than `length` valid values follow the first valid one, so
                # the SMA seed does not exist and the EMA is undefined throughout.
                # Callers reach this by chaining (trix applies ema three times, so
                # each inner NaN prefix pushes the seed further out), which the
                # single-window min_length check in verify_series cannot model.
                close.iloc[:] = np.nan
        ema = close.ewm(span=length, adjust=adjust).mean()
        # ewm() writes its last average on a missing bar; the bar has no value
        # (the recursion still carries its state across it)
        ema = ema.mask(missing)

    # Offset
    ema = apply_offset(ema, offset)
    ema = apply_fill(ema, **kwargs)

    # Name & Category
    ema.name = f"EMA_{length}"
    ema.category = "overlap"

    return ema


ema.__doc__ = """Exponential Moving Average (EMA)

The Exponential Moving Average is a more responsive moving average compared to the
Simple Moving Average (SMA).  The weights are determined by alpha,
2 / (length + 1), which shrinks as the length grows.  There are several different methods of calculating
EMA.  One method uses just the standard definition of EMA and another uses the
SMA to generate the initial value for the rest of the calculation.

Sources:
    https://chartschool.stockcharts.com/table-of-contents/technical-indicators-and-overlays/technical-overlays/moving-averages-simple-and-exponential
    https://www.investopedia.com/ask/answers/122314/what-exponential-moving-average-ema-formula-and-how-ema-calculated.asp

Calculation:
    Default Inputs:
        length=10, adjust=False, sma=True
    if sma:
        sma_nth = close[0:length].sum() / length
        close[:length - 1] = np.nan
        close.iloc[length - 1] = sma_nth
    EMA = close.ewm(span=length, adjust=adjust).mean()

Args:
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 10
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Default: False
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    adjust (bool, optional): If True, divides by the sum of the weights so
        far, as pandas' ewm(adjust=True) does. Default: False
    sma (bool, optional): If True, uses SMA for initial value. Default: True
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""


def _ema_chain(close: Series, length: int, depth: int, **kwargs):
    """Repeatedly apply EMA, stripping leading NaN between stages.

    This matches TA-Lib's lookback of ``depth * (length - 1)`` for
    indicators like DEMA (depth=2), TEMA (depth=3), and T3 (depth=6).

    Parameters
    ----------
    close : pd.Series
        Input price series.
    length : int
        EMA period.
    depth : int
        Number of EMA passes (2 for DEMA, 3 for TEMA, 6 for T3).
    **kwargs
        Forwarded to each ``ema()`` call.

    Returns
    -------
    list of pd.Series
        The ``depth`` EMA results in order (e1, e2, …).  Each result
        retains the full index of the original *close*.  A stage that is
        all NaN before the last raises :class:`_ShortInput`: the input is
        too short for the chain, as for any window inside an indicator.
    """
    results = []
    feed = close
    start = 0  # position of feed's first row in close
    for _ in range(depth):
        e = ema(close=feed, length=length, talib=False, **kwargs)
        # Each stage is fed a trimmed series, so pad it back before handing it
        # back: callers combine the stages arithmetically and expect close's index.
        results.append(pad_positions(e, close.index, np.arange(start, close.size)))
        # Strip leading NaN so the next EMA seeds at the right bar.
        valid = e.notna().to_numpy()
        if not valid.any():
            if len(results) < depth:
                raise _ShortInput
            return results
        start += int(valid.argmax())
        feed = e.iloc[int(valid.argmax()) :]
    return results
