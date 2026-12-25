# Inertia (INERTIA)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic.overlap.linreg import linreg
from pandas_ta_classic.overlap.ma import ma
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, OneOf, nan_on_short_input
from pandas_ta_classic.volatility.rvi import rvi


def _inertia_rvi_mode(close, high, low, rvi_length, scalar, refined, thirds, mamode):
    """Compute RVI and return a ``(mode_suffix, rvi_series)`` tuple.

    Selects the correct :func:`rvi` call based on *refined* / *thirds* flags
    and returns a short string suffix (``"r"``, ``"t"``, or ``""``) together
    with the resulting series.

    Args:
        close (Series): Close price series.
        high (Series | None): High price series (required for refined/thirds).
        low (Series | None): Low price series (required for refined/thirds).
        rvi_length (int): Look-back period for RVI.
        scalar (float): Scalar multiplier for RVI.
        refined (bool): Use refined RVI variant.
        thirds (bool): Use thirds RVI variant.
        mamode (str): Moving-average mode passed to :func:`rvi`.

    Returns:
        tuple[str, Series | None]: ``(mode_suffix, rvi_series)``.
    """
    if refined:
        return "r", rvi(
            close,
            high=high,
            low=low,
            length=rvi_length,
            scalar=scalar,
            refined=refined,
            mamode=mamode,
        )
    if thirds:
        return "t", rvi(
            close,
            high=high,
            low=low,
            length=rvi_length,
            scalar=scalar,
            thirds=thirds,
            mamode=mamode,
        )
    return "", rvi(close, length=rvi_length, scalar=scalar, mamode=mamode)


@nan_on_short_input
def inertia(
    close: Series | None = None,
    high: Series | None = None,
    low: Series | None = None,
    length: Annotated[int, Bound(gt=1)] = 20,
    rvi_length: Annotated[int, Bound(gt=1)] = 14,
    scalar: Annotated[float, Bound(gt=0)] = 100,
    refined: Annotated[bool, Flag()] = False,
    thirds: Annotated[bool, Flag()] = False,
    mamode: Annotated[str, OneOf(tuple(ma()))] = 'ema',
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Inertia (INERTIA)"""
    # Validate Arguments
    # rvi() needs length > 1
    if refined and thirds:
        raise ValueError("inertia() refined and thirds are alternative modes; pass at most one")
    _length = max(length, rvi_length)
    close = verify_series(close, _length)
    offset = get_offset(offset)

    if close is None:
        return None

    if refined or thirds:
        # Not given at all is a caller error: both modes are defined over
        # high/low, and returning None made inertia(close, refined=True) look
        # like an ordinary short-input result.
        if high is None or low is None:
            mode = "refined" if refined else "thirds"
            raise ValueError(f"inertia() {mode}=True needs both high and low")
        high = verify_series(high, _length)
        low = verify_series(low, _length)
        if high is None or low is None:
            return None

    # Calculate Result
    _mode, rvi_ = _inertia_rvi_mode(close, high, low, rvi_length, scalar, refined, thirds, mamode)

    if rvi_ is None:
        return None
    inertia = linreg(rvi_, length=length)
    if inertia is None:
        return None

    # Offset
    inertia = apply_offset(inertia, offset)

    inertia = apply_fill(inertia, **kwargs)

    # Name & Category
    _props = f"_{length}_{rvi_length}"
    inertia.name = f"INERTIA{_mode}{_props}"
    inertia.category = "momentum"

    return inertia


inertia.__doc__ = """Inertia (INERTIA)

Inertia was developed by Donald Dorsey and was introduced in his article
in September, 1995. It is the Relative Volatility Index (RVI) smoothed by the Least
Squares Moving Average. Positive Inertia when values are greater than 50,
Negative Inertia otherwise.

Sources:
    https://www.investopedia.com/terms/r/relative_vigor_index.asp

Calculation:
    Default Inputs:
        length=20, rvi_length=14, scalar=100, mamode='ema'
    LSQRMA = Least Squares Moving Average

    INERTIA = LSQRMA(RVI(close, rvi_length), length)

Args:
    high (pd.Series): Series of 'high's
    low (pd.Series): Series of 'low's
    close (pd.Series): Series of 'close's
    length (int): It's period. Default: 20
    rvi_length (int): RVI period. Default: 14
    scalar (float): How much to magnify the RVI. Default: 100
    refined (bool): Use 'refined' calculation, which needs high and low. Default: False
    thirds (bool): Use 'thirds' calculation, which needs high and
        low. Default: False
    mamode (str): See ```help(ta.ma)```. Default: 'ema'
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
