# Chande Momentum Oscillator (CMO)
from typing import Annotated, Any

from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.overlap.rma import rma
from pandas_ta_classic.utils import (
    apply_fill,
    apply_offset,
    get_drift,
    get_offset,
    verify_series,
)
from pandas_ta_classic.utils._core import Bound, Flag, nan_on_short_input


@nan_on_short_input
def cmo(
    close: Series,
    length: Annotated[int, Bound(gt=0)] = 14,
    scalar: Annotated[float, Bound()] = 100,
    talib: Annotated[bool, Flag()] = False,
    drift: int | None = None,
    offset: int | None = None,
    **kwargs: Any,
) -> Series | None:
    """Indicator: Chande Momentum Oscillator (CMO)"""
    # Validate Arguments
    close = verify_series(close, length)
    drift = get_drift(drift)
    offset = get_offset(offset)

    if close is None:
        return None

    # Calculate Result
    # TA-Lib cannot express a non-default drift, scalar; run natively instead of ignoring it
    if Imports["talib"] and talib and scalar == 100 and drift == 1 and length > 1:
        from talib import CMO

        cmo = CMO(close, length)
    else:
        mom = close.diff(drift)
        positive = mom.copy().clip(lower=0)
        negative = mom.copy().clip(upper=0).abs()

        if talib:
            pos_ = rma(positive, length)
            neg_ = rma(negative, length)
            if pos_ is None or neg_ is None:
                return None
        else:
            pos_ = positive.rolling(length).sum()
            neg_ = negative.rolling(length).sum()

        # A window with no movement at all divides 0/0. TA-Lib reads 0.0 there;
        # see tests/contracts/test_degenerate_input.py.
        denominator = pos_ + neg_
        cmo = (scalar * (pos_ - neg_) / denominator).mask(denominator == 0, 0.0)

    # Offset
    cmo = apply_offset(cmo, offset)

    cmo = apply_fill(cmo, **kwargs)

    # Name and Categorize it
    cmo.name = f"CMO_{length}"
    cmo.category = "momentum"

    return cmo


cmo.__doc__ = """Chande Momentum Oscillator (CMO)

Attempts to capture the momentum of an asset with overbought at 50 and
oversold at -50.

Sources:
    https://ta-lib.org/functions/cmo.html
    https://www.tradingview.com/script/hdrf0fXV-Variable-Index-Dynamic-Average-VIDYA/

Calculation:
    Default Inputs:
        length=14, scalar=100, drift=1

    MOM = close.diff(drift)
    PSUM = SUM of the positive MOM over length
    NSUM = SUM of the absolute negative MOM over length

    CMO = scalar * (PSUM - NSUM) / (PSUM + NSUM)

Args:
    close (pd.Series): Series of 'close's
    length (int): The period. Default: 14
    scalar (float): How much to magnify. Default: 100
    talib (bool): If TA Lib is installed and talib is True, Returns the TA Lib
        version. Without TA Lib, or with another scalar, drift or a length of
        1, talib=True runs TA Lib's method natively: PSUM and NSUM are RMA
        averages instead of sums. Default: False
    drift (int): The difference period. Default: 1
    offset (int): How many periods to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
