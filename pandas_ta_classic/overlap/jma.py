# Jurik Moving Average (JMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, _pos_float, nan_on_short_input, skip_leading_nan
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _jma_loop(close, length1, pow1, bet, beta, pr, sum_length):
    """Jurik Moving Average per-bar recursion (volatility bands + 3-stage filter).

    A faithful port of the original Python loop; all scalar coefficients are
    precomputed by the caller. The trailing-window average uses ``np.mean`` in
    place of the original ``np.average``; for an unweighted call these are the
    same operation and numpy computes them bit-for-bit identically, so the
    numba-OFF fallback path is bit-identical to the pre-njit output.

    Under numba (JIT on), however, ``np.mean`` compiles to numba's own
    reduction, whose summation order differs from numpy's at the ULP level.
    That ~1-ULP difference (relative error ~4e-16, full float64 precision)
    compounds through the recursive ``jma[i] = jma[i - 1] + det1`` update, so
    the JIT path lands within ~1 ULP of -- but not bit-identical to -- the
    original. Inconsequential for any practical use. This is the only optimised
    indicator in the change whose JIT and fallback paths are not bit-identical
    to each other; every other one is.
    """
    m = close.shape[0]
    jma = np.zeros(m)
    volty = np.zeros(m)
    v_sum = np.zeros(m)

    det0 = det1 = ma2 = 0.0
    jma[0] = ma1 = uBand = lBand = close[0]

    for i in range(1, m):
        price = close[i]

        # Price volatility
        del1 = price - uBand
        del2 = price - lBand
        volty[i] = max(abs(del1), abs(del2)) if abs(del1) != abs(del2) else 0.0

        # Relative price volatility factor
        v_sum[i] = v_sum[i - 1] + (volty[i] - volty[max(i - sum_length, 0)]) / sum_length
        avg_volty = np.mean(v_sum[max(i - 65, 0) : i + 1])
        d_volty = 0.0 if avg_volty == 0 else volty[i] / avg_volty
        r_volty = max(1.0, min(np.power(length1, 1.0 / pow1), d_volty))

        # Jurik volatility bands
        pow2 = np.power(r_volty, pow1)
        kv = np.power(bet, np.sqrt(pow2))
        uBand = price if (del1 > 0) else price - (kv * del1)
        lBand = price if (del2 < 0) else price - (kv * del2)

        # Jurik Dynamic Factor
        power = np.power(r_volty, pow1)
        alpha = np.power(beta, power)

        # 1st stage - preliminary smoothing by adaptive EMA
        ma1 = ((1 - alpha) * price) + (alpha * ma1)

        # 2nd stage - one more preliminary smoothing by Kalman filter
        det0 = ((price - ma1) * (1 - beta)) + (beta * det0)
        ma2 = ma1 + pr * det0

        # 3rd stage - final smoothing by unique Jurik adaptive filter
        det1 = ((ma2 - jma[i - 1]) * (1 - alpha) * (1 - alpha)) + (alpha * alpha * det1)
        jma[i] = jma[i - 1] + det1

    return jma


def _jma_phase_ratio(phase):
    """Map *phase* to the JMA PR smoothing coefficient.

    Returns 0.5 when *phase* < -100, 2.5 when *phase* > 100, otherwise
    ``1.5 + phase * 0.01``.

    Args:
        phase (float): JMA phase parameter (clamped internally).

    Returns:
        float: PR coefficient used in the JMA calculation.
    """
    if phase < -100:
        return 0.5
    if phase > 100:
        return 2.5
    return 1.5 + phase * 0.01


@nan_on_short_input
@skip_leading_nan("close", interior=True)
def jma(
    close: Series,
    length: float | None = None,
    phase: Annotated[float, Bound()] = 0,
    offset: int | None = None,
    **kwargs: Any,
) -> Series:
    """Indicator: Jurik Moving Average (JMA)"""
    # Validate Arguments
    # length < 2 truncates to 0 (sqrt(-0.5) RuntimeWarning) or takes log(0) (RuntimeWarning)
    _length = int(_pos_float(length, 7, "length", gt=None, ge=2))  # float lengths are truncated, as before
    if phase == 0:
        phase = 0  # keep the JMA_7_0 column name for an explicit 0.0
    close = verify_series(close, _length)
    offset = get_offset(offset)

    # Static variables
    sum_length = 10
    length = 0.5 * (_length - 1)
    pr = _jma_phase_ratio(phase)
    length1 = max((np.log(np.sqrt(length)) / np.log(2.0)) + 2.0, 0)
    pow1 = max(length1 - 2.0, 0.5)
    length2 = length1 * np.sqrt(length)
    bet = length2 / (length2 + 1)
    beta = 0.45 * (_length - 1) / (0.45 * (_length - 1) + 2.0)

    jma = _jma_loop(close.to_numpy(dtype=float), length1, pow1, bet, beta, pr, sum_length)

    # Remove initial lookback data and convert to pandas frame
    jma[0 : _length - 1] = np.nan
    jma = Series(jma, index=close.index)

    # Offset
    jma = apply_offset(jma, offset)

    jma = apply_fill(jma, **kwargs)

    # Name & Category
    jma.name = f"JMA_{_length}_{phase}"
    jma.category = "overlap"

    return jma


jma.__doc__ = """Jurik Moving Average (JMA)

Mark Jurik's Moving Average (JMA) attempts to eliminate noise to see the "true"
underlying activity. It has extremely low lag, is very smooth and is responsive
to market gaps.

Sources:
    https://c.mql5.com/forextsd/forum/164/jurik_1.pdf
    https://www.prorealcode.com/prorealtime-indicators/jurik-volatility-bands/

Calculation:
    Default Inputs:
        length=7, phase=0

Args:
    close (pd.Series): Series of 'close's
    length (int): Period of calculation, at least 2. Default: 7
    phase (float): How heavy/light the average is [-100, 100]. Default: 0
    offset (int): How many lengths to offset the result. Default: 0

Kwargs:
    fillna (value, optional): pd.DataFrame.fillna(value)
    fill_method (value, optional): Type of fill method

Returns:
    pd.Series: New feature generated.
"""
