"""TA-Lib's smoothing stages, bit for bit.

TA-Lib 0.8 chains its moving averages inside one loop (``ta_SMI.c``,
``ta_WAVETREND.c``, ``ta_DOSC.c``, ``ta_PSO.c``). Every stage computes as
``ta_EMA.c`` does: it seeds with the simple average of its first ``period``
inputs, summed from 0.0 in order, and then steps ``fma(beta, ema, k * x)``.
A signal SMA keeps a running sum, adding the newest value and dropping the
oldest. The stages below repeat those operations in the same order, so an
indicator built from them returns TA-Lib's bit pattern on every bar.
"""

import math

import numpy as np

from pandas_ta_classic.utils._njit import fma, njit


def two_pole_alpha(length: int) -> float:
    """The smoothing constant of Ehlers' two-pole filters (Gaussian, Butterworth, high-pass) for *length*."""
    s = math.sin(math.pi / length)
    b = 2.415 * (2.0 * s * s)
    return -b + math.sqrt(fma(b, b, 2.0 * b))


def ema_weights(period: int) -> tuple[float, float]:
    """``(beta, k)`` of an EMA stage, which sum to exactly 1.0, as TA-Lib computes them."""
    beta = (period - 1) / (period + 1)
    k = 1.0 - beta
    # Each subtraction is exact only from an operand in [0.5, 1).
    if beta < 0.5:
        beta = 1.0 - k
    return beta, k


@njit(cache=True)
def ema_stage(x: np.ndarray, start: int, period: int, beta: float, k: float) -> np.ndarray:
    """EMA of ``x[start:]``: the mean of its first ``period`` values on bar ``start + period - 1``, then the recursion."""
    result = np.full(x.size, np.nan)
    seed_bar = start + period - 1
    if seed_bar >= x.size:
        return result
    total = 0.0
    for i in range(start, seed_bar + 1):
        total = total + x[i]
    value = total / period
    result[seed_bar] = value
    for i in range(seed_bar + 1, x.size):
        value = fma(beta, value, k * x[i])
        result[i] = value
    return result


@njit(cache=True)
def mean_stage(x: np.ndarray, start: int, period: int) -> np.ndarray:
    """SMA of ``x[start:]`` on a running sum: add the newest value, divide, drop the oldest."""
    result = np.full(x.size, np.nan)
    total = 0.0
    for i in range(start, x.size):
        total = total + x[i]
        if i >= start + period - 1:
            result[i] = total / period
            total = total - x[i - period + 1]
    return result
