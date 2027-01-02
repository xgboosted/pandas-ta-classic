# Exponential Moving Average (EMA)
from typing import Annotated, Any

import numpy as np
from pandas import Series

from pandas_ta_classic import Imports
from pandas_ta_classic.utils import apply_fill, apply_offset, get_offset, verify_series
from pandas_ta_classic.utils._core import Bound, Flag, Options, _ShortInput, nan_on_short_input
from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _classify_inf(pos_inf: int, neg_inf: int) -> float:
    if pos_inf > 0 and neg_inf > 0:
        return np.nan
    if pos_inf > 0:
        return np.inf
    if neg_inf > 0:
        return -np.inf
    return np.nan


@njit(cache=True)
def _sma_window_mean_nb(arr: np.ndarray, start: int, end: int) -> float:
    s = 0.0
    cnt = 0
    pos_inf = 0
    neg_inf = 0
    for j in range(start, end):
        v = arr[j]
        if np.isnan(v):
            continue
        if np.isfinite(v):
            s += v
            cnt += 1
        elif v > 0.0:
            pos_inf += 1
        else:
            neg_inf += 1
    if pos_inf > 0 or neg_inf > 0:
        return _classify_inf(pos_inf, neg_inf)
    return s / cnt


@njit(cache=True)
def _sma_seed_nb(arr: np.ndarray, length: int) -> tuple[int, float, bool]:
    n = arr.size
    fv_pos = -1
    for i in range(n):
        if not np.isnan(arr[i]):
            fv_pos = i
            break
    if fv_pos < 0 or fv_pos + length > n:
        return -1, np.nan, False
    return fv_pos, _sma_window_mean_nb(arr, fv_pos, fv_pos + length), True


@njit(cache=True)
def _ema_seed_state_nb(arr: np.ndarray, out: np.ndarray, start: int, seed_val: float) -> tuple[bool, bool, int]:
    if not np.isfinite(seed_val):
        out[start] = np.nan
        return False, False, -1
    if not np.isnan(arr[start]):
        out[start] = seed_val
        return True, False, start
    out[start] = np.nan
    return True, True, -1


@njit(cache=True)
def _ema_adjust_miss_step(x: float, num: float, den: float, decay: float, started: bool) -> tuple[float, float, float]:
    if not started:
        return num, den, np.nan
    num *= decay
    den *= decay
    if not np.isnan(x) and den > 0.0:
        return num, den, num / den
    return num, den, np.nan


@njit(cache=True)
def _ema_ewm_adjust_nb(
    arr: np.ndarray,
    out: np.ndarray,
    start: int,
    seed_val: float,
    has_seed: bool,
    decay: float,
) -> int:
    n = arr.size
    num = 0.0
    den = 0.0
    started = False
    fv = -1
    i = 0
    if has_seed:
        started, _, fv = _ema_seed_state_nb(arr, out, start, seed_val)
        if started:
            num = seed_val
            den = 1.0
        i = start + 1

    while i < n:
        x = arr[i]
        if not np.isfinite(x):
            num, den, out[i] = _ema_adjust_miss_step(x, num, den, decay, started)
            if fv < 0 and not np.isnan(out[i]):
                fv = i
            i += 1
            continue
        if not started:
            num = x
            den = 1.0
            started = True
        else:
            num = decay * num + x
            den = decay * den + 1.0
        out[i] = num / den
        if fv < 0:
            fv = i
        i += 1
        while i < n and np.isfinite(arr[i]):
            num = decay * num + arr[i]
            den = decay * den + 1.0
            out[i] = num / den
            i += 1
    return fv


@njit(cache=True)
def _ema_recursive_miss_step(x: float, avg: float, old_wt: float, decay: float, started: bool) -> tuple[float, float]:
    if not started:
        return old_wt, np.nan
    old_wt *= decay
    return old_wt, (avg if not np.isnan(x) else np.nan)


@njit(cache=True)
def _ema_recursive_valid_step(
    x: float, avg: float, old_wt: float, alpha: float, decay: float, started: bool, prev_miss: bool
) -> tuple[float, float, bool, bool]:
    if not started:
        return x, 1.0, True, False
    if prev_miss:
        old_wt *= decay
        s = old_wt + alpha
        return (old_wt * avg + alpha * x) / s, 1.0, True, False
    return decay * avg + alpha * x, old_wt, True, False


@njit(cache=True)
def _ema_ewm_recursive_nb(
    arr: np.ndarray,
    out: np.ndarray,
    start: int,
    seed_val: float,
    has_seed: bool,
    alpha: float,
    decay: float,
) -> int:
    n = arr.size
    avg = 0.0
    old_wt = 1.0
    started = False
    prev_miss = False
    fv = -1
    i = 0
    if has_seed:
        started, prev_miss, fv = _ema_seed_state_nb(arr, out, start, seed_val)
        if started:
            avg = seed_val
        i = start + 1

    while i < n:
        x = arr[i]
        if not np.isfinite(x):
            old_wt, out[i] = _ema_recursive_miss_step(x, avg, old_wt, decay, started)
            if started:
                prev_miss = True
            if fv < 0 and not np.isnan(out[i]):
                fv = i
            i += 1
            continue
        avg, old_wt, started, prev_miss = _ema_recursive_valid_step(x, avg, old_wt, alpha, decay, started, prev_miss)
        out[i] = avg
        if fv < 0:
            fv = i
        i += 1
        while i < n and np.isfinite(arr[i]):
            avg = decay * avg + alpha * arr[i]
            out[i] = avg
            i += 1
    return fv


@njit(cache=True)
def _ema_stage_nb(arr: np.ndarray, out: np.ndarray, length: int, adjust: bool, sma: bool) -> int:
    n = arr.size
    if n < length or length <= 0:
        for i in range(n):
            out[i] = np.nan
        return -1

    alpha = 2.0 / (length + 1.0)
    decay = 1.0 - alpha
    has_seed = False
    start = 0
    seed_val = np.nan

    if sma:
        fv_pos, seed_val, has_seed = _sma_seed_nb(arr, length)
        if not has_seed:
            for i in range(n):
                out[i] = np.nan
            return -1
        for i in range(fv_pos + length - 1):
            out[i] = np.nan
        start = fv_pos + length - 1

    if adjust:
        return _ema_ewm_adjust_nb(arr, out, start, seed_val, has_seed, decay)
    return _ema_ewm_recursive_nb(arr, out, start, seed_val, has_seed, alpha, decay)


@njit(cache=True)
def _ema_chain_nb(arr: np.ndarray, length: int, depth: int, adjust: bool, sma: bool) -> tuple[np.ndarray, bool]:
    n = arr.size
    out = np.empty((depth, n), dtype=np.float64)
    if depth <= 0:
        return out, True
    cur = arr
    start = 0
    for d in range(depth):
        for i in range(start):
            out[d, i] = np.nan
        rem = n - start
        if rem < length:
            for dd in range(d, depth):
                for i in range(start, n):
                    out[dd, i] = np.nan
            return out, d + 1 >= depth
        fv = _ema_stage_nb(cur, out[d, start:], length, adjust, sma)
        if fv < 0:
            for dd in range(d + 1, depth):
                for i in range(start, n):
                    out[dd, i] = np.nan
            return out, d + 1 >= depth
        start += fv
        cur = out[d, start:]
    return out, True


@njit(cache=True)
def _ema_chain_steady_nb(
    arr: np.ndarray,
    out: np.ndarray,
    i: int,
    depth: int,
    min_stage: int,
    weights: np.ndarray,
    alpha: float,
    decay: float,
    avg: np.ndarray,
) -> int:
    n = arr.size
    if depth == 2 and min_stage == 0:
        w0 = weights[0]
        w1 = weights[1]
        a0 = avg[0]
        a1 = avg[1]
        while i < n and np.isfinite(arr[i]):
            x = arr[i]
            a0 = decay * a0 + alpha * x
            a1 = decay * a1 + alpha * a0
            out[i] = w0 * a0 + w1 * a1
            i += 1
        avg[0] = a0
        avg[1] = a1
        return i
    if depth == 3 and min_stage == 0:
        w0 = weights[0]
        w1 = weights[1]
        w2 = weights[2]
        a0 = avg[0]
        a1 = avg[1]
        a2 = avg[2]
        while i < n and np.isfinite(arr[i]):
            x = arr[i]
            a0 = decay * a0 + alpha * x
            a1 = decay * a1 + alpha * a0
            a2 = decay * a2 + alpha * a1
            out[i] = w0 * a0 + w1 * a1 + w2 * a2
            i += 1
        avg[0] = a0
        avg[1] = a1
        avg[2] = a2
        return i
    if depth == 6 and min_stage == 2:
        w2 = weights[2]
        w3 = weights[3]
        w4 = weights[4]
        w5 = weights[5]
        a0 = avg[0]
        a1 = avg[1]
        a2 = avg[2]
        a3 = avg[3]
        a4 = avg[4]
        a5 = avg[5]
        while i < n and np.isfinite(arr[i]):
            x = arr[i]
            a0 = decay * a0 + alpha * x
            a1 = decay * a1 + alpha * a0
            a2 = decay * a2 + alpha * a1
            a3 = decay * a3 + alpha * a2
            a4 = decay * a4 + alpha * a3
            a5 = decay * a5 + alpha * a4
            out[i] = w2 * a2 + w3 * a3 + w4 * a4 + w5 * a5
            i += 1
        avg[0] = a0
        avg[1] = a1
        avg[2] = a2
        avg[3] = a3
        avg[4] = a4
        avg[5] = a5
        return i
    while i < n and np.isfinite(arr[i]):
        val = arr[i]
        acc = 0.0
        for d in range(depth):
            avg[d] = decay * avg[d] + alpha * val
            val = avg[d]
            if d >= min_stage:
                acc += weights[d] * val
        out[i] = acc
        i += 1
    return i


@njit(cache=True)
def _ema_chain_seed_step(
    val: float,
    length: int,
    seed_pos: np.ndarray,
    seed_valid: np.ndarray,
    seed_sum: np.ndarray,
    seed_pinf: np.ndarray,
    seed_ninf: np.ndarray,
    seed_done: np.ndarray,
    d: int,
) -> float:
    if seed_pos[d] == 0 and np.isnan(val):
        return np.nan
    seed_pos[d] += 1
    if not np.isnan(val):
        seed_valid[d] += 1
        if np.isfinite(val):
            seed_sum[d] += val
        elif val > 0.0:
            seed_pinf[d] += 1
        else:
            seed_ninf[d] += 1
    if seed_pos[d] < length:
        return np.nan
    seed_done[d] = True
    if seed_pinf[d] > 0 or seed_ninf[d] > 0:
        return _classify_inf(seed_pinf[d], seed_ninf[d])
    return seed_sum[d] / seed_valid[d]


@njit(cache=True)
def _ema_chain_update_stage(
    val: float,
    alpha: float,
    decay: float,
    started: np.ndarray,
    prev_miss: np.ndarray,
    old_wt: np.ndarray,
    avg: np.ndarray,
    d: int,
    max_started: int,
) -> tuple[float, int]:
    if not np.isfinite(val):
        if started[d]:
            old_wt[d] *= decay
            prev_miss[d] = True
            return (avg[d] if not np.isnan(val) else np.nan), max_started
        return np.nan, max_started
    if not started[d]:
        avg[d] = val
        old_wt[d] = 1.0
        started[d] = True
        return val, max(max_started, d)
    if not prev_miss[d]:
        avg[d] = decay * avg[d] + alpha * val
        return avg[d], max_started
    old_wt[d] *= decay
    s = old_wt[d] + alpha
    avg[d] = (old_wt[d] * avg[d] + alpha * val) / s
    old_wt[d] = 1.0
    prev_miss[d] = False
    return avg[d], max_started


@njit(cache=True)
def _ema_chain_slow_step(
    val: float,
    length: int,
    depth: int,
    min_stage: int,
    weights: np.ndarray,
    alpha: float,
    decay: float,
    sma: bool,
    started: np.ndarray,
    prev_miss: np.ndarray,
    old_wt: np.ndarray,
    avg: np.ndarray,
    seed_pos: np.ndarray,
    seed_valid: np.ndarray,
    seed_sum: np.ndarray,
    seed_pinf: np.ndarray,
    seed_ninf: np.ndarray,
    seed_done: np.ndarray,
    max_started: int,
) -> tuple[float, bool, int]:
    acc = 0.0
    acc_valid = True
    for d in range(depth):
        if sma and not seed_done[d]:
            val = _ema_chain_seed_step(val, length, seed_pos, seed_valid, seed_sum, seed_pinf, seed_ninf, seed_done, d)
        val, max_started = _ema_chain_update_stage(val, alpha, decay, started, prev_miss, old_wt, avg, d, max_started)
        if d >= min_stage:
            if np.isnan(val):
                acc_valid = False
            elif acc_valid:
                acc += weights[d] * val

    return acc, acc_valid and max_started >= min_stage, max_started


@njit(cache=True)
def _ema_chain_weighted_nb(
    arr: np.ndarray,
    length: int,
    depth: int,
    min_stage: int,
    weights: np.ndarray,
    sma: bool,
) -> tuple[np.ndarray, bool]:
    n = arr.size
    if depth <= 0:
        return np.full(n, np.nan), True
    min_rows = depth * (length - 1) + 1 if sma else length
    if n < min_rows or length <= 0:
        return np.empty(0, dtype=np.float64), False
    out = np.full(n, np.nan)

    alpha = 2.0 / (length + 1.0)
    decay = 1.0 - alpha

    started = np.zeros(depth, dtype=np.bool_)
    prev_miss = np.zeros(depth, dtype=np.bool_)
    old_wt = np.ones(depth, dtype=np.float64)
    avg = np.zeros(depth, dtype=np.float64)
    seed_pos = np.zeros(depth, dtype=np.int64)
    seed_valid = np.zeros(depth, dtype=np.int64)
    seed_sum = np.zeros(depth, dtype=np.float64)
    seed_pinf = np.zeros(depth, dtype=np.int64)
    seed_ninf = np.zeros(depth, dtype=np.int64)
    seed_done = np.zeros(depth, dtype=np.bool_)
    max_started = -1

    i = 0
    while i < n:
        if max_started == depth - 1:
            any_miss = False
            for d in range(depth):
                if prev_miss[d]:
                    any_miss = True
                    break
            if not any_miss and np.isfinite(arr[i]):
                i = _ema_chain_steady_nb(arr, out, i, depth, min_stage, weights, alpha, decay, avg)
                continue

        acc, valid_out, max_started = _ema_chain_slow_step(
            arr[i],
            length,
            depth,
            min_stage,
            weights,
            alpha,
            decay,
            sma,
            started,
            prev_miss,
            old_wt,
            avg,
            seed_pos,
            seed_valid,
            seed_sum,
            seed_pinf,
            seed_ninf,
            seed_done,
            max_started,
        )
        if valid_out:
            out[i] = acc
        i += 1

    return out, max_started >= depth - 1


def _ema_chain_weighted(
    arr: np.ndarray,
    length: int,
    depth: int,
    min_stage: int,
    weights: np.ndarray,
    sma: bool,
) -> np.ndarray:
    out, ok = _ema_chain_weighted_nb(arr, length, depth, min_stage, weights, sma)
    if not ok:
        raise _ShortInput
    return out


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
    if Imports["talib"] and talib and not adjust and sma:
        from talib import EMA

        ema = EMA(close, length)
    else:
        arr = close.to_numpy(dtype=np.float64, na_value=np.nan)
        out = np.empty(arr.size, dtype=np.float64)
        _ema_stage_nb(arr, out, length, bool(adjust), bool(sma))
        ema = Series(out, index=close.index)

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
    if depth <= 0:
        return []
    adjust = bool(kwargs.get("adjust", False))
    sma = bool(kwargs.get("sma", True))
    arr = close.to_numpy(dtype=np.float64, na_value=np.nan)
    stages, ok = _ema_chain_nb(arr, length, depth, adjust, sma)
    if not ok:
        raise _ShortInput
    return [Series(stages[d], index=close.index) for d in range(depth)]
