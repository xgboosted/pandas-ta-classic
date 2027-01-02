"""O(N) sliding central-moment kernels compiled via Numba.

Implements anchored Pebay / Terriberry sliding central-moment recurrences for
orders 1..4 with a backward-error accumulator that triggers exact window
refreshes before accumulated floating-point cancellation can affect higher
moments, plus a zero-temporary-matrix fallback for arbitrary higher orders.
"""

import numpy as np

from pandas_ta_classic.utils._njit import njit


@njit(cache=True)
def _exact_moments(arr: np.ndarray, start: int, n: int, need3: bool, need4: bool) -> tuple[float, float, float, float, float]:
    anchor = arr[start]
    s = 0.0
    for j in range(n):
        s += arr[start + j] - anchor
    mu = s / n
    m2 = 0.0
    m3 = 0.0
    m4 = 0.0
    track3 = need3 or need4
    for j in range(n):
        d = (arr[start + j] - anchor) - mu
        d2 = d * d
        m2 += d2
        if track3:
            m3 += d2 * d
        if need4:
            m4 += d2 * d2
    return anchor, mu, m2, m3, m4


@njit(cache=True)
def _moments_exact_checked(arr: np.ndarray, start: int, n: int, need3: bool, need4: bool) -> tuple[float, float, float, float, float, bool]:
    for j in range(n):
        if not np.isfinite(arr[start + j]):
            return 0.0, 0.0, 0.0, 0.0, 0.0, False
    anchor, mu, m2, m3, m4 = _exact_moments(arr, start, n, need3, need4)
    return anchor, mu, m2, m3, m4, True


@njit(cache=True)
def _moments_add_step(
    x_new: float, anchor: float, mu: float, m2: float, m3: float, m4: float, err_acc: float, w: int, need3: bool, need4: bool
) -> tuple[float, float, float, float, float]:
    d = (x_new - anchor) - mu
    wf = float(w)
    dn = d / wf
    mu += dn
    d2 = d * d
    dn2 = dn * dn
    wm1 = wf - 1.0
    t2 = wm1 * d * dn
    if need4:
        m4_new = m4 - 4.0 * dn * m3 + 6.0 * dn2 * m2 + wm1 * (wf * wf - 3.0 * wf + 3.0) * d * dn2 * dn
        m3_new = m3 - 3.0 * dn * m2 + wm1 * (wf - 2.0) * d * dn2
        m2 += t2
        err_acc += t2 + 4.0 * abs(dn * m3) + 6.0 * dn2 * abs(m2) + wm1 * (wf * wf - 3.0 * wf + 3.0) * d2 * dn2
        return mu, m2, m3_new, m4_new, err_acc
    if need3:
        m3_new = m3 - 3.0 * dn * m2 + wm1 * (wf - 2.0) * d * dn2
        m2 += t2
        err_acc += t2
        return mu, m2, m3_new, m4, err_acc
    m2 += t2
    err_acc += t2
    return mu, m2, m3, m4, err_acc


@njit(cache=True)
def _store_moments(r2: np.ndarray, r3: np.ndarray, r4: np.ndarray, pos: int, m2: float, m3: float, m4: float, need3: bool, need4: bool) -> None:
    r2[pos] = m2
    if need3:
        r3[pos] = m3
    if need4:
        r4[pos] = m4


@njit(cache=True)
def _rolling_moments_grow_nb(
    arr: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    r4: np.ndarray,
    anchor: float,
    mu: float,
    m2: float,
    m3: float,
    m4: float,
    err_acc: float,
    valid: bool,
    min_periods: int,
    grow_end: int,
    need3: bool,
    need4: bool,
) -> tuple[float, float, float, float, float, float, bool]:
    for pos in range(min_periods, grow_end):
        x_new = arr[pos]
        if valid and np.isfinite(x_new):
            mu, m2, m3, m4, err_acc = _moments_add_step(x_new, anchor, mu, m2, m3, m4, err_acc, pos + 1, need3, need4)
            _store_moments(r2, r3, r4, pos, m2, m3, m4, need3, need4)
        elif np.isfinite(x_new):
            anchor, mu, m2, m3, m4, valid = _moments_exact_checked(arr, 0, pos + 1, need3, need4)
            err_acc = 0.0
            if valid:
                _store_moments(r2, r3, r4, pos, m2, m3, m4, need3, need4)
        else:
            valid = False
    return anchor, mu, m2, m3, m4, err_acc, valid


@njit(cache=True)
def _slide_234_nb(
    arr: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    r4: np.ndarray,
    length: int,
    anchor: float,
    mu: float,
    m2: float,
    m3: float,
    m4: float,
    err_acc: float,
    valid: bool,
) -> None:
    inv_l = 1.0 / length
    inv_lm1 = 1.0 / (length - 1)
    lm1 = float(length - 1)
    lm2 = float(length - 2)
    c4 = lm1 * (float(length) * float(length) - 3.0 * float(length) + 3.0)
    six_inv_l2 = 6.0 * inv_l * inv_l
    scale_rem = length * inv_lm1
    lm12 = lm1 * lm2
    has_r3 = r3.size > 0
    steps = 0

    for pos in range(length, arr.size):
        x_new = arr[pos]
        x_old = arr[pos - length]
        if valid and np.isfinite(x_new) and np.isfinite(x_old):
            steps += 1
            if steps == 256:
                anchor, mu, m2, m3, m4 = _exact_moments(arr, pos - length + 1, length, True, True)
                err_acc = 0.0
                steps = 0
            else:
                d_rem = (x_old - anchor) - mu
                d_add = d_rem * scale_rem
                mu -= d_add * inv_l
                dn_rem = d_add * inv_l
                dn_rem2 = dn_rem * dn_rem
                m2 -= d_add * d_rem
                m3 += 3.0 * dn_rem * m2 - lm12 * d_add * dn_rem2
                t4_a = 4.0 * dn_rem * m3
                t4_b = six_inv_l2 * d_add * d_add * abs(m2)
                t4_c = c4 * d_add * dn_rem * dn_rem2
                m4 += t4_a - t4_b - t4_c
                err_acc += abs(t4_a) + t4_b + t4_c

                d_in = (x_new - anchor) - mu
                dn_in = d_in * inv_l
                dn_in2 = dn_in * dn_in
                mu += dn_in
                t4_a = 4.0 * dn_in * m3
                t4_b = 6.0 * dn_in2 * abs(m2)
                t4_c = c4 * d_in * dn_in2 * dn_in
                m4 = m4 - t4_a + t4_b + t4_c
                m3 = m3 - 3.0 * dn_in * m2 + lm12 * d_in * dn_in2
                m2 += lm1 * d_in * dn_in
                err_acc += abs(t4_a) + t4_b + abs(t4_c)

                if m2 <= 0.0 or err_acc > 50.0 * abs(m4):
                    anchor, mu, m2, m3, m4 = _exact_moments(arr, pos - length + 1, length, True, True)
                    err_acc = 0.0
                    steps = 0
            r2[pos] = m2
            if has_r3:
                r3[pos] = m3
            r4[pos] = m4
        elif np.isfinite(x_new):
            anchor, mu, m2, m3, m4, valid = _moments_exact_checked(arr, pos - length + 1, length, True, True)
            err_acc = 0.0
            steps = 0
            if valid:
                r2[pos] = m2
                if has_r3:
                    r3[pos] = m3
                r4[pos] = m4
        else:
            valid = False


@njit(cache=True)
def _slide_23_nb(
    arr: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    length: int,
    anchor: float,
    mu: float,
    m2: float,
    m3: float,
    err_acc: float,
    valid: bool,
) -> None:
    inv_l = 1.0 / length
    inv_lm1 = 1.0 / (length - 1)
    lm1 = float(length - 1)
    lm12 = lm1 * float(length - 2)
    scale_rem = length * inv_lm1
    steps = 0

    for pos in range(length, arr.size):
        x_new = arr[pos]
        x_old = arr[pos - length]
        if valid and np.isfinite(x_new) and np.isfinite(x_old):
            steps += 1
            if steps == 256:
                anchor, mu, m2, m3, _ = _exact_moments(arr, pos - length + 1, length, True, False)
                err_acc = 0.0
                steps = 0
            else:
                d_rem = (x_old - anchor) - mu
                d_add = d_rem * scale_rem
                mu -= d_add * inv_l
                dn_rem = d_add * inv_l
                m2 -= d_add * d_rem
                t3_a = 3.0 * dn_rem * m2
                t3_b = lm12 * d_add * dn_rem * dn_rem
                m3 += t3_a - t3_b
                err_acc += abs(t3_a) + t3_b

                d_in = (x_new - anchor) - mu
                dn_in = d_in * inv_l
                mu += dn_in
                t3_a = 3.0 * dn_in * m2
                t3_b = lm12 * d_in * dn_in * dn_in
                m3 = m3 - t3_a + t3_b
                m2 += lm1 * d_in * dn_in
                err_acc += abs(t3_a) + t3_b

                if m2 <= 0.0 or err_acc > 500.0 * abs(m2):
                    anchor, mu, m2, m3, _ = _exact_moments(arr, pos - length + 1, length, True, False)
                    err_acc = 0.0
                    steps = 0
            r2[pos] = m2
            r3[pos] = m3
        elif np.isfinite(x_new):
            anchor, mu, m2, m3, _, valid = _moments_exact_checked(arr, pos - length + 1, length, True, False)
            err_acc = 0.0
            steps = 0
            if valid:
                r2[pos] = m2
                r3[pos] = m3
        else:
            valid = False


@njit(cache=True)
def _slide_2_nb(
    arr: np.ndarray,
    r2: np.ndarray,
    length: int,
    anchor: float,
    mu: float,
    m2: float,
    err_acc: float,
    valid: bool,
) -> None:
    inv_l = 1.0 / length
    inv_lm1 = 1.0 / (length - 1)
    lm1 = float(length - 1)
    scale_rem = length * inv_lm1
    steps = 0

    for pos in range(length, arr.size):
        x_new = arr[pos]
        x_old = arr[pos - length]
        if valid and np.isfinite(x_new) and np.isfinite(x_old):
            steps += 1
            if steps == 256:
                anchor, mu, m2, _, _ = _exact_moments(arr, pos - length + 1, length, False, False)
                err_acc = 0.0
                steps = 0
            else:
                d_rem = (x_old - anchor) - mu
                d_add = d_rem * scale_rem
                mu -= d_add * inv_l
                t2_rem = d_add * d_rem
                m2 -= t2_rem

                d_in = (x_new - anchor) - mu
                dn_in = d_in * inv_l
                mu += dn_in
                t2_in = lm1 * d_in * dn_in
                m2 += t2_in
                err_acc += abs(t2_rem) + t2_in

                if m2 <= 0.0 or err_acc > 1000.0 * abs(m2):
                    anchor, mu, m2, _, _ = _exact_moments(arr, pos - length + 1, length, False, False)
                    err_acc = 0.0
                    steps = 0
            r2[pos] = m2
        elif np.isfinite(x_new):
            anchor, mu, m2, _, _, valid = _moments_exact_checked(arr, pos - length + 1, length, False, False)
            err_acc = 0.0
            steps = 0
            if valid:
                r2[pos] = m2
        else:
            valid = False


@njit(cache=True)
def _rolling_moments_234_nb(arr: np.ndarray, length: int, min_periods: int, need3: bool, need4: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = arr.size
    r2 = np.full(n, np.nan)
    r3 = np.full(n, np.nan) if need3 else np.empty(0)
    r4 = np.full(n, np.nan) if need4 else np.empty(0)
    if n < min_periods:
        return r2, r3, r4
    if length == 1:
        for i in range(n):
            if np.isfinite(arr[i]):
                _store_moments(r2, r3, r4, i, 0.0, 0.0, 0.0, need3, need4)
        return r2, r3, r4

    anchor, mu, m2, m3, m4, valid = _moments_exact_checked(arr, 0, min_periods, need3, need4)
    if valid:
        _store_moments(r2, r3, r4, min_periods - 1, m2, m3, m4, need3, need4)

    if min_periods < min(length, n):
        anchor, mu, m2, m3, m4, err_acc, valid = _rolling_moments_grow_nb(
            arr, r2, r3, r4, anchor, mu, m2, m3, m4, 0.0, valid, min_periods, min(length, n), need3, need4
        )
    else:
        err_acc = 0.0

    if length < n:
        if need4:
            _slide_234_nb(arr, r2, r3, r4, length, anchor, mu, m2, m3, m4, err_acc, valid)
        elif need3:
            _slide_23_nb(arr, r2, r3, length, anchor, mu, m2, m3, err_acc, valid)
        else:
            _slide_2_nb(arr, r2, length, anchor, mu, m2, err_acc, valid)

    return r2, r3, r4


@njit(cache=True)
def _rolling_moments_general_nb(arr: np.ndarray, length: int, min_periods: int, orders: np.ndarray) -> np.ndarray:
    """Zero-temporary-matrix fallback for arbitrary moment orders (including k >= 5)."""
    n = arr.size
    m = orders.size
    out = np.full((m, n), np.nan)
    if n < min_periods:
        return out
    for pos in range(min_periods - 1, n):
        start = 0 if pos < length else pos - length + 1
        w = pos - start + 1
        s = 0.0
        ok = True
        for j in range(start, pos + 1):
            x = arr[j]
            if not np.isfinite(x):
                ok = False
                break
            s += x
        if not ok:
            continue
        mu = s / w
        for oi in range(m):
            k = orders[oi]
            acc = 0.0
            for j in range(start, pos + 1):
                d = arr[j] - mu
                acc += d**k
            out[oi, pos] = acc
    return out


def rolling_moments(values: np.ndarray, length: int, orders: tuple[int, ...], min_periods: int) -> tuple[np.ndarray, ...]:
    """Dispatch rolling central-moment sums to the O(N) kernel when orders <= 4."""
    if not orders:
        return ()
    n = len(values)
    if n < min_periods:
        return tuple(np.full(n, np.nan, dtype=np.float64) for _ in orders)

    unique_orders = set(orders)
    if unique_orders <= {1, 2, 3, 4}:
        need3 = 3 in unique_orders
        need4 = 4 in unique_orders
        r2, r3, r4 = _rolling_moments_234_nb(values, length, min_periods, need3, need4)
        results: list[np.ndarray] = []
        for k in orders:
            if k == 1:
                results.append(np.where(np.isfinite(r2), 0.0, np.nan))
            elif k == 2:
                results.append(r2)
            elif k == 3:
                results.append(r3)
            else:
                results.append(r4)
        return tuple(results)

    general = _rolling_moments_general_nb(values, length, min_periods, np.asarray(orders, dtype=np.int64))
    return tuple(general[i] for i in range(len(orders)))


@njit(cache=True)
def _skew_from_moments_nb(m2: np.ndarray, m3: np.ndarray, length: int, min_periods: int) -> np.ndarray:
    n = m2.size
    out = np.full(n, np.nan)
    if length < 3 or n < min_periods:
        return out
    full_factor = float(length) * np.sqrt(float(length - 1)) / float(length - 2)
    for i in range(min_periods - 1, n):
        w = i + 1 if i < length - 1 else length
        v2 = m2[i]
        if w < 3 or not np.isfinite(v2):
            continue
        if abs(v2) <= 1e-12:
            out[i] = 0.0
        elif w == length:
            out[i] = full_factor * m3[i] / (v2 * np.sqrt(v2))
        else:
            wf = float(w)
            out[i] = (wf * np.sqrt(wf - 1.0) / (wf - 2.0)) * m3[i] / (v2 * np.sqrt(v2))
    return out


@njit(cache=True)
def _kurtosis_from_moments_nb(m2: np.ndarray, m4: np.ndarray, length: int, min_periods: int) -> np.ndarray:
    n = m2.size
    out = np.full(n, np.nan)
    if length < 4 or n < min_periods:
        return out
    denom_c = float((length - 2) * (length - 3))
    full_num = float(length) * float(length + 1) * float(length - 1) / denom_c
    full_adj = 3.0 * float(length - 1) * float(length - 1) / denom_c
    for i in range(min_periods - 1, n):
        w = i + 1 if i < length - 1 else length
        v2 = m2[i]
        if w < 4 or not np.isfinite(v2):
            continue
        if abs(v2) <= 1e-12:
            out[i] = 0.0
        elif w == length:
            out[i] = full_num * m4[i] / (v2 * v2) - full_adj
        else:
            wf = float(w)
            dc = (wf - 2.0) * (wf - 3.0)
            out[i] = (wf * (wf + 1.0) * (wf - 1.0) / dc) * m4[i] / (v2 * v2) - 3.0 * (wf - 1.0) * (wf - 1.0) / dc
    return out
