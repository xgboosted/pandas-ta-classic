"""Targeted accuracy, stability, and edge-case tests for O(N) rolling central moments."""

import numpy as np
import pytest
from pandas import Series

import pandas_ta_classic as ta
from pandas_ta_classic.utils import np_rolling_moments


def _ref_moments(arr: np.ndarray, length: int, orders: tuple[int, ...], min_periods: int | None = None) -> tuple[np.ndarray, ...]:
    mp = length if min_periods is None else min_periods
    n = len(arr)
    out = [np.full(n, np.nan, dtype=np.float64) for _ in orders]
    for pos in range(mp - 1, n):
        start = 0 if pos < length else pos - length + 1
        w = arr[start : pos + 1]
        if not np.all(np.isfinite(w)):
            continue
        dev = w - w.mean()
        for i, k in enumerate(orders):
            out[i][pos] = float(np.sum(dev**k))
    return tuple(out)


def _assert_moments_close(
    got: tuple[np.ndarray, ...], expected: tuple[np.ndarray, ...], orders: tuple[int, ...], length: int, rtol: float = 1e-9
) -> None:
    assert len(got) == len(expected)
    # Compute global scale from the 2nd central moment so zero-crossings of odd
    # moments are measured against the window's natural moment scale rather than 0.
    e_map = dict(zip(orders, expected))
    s2 = float(np.nanmax(np.abs(e_map[2]))) if 2 in e_map and np.isfinite(e_map[2]).any() else 1.0
    for k, g, e in zip(orders, got, expected):
        assert g.dtype == np.float64
        np.testing.assert_array_equal(np.isnan(g), np.isnan(e), err_msg=f"nan mismatch k={k} L={length}")
        mask = np.isfinite(e)
        if not mask.any() or k == 1 or (length == 2 and k % 2 == 1):
            if mask.any():
                np.testing.assert_allclose(g[mask], 0.0, atol=1e-11 * max(s2 ** (k / 2.0), 1.0))
            continue
        e_m = e[mask]
        scale = float(np.max(np.abs(e_m)))
        natural = max(scale, s2 ** (k / 2.0) if k >= 3 else 0.0)
        if natural <= 1e-20:
            np.testing.assert_allclose(g[mask], 0.0, atol=1e-12)
        else:
            err = float(np.max(np.abs(g[mask] - e_m)))
            assert err <= rtol * natural, f"k={k} L={length}: max_err={err:.3e} > {rtol:.1e} * {natural:.3e}"


@pytest.mark.parametrize("orders", [(), (2,), (2, 3), (2, 4), (2, 3, 4), (1, 2), (2, 5)])
@pytest.mark.parametrize(("length", "mp"), [(1, 1), (2, 1), (3, 2), (10, 10), (10, 3), (30, 30), (100, 10)])
def test_np_rolling_moments_matches_exact_reference(orders: tuple[int, ...], length: int, mp: int) -> None:
    rng = np.random.default_rng(13)
    arr = 100.0 + np.cumsum(rng.standard_normal(300))
    got = np_rolling_moments(arr, length, *orders, min_periods=mp)
    expected = _ref_moments(arr, length, orders, min_periods=mp)
    _assert_moments_close(got, expected, orders, length, rtol=1e-9)


def test_np_rolling_moments_preserves_precision_under_shift_scale_and_spikes() -> None:
    rng = np.random.default_rng(29)
    base = 100.0 + np.cumsum(rng.standard_normal(800))

    # Large offset with small signal: anchored recurrence matches longdouble closely
    shifted = 1e9 + rng.normal(0.0, 1e-2, 800)
    for orders in ((2, 3), (2, 4)):
        got = np_rolling_moments(shifted, 30, *orders)
        ref = _ref_moments(shifted.astype(np.longdouble), 30, orders)
        _assert_moments_close(got, tuple(e.astype(np.float64) for e in ref), orders, 30, rtol=1e-8)

    # Flash spike recovery: once the spike exits the window, m2/m3/m4 recover to <1e-12
    spiked = base.copy()
    spiked[300] = 1e12
    spiked[600] = -1e12
    m2, m3, m4 = np_rolling_moments(spiked, 30, 2, 3, 4)
    e2, e3, e4 = _ref_moments(spiked.astype(np.longdouble), 30, (2, 3, 4))
    after = np.isfinite(e2)
    after[:335] = False
    after[595:635] = False
    for g, e in ((m2, e2), (m3, e3), (m4, e4)):
        e64 = e.astype(np.float64)
        rel = float(np.max(np.abs(g[after] - e64[after]))) / float(np.max(np.abs(e64[after])))
        assert rel < 1e-12


@pytest.mark.parametrize("level", [0.0, 0.3, 1e6, -42.5])
def test_np_rolling_moments_flat_windows_are_zero(level: float) -> None:
    arr = np.full(150, level, dtype=np.float64)
    m2, m3, m4 = np_rolling_moments(arr, 30, 2, 3, 4)
    assert np.isnan(m2[:29]).all()
    np.testing.assert_array_equal(m2[29:], 0.0)
    np.testing.assert_array_equal(m3[29:], 0.0)
    np.testing.assert_array_equal(m4[29:], 0.0)


def test_np_rolling_moments_nan_and_infinity_windows() -> None:
    rng = np.random.default_rng(41)
    arr = 100.0 + np.cumsum(rng.standard_normal(400))
    arr[0] = np.nan
    arr[120:124] = np.nan
    arr[250] = np.inf
    arr[320] = -np.inf

    for orders in ((2, 3), (2, 4), (2, 5), (1, 2)):
        got = np_rolling_moments(arr, 20, *orders, min_periods=5)
        expected = _ref_moments(arr, 20, orders, min_periods=5)
        _assert_moments_close(got, expected, orders, 20, rtol=1e-9)


def test_skew_and_kurtosis_prefix_invariance_and_edge_cases() -> None:
    rng = np.random.default_rng(53)
    s = Series(100.0 + np.cumsum(rng.standard_normal(200)))
    full_sk = ta.skew(s, length=10)
    full_ku = ta.kurtosis(s, length=10)
    for k in (1, 9, 10, 11, 50, 150):
        np.testing.assert_array_equal(ta.skew(s.iloc[:k], length=10).to_numpy(), full_sk.iloc[:k].to_numpy())
        np.testing.assert_array_equal(ta.kurtosis(s.iloc[:k], length=10).to_numpy(), full_ku.iloc[:k].to_numpy())

    # Flat series reads 0.0 on defined bars and NaN before min window
    flat = Series(np.full(50, 0.3))
    np.testing.assert_array_equal(ta.skew(flat, length=10, min_periods=2).iloc[2:].to_numpy(), 0.0)
    assert ta.skew(flat, length=10, min_periods=2).iloc[:2].isna().all()
    np.testing.assert_array_equal(ta.kurtosis(flat, length=10, min_periods=3).iloc[3:].to_numpy(), 0.0)
    assert ta.kurtosis(flat, length=10, min_periods=3).iloc[:3].isna().all()
