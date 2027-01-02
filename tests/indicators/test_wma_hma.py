"""Targeted correctness and numerical-stability tests for WMA and HMA kernels."""

import numpy as np
import pytest
from pandas import Series

import pandas_ta_classic as ta


def _ref_wma(values: np.ndarray, length: int, asc: bool = True) -> np.ndarray:
    n = values.size
    out = np.full(n, np.nan, dtype=np.float64)
    if length > n:
        return out
    w = np.arange(1, length + 1, dtype=np.float64)
    if not asc:
        w = w[::-1]
    total = 0.5 * length * (length + 1)
    windows = np.lib.stride_tricks.sliding_window_view(values, length)
    with np.errstate(invalid="ignore"):
        out[length - 1 :] = np.einsum("ij,j->i", windows, w) / total
    return out


def _ref_hma(values: np.ndarray, length: int) -> np.ndarray:
    half_length = int(length / 2)
    sqrt_length = int(np.sqrt(length))
    wmaf = _ref_wma(values, half_length, asc=True)
    wmas = _ref_wma(values, length, asc=True)
    with np.errstate(invalid="ignore"):
        return _ref_wma(2.0 * wmaf - wmas, sqrt_length, asc=True)


@pytest.mark.parametrize("asc", [True, False])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 10, 50, 200])
def test_wma_matches_exact_window(length: int, asc: bool) -> None:
    rng = np.random.default_rng(7)
    s = Series(100.0 + np.cumsum(rng.standard_normal(600)))
    got = ta.wma(s, length=length, asc=asc).to_numpy()
    expected = _ref_wma(s.to_numpy(dtype=np.float64), length, asc=asc)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    mask = np.isfinite(expected)
    np.testing.assert_allclose(got[mask], expected[mask], rtol=1e-11, atol=0)


def test_wma_recovers_exact_precision_after_large_spike() -> None:
    rng = np.random.default_rng(11)
    arr = 100.0 + np.cumsum(rng.standard_normal(1200))
    arr[300] = 1e14
    arr[700] = -1e14
    for asc in (True, False):
        got = ta.wma(Series(arr), length=50, asc=asc).to_numpy()
        expected = _ref_wma(arr, 50, asc=asc)
        mask = np.isfinite(expected)
        np.testing.assert_allclose(got[mask], expected[mask], rtol=1e-11, atol=0)


@pytest.mark.parametrize("length", [2, 3, 4, 10, 20, 50, 200])
def test_hma_matches_three_stage_wma(length: int) -> None:
    rng = np.random.default_rng(19)
    s = Series(100.0 + np.cumsum(rng.standard_normal(600)))
    got = ta.hma(s, length=length).to_numpy()
    expected = _ref_hma(s.to_numpy(dtype=np.float64), length)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    mask = np.isfinite(expected)
    np.testing.assert_allclose(got[mask], expected[mask], rtol=1e-10, atol=0)


def test_hma_short_boundary_below_full_lookback_is_all_nan() -> None:
    # hma(length=10) has full lookback 10 + int(sqrt(10)) - 1 = 12;
    # 10 or 11 rows pass verify_series(close, 10) and must return all NaN.
    for n in (10, 11):
        s = Series(np.arange(1, n + 1, dtype=np.float64))
        got = ta.hma(s, length=10)
        assert got.name == "HMA_10"
        assert got.isna().all()
    s12 = Series(np.arange(1, 13, dtype=np.float64))
    got12 = ta.hma(s12, length=10)
    assert np.isfinite(got12.iloc[-1])


def test_wma_and_hma_handle_nan_and_infinity() -> None:
    rng = np.random.default_rng(23)
    arr = 100.0 + np.cumsum(rng.standard_normal(500))
    arr[0] = np.nan
    arr[120:123] = np.nan
    arr[250] = np.inf
    arr[350] = -np.inf
    s = Series(arr)

    for asc in (True, False):
        got_w = ta.wma(s, length=10, asc=asc).to_numpy()
        exp_w = _ref_wma(arr, 10, asc=asc)
        np.testing.assert_array_equal(np.isnan(got_w), np.isnan(exp_w))
        np.testing.assert_array_equal(np.isinf(got_w), np.isinf(exp_w))
        mask = np.isfinite(exp_w)
        np.testing.assert_allclose(got_w[mask], exp_w[mask], rtol=1e-11, atol=0)

    got_h = ta.hma(s, length=10).to_numpy()
    exp_h = _ref_hma(arr, 10)
    np.testing.assert_array_equal(np.isnan(got_h), np.isnan(exp_h))
    np.testing.assert_array_equal(np.isinf(got_h), np.isinf(exp_h))
    mask_h = np.isfinite(exp_h)
    np.testing.assert_allclose(got_h[mask_h], exp_h[mask_h], rtol=1e-10, atol=0)


def test_wma_and_hma_are_strictly_prefix_invariant() -> None:
    rng = np.random.default_rng(31)
    s = Series(100.0 + np.cumsum(rng.standard_normal(200)))
    full_w = ta.wma(s, length=10)
    full_h = ta.hma(s, length=10)
    for k in (1, 9, 10, 11, 12, 13, 50, 150):
        np.testing.assert_array_equal(ta.wma(s.iloc[:k], length=10).to_numpy(), full_w.iloc[:k].to_numpy())
        np.testing.assert_array_equal(ta.hma(s.iloc[:k], length=10).to_numpy(), full_h.iloc[:k].to_numpy())
