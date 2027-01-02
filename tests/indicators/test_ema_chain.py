"""Verification tests for Numba-accelerated EMA and EMA-chain indicators."""

import numpy as np
import pandas as pd
import pytest
from pandas import Series

import pandas_ta_classic as ta
from pandas_ta_classic.overlap.ema import _ema_chain


def _ref_ema_pandas(close: Series, length: int, *, adjust: bool, sma: bool) -> np.ndarray:
    s = close.copy()
    missing = s.isna()
    if sma:
        first_valid = s.first_valid_index()
        fv_pos = None if first_valid is None else s.index.get_loc(first_valid)
        if fv_pos is not None and fv_pos + length <= s.size:
            sma_nth = s.iloc[fv_pos : fv_pos + length].mean()
            s.iloc[: fv_pos + length - 1] = np.nan
            s.iloc[fv_pos + length - 1] = sma_nth
        elif fv_pos is not None:
            s.iloc[:] = np.nan
    out = s.ewm(span=length, adjust=adjust).mean().mask(missing)
    return out.to_numpy(dtype=np.float64, na_value=np.nan)


@pytest.mark.parametrize("length", [1, 2, 3, 10, 30])
@pytest.mark.parametrize("sma", [True, False])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("kind", ["clean", "leading_nan", "interior_gaps", "sma_window_nan", "all_nan"])
def test_ema_matches_pandas_ewm(length: int, sma: bool, adjust: bool, kind: str) -> None:
    rng = np.random.default_rng(17)
    arr = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 120))
    if kind == "leading_nan":
        arr[:7] = np.nan
    elif kind == "interior_gaps":
        arr[35] = np.nan
        arr[60:65] = np.nan
        arr[90] = np.nan
    elif kind == "sma_window_nan":
        arr[:3] = np.nan
        arr[5] = np.nan
    elif kind == "all_nan":
        arr[:] = np.nan

    s = Series(arr)
    got = ta.ema(s, length=length, sma=sma, adjust=adjust).to_numpy(dtype=np.float64)
    expected = _ref_ema_pandas(s, length, adjust=adjust, sma=sma)

    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    finite = np.isfinite(expected)
    if finite.any():
        np.testing.assert_allclose(got[finite], expected[finite], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("length", [1, 5, 10])
@pytest.mark.parametrize("sma", [True, False])
@pytest.mark.parametrize("adjust", [False, True])
@pytest.mark.parametrize("kind", ["clean", "leading_nan", "interior_nan", "multi_gap"])
def test_ema_chain_and_indicators_match_explicit_ema(length: int, sma: bool, adjust: bool, kind: str) -> None:
    rng = np.random.default_rng(29)
    arr = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 140))
    if kind == "leading_nan":
        arr[:4] = np.nan
    elif kind == "interior_nan":
        arr[50] = np.nan
    elif kind == "multi_gap":
        arr[30:33] = np.nan
        arr[85] = np.nan
        arr[110:114] = np.nan

    s = Series(arr)
    stages = _ema_chain(s, length=length, depth=6, adjust=adjust, sma=sma)
    assert len(stages) == 6

    feed = s
    offset = 0
    for stage in stages:
        assert stage.index.equals(s.index)
        full_expected = np.full(s.size, np.nan, dtype=np.float64)
        full_expected[offset:] = _ref_ema_pandas(feed, length, adjust=adjust, sma=sma)
        got = stage.to_numpy(dtype=np.float64)
        np.testing.assert_array_equal(np.isnan(got), np.isnan(full_expected))
        finite = np.isfinite(full_expected)
        if finite.any():
            np.testing.assert_allclose(got[finite], full_expected[finite], rtol=1e-11, atol=1e-11)
        valid = ~np.isnan(got)
        offset = int(valid.argmax())
        feed = stage.iloc[offset:]

    dema_got = ta.dema(s, length=length, adjust=adjust, sma=sma).to_numpy(dtype=np.float64)
    dema_exp = 2.0 * stages[0].to_numpy(dtype=np.float64) - stages[1].to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(dema_got), np.isnan(dema_exp))
    np.testing.assert_allclose(dema_got, dema_exp, rtol=1e-11, atol=1e-11, equal_nan=True)

    tema_got = ta.tema(s, length=length, adjust=adjust, sma=sma).to_numpy(dtype=np.float64)
    tema_exp = 3.0 * (stages[0] - stages[1]) + stages[2]
    np.testing.assert_array_equal(np.isnan(tema_got), np.isnan(tema_exp.to_numpy(dtype=np.float64)))
    np.testing.assert_allclose(tema_got, tema_exp.to_numpy(dtype=np.float64), rtol=1e-11, atol=1e-11, equal_nan=True)

    a = 0.7
    c1 = -(a * a**2)
    c2 = 3 * a**2 + 3 * a**3
    c3 = -6 * a**2 - 3 * a - 3 * a**3
    c4 = a**3 + 3 * a**2 + 3 * a + 1
    t3_got = ta.t3(s, length=length, a=a, adjust=adjust, sma=sma).to_numpy(dtype=np.float64)
    t3_exp = (c1 * stages[5] + c2 * stages[4] + c3 * stages[3] + c4 * stages[2]).to_numpy(dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(t3_got), np.isnan(t3_exp))
    np.testing.assert_allclose(t3_got, t3_exp, rtol=1e-11, atol=1e-11, equal_nan=True)


@pytest.mark.parametrize("indicator,depth", [(ta.dema, 2), (ta.tema, 3), (ta.t3, 6)])
@pytest.mark.parametrize("sma", [True, False])
def test_ema_chain_short_input_boundary(indicator, depth: int, sma: bool) -> None:
    length = 5
    if sma:
        lookback = depth * (length - 1)
        idx = pd.date_range("2024-01-01", periods=lookback + 3, freq="D")
        s_before = Series(np.linspace(100.0, 120.0, lookback), index=idx[:lookback])
        s_at = Series(np.linspace(100.0, 120.0, lookback + 1), index=idx[: lookback + 1])
        s_after = Series(np.linspace(100.0, 120.0, lookback + 3), index=idx)

        res_before = indicator(s_before, length=length, sma=True)
        assert res_before.index.equals(s_before.index)
        assert res_before.isna().all()

        res_at = indicator(s_at, length=length, sma=True)
        assert res_at.index.equals(s_at.index)
        assert res_at.notna().sum() == 1

        res_after = indicator(s_after, length=length, sma=True)
        assert res_after.index.equals(s_after.index)
        assert res_after.iloc[:-3].isna().all()
        assert res_after.iloc[-3:].notna().all()
    else:
        idx = pd.date_range("2024-01-01", periods=length + 2, freq="D")
        s_before = Series(np.linspace(100.0, 120.0, length - 1), index=idx[: length - 1])
        s_at = Series(np.linspace(100.0, 120.0, length), index=idx[:length])
        s_after = Series(np.linspace(100.0, 120.0, length + 2), index=idx)

        res_before = indicator(s_before, length=length, sma=False)
        assert res_before.index.equals(s_before.index)
        assert res_before.isna().all()

        res_at = indicator(s_at, length=length, sma=False)
        assert res_at.index.equals(s_at.index)
        assert res_at.notna().all()

        res_after = indicator(s_after, length=length, sma=False)
        assert res_after.index.equals(s_after.index)
        assert res_after.notna().all()


@pytest.mark.parametrize("fn", [ta.ema, ta.dema, ta.tema, ta.t3])
def test_ema_indicators_bit_exact_prefix_invariance(fn) -> None:
    rng = np.random.default_rng(41)
    arr = 100.0 + np.cumsum(rng.normal(0.0, 1.0, 160))
    base = Series(arr)
    gap = Series(arr.copy())
    gap.iloc[120] = np.nan
    trail = Series(arr.copy())
    trail.iloc[-1] = np.nan

    r_base = fn(base, length=8).to_numpy(dtype=np.float64)
    r_gap = fn(gap, length=8).to_numpy(dtype=np.float64)
    r_trail = fn(trail, length=8).to_numpy(dtype=np.float64)

    np.testing.assert_array_equal(r_base[:120], r_gap[:120])
    np.testing.assert_array_equal(r_base[:-1], r_trail[:-1])


def test_ema_chain_preserves_duplicate_and_nullable_index_and_values() -> None:
    idx = pd.to_datetime(
        [
            "2024-01-02",
            "2024-01-02",
            "2024-01-03",
            "2024-01-04",
            "2024-01-05",
            "2024-01-08",
            "2024-01-09",
            "2024-01-10",
        ]
    )
    s = Series([100.0, 102.0, 101.0, 105.0, 107.0, 110.0, 108.0, 112.0], index=idx, dtype="Float64")
    s.iloc[0] = pd.NA

    for res, expected_nans in (
        (ta.ema(s, length=2), 2),
        (ta.dema(s, length=2), 3),
        (ta.tema(s, length=2), 4),
        (ta.t3(s, length=2), 7),
    ):
        assert res.index.equals(idx)
        assert res.iloc[:expected_nans].isna().all()
        assert res.iloc[expected_nans:].notna().all()
