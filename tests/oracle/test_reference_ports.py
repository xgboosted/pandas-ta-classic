"""Package output against the independent ports in tests/fixtures/reference_ports.py.

Each indicator here used to be regression-only (compared with snapshots of its
own output). Four of them were wrong against their cited definitions:
``kst`` was 100x too large, ``stc`` froze its first stochastic whenever MACD's
recent low was at or below 0, ``cksp()`` mixed the TradingView and book modes
by default, and ``ttm_trend`` included the current bar in its average (and
published -1 on warm-up bars).

``vidya`` (CMO over ``length``), ``ichimoku``, ``squeeze``, ``supertrend``
(direction), daily ``cpr`` and ``vwap`` were verified during the same review; their checks live here too.

``maxindex``, ``minindex`` and ``minmaxindex`` had no value test at all, and
their docstrings described the result as "how many bars back", which it is not.

Warm-up bars are skipped, where seed conventions differ between sources.
"""


import numpy as np
import pandas as pd
import pytest

import pandas_ta_classic as ta
from tests import contracts
from tests.fixtures import reference_ports as ref

WARMUP = 300


@pytest.fixture(scope="module")
def spy():
    return contracts.spy()


def _close(got, expected, atol):
    got, expected = np.asarray(got, float), np.asarray(expected, float)
    both = np.isfinite(got) & np.isfinite(expected)
    both[:WARMUP] = False
    assert both.sum() > 4000
    np.testing.assert_allclose(got[both], expected[both], rtol=0, atol=atol)


def test_kst(spy):
    got = ta.kst(spy.close)
    line, signal = ref.kst(spy.close.to_numpy(float))
    _close(got.iloc[:, 0], line, 1e-9)
    _close(got.iloc[:, 1], signal, 1e-9)


@pytest.mark.parametrize("params", [(12, 26, 9), (5, 20, 4)])
def test_vwmacd(spy, params):
    # The signal line was a VWMA of the line, which weighted the volume twice.
    fast, slow, signal = params
    got = ta.vwmacd(spy.close, spy.volume, fast=fast, slow=slow, signal=signal)
    expected = ref.vwmacd(spy.close.to_numpy(float), spy.volume.to_numpy(float), fast, slow, signal)
    for column, values in zip(("VWMACD", "VWMACDh", "VWMACDs"), expected, strict=True):
        line = got[f"{column}_{fast}_{slow}_{signal}"].to_numpy(float)
        np.testing.assert_array_equal(np.isnan(line), np.isnan(values))
        _close(line, values, 1e-7)


def test_smi(spy):
    got = ta.smi(spy.close)
    for col, expected in zip(range(3), ref.smi(spy.close.to_numpy(float))):
        _close(got.iloc[:, col], expected, 1e-12)


def test_stc(spy):
    _close(ta.stc(spy.close).iloc[:, 0], ref.stc(spy.close.to_numpy(float)), 1e-9)


def test_ebsw(spy):
    # The port read 360/length and sqrt(2)*180/bars as radians where ProRealCode
    # (and Ehlers) mean degrees, and started its recursion at bar `length` from a
    # previous close of 0.0, so its first value was 1/sqrt(3) on any data.
    _close(ta.ebsw(spy.close), ref.ebsw(spy.close.to_numpy(float)), 1e-12)


def test_qqe(spy):
    got = ta.qqe(spy.close)
    line, rsima = ref.qqe(spy.close.to_numpy(float))
    _close(got.iloc[:, 0], line, 1e-9)
    _close(got.filter(like="RSIMA").iloc[:, 0], rsima, 1e-9)


def test_squeeze_pro_flags(spy):
    got = ta.squeeze_pro(spy.high, spy.low, spy.close)
    # No flag before the bands exist (bar 20): it used to publish 0 there, like squeeze did.
    assert got.iloc[:20, 1:].isna().all().all()
    flags = ref.squeeze_pro_flags(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    for col, key in (("SQZPRO_ON_WIDE", "wide"), ("SQZPRO_ON_NORMAL", "normal"), ("SQZPRO_ON_NARROW", "narrow"), ("SQZPRO_OFF", "off")):
        _close(got[col], flags[key].astype(float), 0)


def test_ttm_trend(spy):
    got = ta.ttm_trend(spy.high, spy.low, spy.close).iloc[:, 0].to_numpy(float)
    expected = ref.ttm_trend(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    _close(got, expected, 0)


def test_pgo(spy):
    # The denominator used to be EMA(ATR(n), n), which smooths the true range twice.
    expected = ref.pgo(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    _close(ta.pgo(spy.high, spy.low, spy.close), expected, 1e-9)


def test_cksp_default_is_tradingview_mode(spy):
    got = ta.cksp(spy.high, spy.low, spy.close)
    assert list(got.columns) == ["CKSPl_10_1_9", "CKSPs_10_1_9"]
    long_stop, short_stop = ref.cksp(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    _close(got.iloc[:, 0], long_stop, 1e-9)
    _close(got.iloc[:, 1], short_stop, 1e-9)


def test_ichimoku_lines(spy):
    got = ta.ichimoku(spy.high, spy.low, spy.close)
    lines = ref.ichimoku_lines(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    for col in got.columns:
        _close(got[col], lines[col.split("_")[0]], 1e-9)


def test_squeeze_flags(spy):
    got = ta.squeeze(spy.high, spy.low, spy.close)
    assert got.iloc[:20, 1:].isna().all().all()  # no flag before the bands exist
    on, off = ref.squeeze_flags(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    _close(got["SQZ_ON"], on.astype(float), 0)
    _close(got["SQZ_OFF"], off.astype(float), 0)


def test_supertrend_direction(spy):
    got = ta.supertrend(spy.high, spy.low, spy.close).iloc[:, 1]
    _close(got, ref.supertrend_direction(*(spy[c].to_numpy(float) for c in ("high", "low", "close"))), 0)


def test_hilo(spy):
    # Between breakouts the line froze on its last value, and that value filled both the long and the short column.
    got = ta.hilo(spy.high, spy.low, spy.close)
    line, side = ref.gann_high_low(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    _close(got["HILO_13_21"], line, 1e-9)
    for column, held in (("HILOl_13_21", side == 1), ("HILOs_13_21", side == -1)):
        np.testing.assert_allclose(got[column], np.where(held, line, np.nan), rtol=0, atol=1e-9)


def test_pmax(spy):
    # The stops used to ratchet and flip on the close, as supertrend's do; PMax moves them by its moving average.
    got = ta.pmax(spy.high, spy.low, spy.close)
    _close(got, ref.pmax(*(spy[c].to_numpy(float) for c in ("high", "low", "close"))), 1e-9)


def test_decay(spy):
    # Each bar used to step down from the previous close; Tulip's decay steps down from its own previous value.
    _close(ta.decay(spy.close), ref.decay(spy.close.to_numpy(float)), 1e-9)


def test_pvr(spy):
    # A falling close ranked 3 on rising volume and 4 on falling volume; Macek ranks them 4 and 3.
    _close(ta.pvr(spy.close, spy.volume), ref.pvr(spy.close.to_numpy(float), spy.volume.to_numpy(float)), 0)


def test_cpr_daily_levels(spy):
    got = ta.cpr(spy.open, spy.high, spy.low, spy.close)
    levels = ref.cpr_daily(*(spy[c].to_numpy(float) for c in ("high", "low", "close")))
    for key, expected in levels.items():
        _close(got[f"CPR_{key}"], expected, 1e-9)


@pytest.mark.parametrize("anchor, key", [("D", lambda t: t.date()), ("W", lambda t: t.isocalendar()[:2]), ("M", lambda t: (t.year, t.month))])
def test_vwap_anchors(anchor, key):
    rng = np.random.default_rng(5)
    days = pd.bdate_range("2024-01-29", periods=30)
    index = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(minutes=5 * k) for d in days for k in range(78)])
    index = index.tz_localize("America/New_York")
    close = 100 + np.cumsum(rng.normal(0, 0.1, len(index)))
    high, low = close + rng.random(len(index)), close - rng.random(len(index))
    volume = rng.integers(0, 5000, len(index)).astype(float)  # includes zero-volume bars
    got = ta.vwap(*(pd.Series(x, index=index) for x in (high, low, close, volume)), anchor=anchor).to_numpy(float)
    expected = ref.vwap(high, low, close, volume, [key(t) for t in index])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    np.testing.assert_allclose(got, expected, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("name, pick", [("maxindex", max), ("minindex", min)])
def test_window_index(spy, name, pick):
    # SPY_D has 63 tied 30-bar maxima, so the oldest-wins rule is exercised too
    got = getattr(ta, name)(spy.close).to_numpy(float)
    np.testing.assert_array_equal(got, ref.window_position(spy.close.to_numpy(float), 30, pick))


def test_minmaxindex(spy):
    got = ta.minmaxindex(spy.close)
    close = spy.close.to_numpy(float)
    np.testing.assert_array_equal(got["MINIDX_30"].to_numpy(float), ref.window_position(close, 30, min))
    np.testing.assert_array_equal(got["MAXIDX_30"].to_numpy(float), ref.window_position(close, 30, max))


def test_vidya(spy):
    got = ta.vidya(spy.close).to_numpy(float)
    expected = ref.vidya(spy.close.to_numpy(float))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    _close(got, expected, 1e-9)


@pytest.mark.parametrize("drift", [2, 3])
def test_vidya_drift(spy, drift):
    # drift=2 published only the seed bar: the recursion started at bar length, before the first CMO.
    got = ta.vidya(spy.close, drift=drift).to_numpy(float)
    expected = ref.vidya(spy.close.to_numpy(float), drift=drift)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    _close(got, expected, 1e-9)
    assert np.isfinite(got).sum() == len(got) - (14 + drift - 2)


@pytest.mark.parametrize("length", [2, 14, 40])
def test_po(spy, length):
    # It was 100 * (close - linreg) / linreg, a percent distance from the regression line.
    got = ta.po(spy.high, spy.low, spy.close, length=length)
    expected = ref.projection_oscillator(*(spy[c].to_numpy(float) for c in ("high", "low", "close")), length)
    np.testing.assert_array_equal(got.isna(), np.isnan(expected))
    _close(got, expected, 1e-9)
    assert got.dropna().between(-1e-9, 100 + 1e-9).all()


def test_po_reads_zero_where_the_bands_meet(spy):
    # Bars without a range on a straight line: the projection leaves only its rounding between the bands.
    line = pd.Series(100.1 + 1.37 * np.arange(300), index=spy.index[:300])
    got = ta.po(line, line, line)
    assert got.notna().sum() == 300 - 13
    assert (got.dropna() == 0.0).all()


def test_vfi(spy):
    # The snapshot this replaces was 0.0 on every bar: the cutoff was coef * close.
    got = ta.vfi(spy.high, spy.low, spy.close, spy.volume).to_numpy(float)
    expected = ref.vfi(*(spy[c].to_numpy(float) for c in ("high", "low", "close", "volume")))
    np.testing.assert_array_equal(np.isnan(got), np.isnan(expected))
    _close(got, expected, 1e-9)
    assert np.count_nonzero(got[np.isfinite(got)]) > 4000
