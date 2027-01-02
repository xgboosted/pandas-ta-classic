
import numpy as np
import pandas as pd
import pytest
from pandas import DataFrame, Series

import pandas_ta_classic as pandas_ta
from pandas_ta_classic.utils._cpr import get_previous_period_ohlcv
from tests.assertions import assert_all_nan, assert_logs
from tests.config import get_sample_data
from tests.contracts import spy as _spy


class TestTrend:
    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()
        cls.data.columns = cls.data.columns.str.lower()
        cls.open = cls.data["open"]
        cls.high = cls.data["high"]
        cls.low = cls.data["low"]
        cls.close = cls.data["close"]
        if "volume" in cls.data.columns:
            cls.volume = cls.data["volume"]

    @classmethod
    def teardown_class(cls):
        del cls.open
        del cls.high
        del cls.low
        del cls.close
        if hasattr(cls, "volume"):
            del cls.volume
        del cls.data

    def setup_method(self):
        pass

    def teardown_method(self):
        pass

    def test_cpr_virgin_detection(self):
        result = pandas_ta.cpr(self.open, self.high, self.low, self.close, virgin_cpr=True, virgin_lookforward=5)
        virgin_values = result["CPR_VIRGIN"].dropna()
        if len(virgin_values) > 0:
            assert (virgin_values.dtype == bool)

    def test_cpr_invalid_method(self):
        # An unknown choice used to fall back to the default silently.
        with pytest.raises(ValueError, match=r"cpr\(\) method must be one of"):
            pandas_ta.cpr(self.open, self.high, self.low, self.close, method="invalid_method")

    def test_cpr_invalid_timeframe(self):
        # An unknown choice used to fall back to the default silently.
        with pytest.raises(ValueError, match=r"cpr\(\) timeframe must be one of"):
            pandas_ta.cpr(self.open, self.high, self.low, self.close, timeframe="invalid_timeframe")

    def test_cpr_invalid_levels(self):
        # An unknown choice used to fall back to the default silently.
        with pytest.raises(ValueError, match=r"cpr\(\) levels must be one of"):
            pandas_ta.cpr(self.open, self.high, self.low, self.close, levels="invalid_levels")

    def test_cpr_empty_series(self, caplog):
        empty_series = Series(dtype=float)
        with assert_logs(caplog, "pandas_ta_classic.utils._core", "WARNING") as cm:
            result = pandas_ta.cpr(empty_series, empty_series, empty_series, empty_series)
        assert len(cm) >= 1
        assert any("Series has 0 rows" in message for message in cm), f"Expected empty-series validation warning in logs: {cm}"
        assert_all_nan(result)

    def test_cpr_with_nans(self):
        open_with_nan = self.open.copy()
        open_with_nan.iloc[0:5] = np.nan
        result = pandas_ta.cpr(open_with_nan, self.high, self.low, self.close)
        assert isinstance(result, DataFrame)
        assert "CPR_TC" in result.columns

    def test_increasing_decreasing_percent(self):
        # percent sets the move the close must make over the period, with or without strict
        close = Series([100.0, 101.0, 107.0, 104.0, 106.0, 97.0])
        for strict in (False, True):
            inc = pandas_ta.increasing(close, percent=5, strict=strict)
            dec = pandas_ta.decreasing(close, percent=5, strict=strict)
            np.testing.assert_array_equal(inc.to_numpy(), [np.nan, 0, 1, 0, 0, 0])
            np.testing.assert_array_equal(dec.to_numpy(), [np.nan, 0, 0, 0, 0, 1])
        inc = pandas_ta.increasing(close, length=2, percent=5)
        np.testing.assert_array_equal(inc.to_numpy(), [np.nan, np.nan, 1, 0, 0, 0])

        prior = self.close.shift(5)
        expected = (self.close > 1.02 * prior).astype(float).where(prior.notna())
        pd.testing.assert_series_equal(pandas_ta.increasing(self.close, length=5, percent=2), expected, check_names=False)
        expected = (self.close < 0.98 * prior).astype(float).where(prior.notna())
        pd.testing.assert_series_equal(pandas_ta.decreasing(self.close, length=5, percent=2), expected, check_names=False)

    def test_increasing_decreasing_strict_window(self):
        # strict checks every one-bar step in the window, whatever the drift
        close = self.close.to_numpy()[:500]
        for length, drift in ((1, 1), (5, 1), (5, 2), (5, 3), (2, 4)):
            for func, sign in ((pandas_ta.increasing, 1), (pandas_ta.decreasing, -1)):
                expected = np.full(close.size, np.nan)
                for i in range(max(length - 1, drift), close.size):
                    steps = sign * np.diff(close[i - length + 1 : i + 1])
                    expected[i] = (steps > 0).all() and sign * (close[i] - close[i - drift]) > 0
                result = func(Series(close), length=length, strict=True, drift=drift)
                np.testing.assert_array_equal(result.to_numpy(), expected)

    def test_long_run(self):
        with pytest.raises(ValueError, match=r"^long_run\(\) requires 'fast', got None$"):
            pandas_ta.long_run(None, self.open)
        with pytest.raises(ValueError, match=r"^long_run\(\) requires 'slow', got None$"):
            pandas_ta.long_run(self.close, None)

    def test_psar_rejects_talib(self):
        """TA-Lib's SAR returns the stop alone: psar(talib=True) built PSARaf as NaN on
        every bar and PSARr as 0.0, which hid 521 reversals on SPY_D. The native stop
        equals SAR bar for bar, so psar has no talib parameter, and passing one raises."""
        for value in (True, False):
            with pytest.raises(TypeError, match="talib"):
                pandas_ta.psar(self.high, self.low, self.close, talib=value)

    def test_psar_af_is_the_step_and_af0_the_start(self):
        # af was never read: psar(af0=0.02, af=0.05) equalled psar(af0=0.02). af is
        # now the step and af0 the start value, so each changes the stop on its own.
        base = pandas_ta.psar(self.high, self.low, self.close)
        stepped = pandas_ta.psar(self.high, self.low, self.close, af=0.05)
        started = pandas_ta.psar(self.high, self.low, self.close, af0=0.05)
        assert stepped.columns[0] == "PSARl_0.02_0.2_af0.05"
        assert started.columns[0] == "PSARl_0.05_0.2"
        assert not np.allclose(
            base["PSARl_0.02_0.2"].to_numpy(float),
            stepped["PSARl_0.02_0.2_af0.05"].to_numpy(float),
            equal_nan=True,
        )
        assert not np.allclose(
            base["PSARl_0.02_0.2"].to_numpy(float),
            started["PSARl_0.05_0.2"].to_numpy(float),
            equal_nan=True,
        )

    def test_short_run(self):
        with pytest.raises(ValueError, match=r"^short_run\(\) requires 'fast', got None$"):
            pandas_ta.short_run(None, self.open)
        with pytest.raises(ValueError, match=r"^short_run\(\) requires 'slow', got None$"):
            pandas_ta.short_run(self.close, None)

    def test_ttm_trend_missing_close_is_nan(self):
        # `close > avg` is False for a NaN close, which used to read as a -1
        # downtrend on the missing bar between two uptrend bars.
        high = Series(np.arange(20) + 2.0)
        low = Series(np.arange(20) * 1.0)
        close = Series(np.arange(20) + 1.0)
        close[12] = np.nan
        result = pandas_ta.ttm_trend(high, low, close)["TTM_TRND_6"]
        assert result.iloc[6:12].eq(1).all() and result.iloc[13:].eq(1).all()
        assert np.isnan(result.iloc[12])

    def test_tsignals(self):
        with pytest.raises(ValueError, match=r"^tsignals\(\) requires 'trend', got None$"):
            pandas_ta.tsignals(None)

    def test_xsignals(self):
        with pytest.raises(ValueError, match=r"^xsignals\(\) requires 'signal', got None$"):
            pandas_ta.xsignals(None, 70, 30)

    def test_tsignals_gap_in_the_trend_makes_no_trade(self):
        # The gap read as "no trend": an exit at bar 3 and a re-entry at bar 4.
        result = pandas_ta.tsignals(Series([0, 1, 1, np.nan, 1, 0.0]))
        assert result["TS_Trends"].tolist() == [0, 1, 1, 1, 1, 0]
        assert result["TS_Trades"].tolist() == [0, 1, 0, 0, 0, -1]

    def test_xsignals_crossing_on_a_gap_is_kept(self):
        # The up-cross through 20 fell on the missing bar, so the whole trade
        # (entry at bar 2, exit at bar 5) was lost and bars 3-4 read no trend.
        signal = Series([10, 15, np.nan, 30, 25, 15, 10.0])
        result = pandas_ta.xsignals(signal, 20, 20)
        assert result["TS_Trends"].tolist() == [0, 0, 0, 1, 1, 0, 0]
        assert result["TS_Entries"].tolist() == [0, 0, 0, 1, 0, 0, 0]
        assert result["TS_Exits"].tolist() == [0, 0, 0, 0, 0, 1, 0]


# ---------------------------------------------------------------------------
# edecay is multiplicative decay floored at close (not additive)
# ---------------------------------------------------------------------------


class TestEdecayFormula:
    """edecay is Tulip's edecay: result[i] = max(close[i], prev * (1 - 1/n))."""

    def test_edecay_decays_after_spike(self):
        """After a spike, edecay must decay exponentially, not stay flat."""
        length = 5
        # Flat series then a spike: value should decay after the spike
        close = pd.Series([100.0] * 10 + [200.0] + [100.0] * 10)
        result = pandas_ta.edecay(close, length=length)
        assert result is not None

        # Indices 11-13: decay path still > 100 floor (floor takes over at ~14)
        post_spike = result.iloc[11:14].values
        assert (post_spike > 100.0).all(), "edecay must stay above floor (close) right after spike"
        assert (post_spike < 200.0).all(), "edecay must decay below spike peak"

    def test_edecay_decay_rate_matches_formula(self):
        """Decay rate must match 1 - 1/length when close is below decay path."""
        length = 5
        factor = 1 - 1 / length
        # Spike then flat low floor — ensures decay path dominates
        close_vals = [10.0] * 5 + [1000.0] + [10.0] * 20
        close = pd.Series(close_vals)
        result = pandas_ta.edecay(close, length=length)

        # Two consecutive decaying bars: ratio must equal factor
        i = 6  # first bar after spike where decay path > close
        j = 7
        # Assert preconditions explicitly so a broken edecay can't silently pass
        assert result.iloc[i] > 10.0, f"Precondition failed: result[{i}]={result.iloc[i]:.4f} must be > 10.0 " "(decay path not yet floored at close)"
        assert result.iloc[j] > 10.0, f"Precondition failed: result[{j}]={result.iloc[j]:.4f} must be > 10.0 " "(decay path not yet floored at close)"
        ratio = result.iloc[j] / result.iloc[i]
        assert round(abs(ratio - factor), 6) == 0, f"edecay ratio {ratio:.6f} must equal 1 - 1/{length}={factor:.6f}"

    def test_edecay_matches_tulip(self):
        """Tulip's edecay.c scales the previous value by 1 - 1/period; it used to be exp(-1/period).

        The frozen tulipy comparison cannot see the factor: SPY_D never falls by the 20%
        in one bar that it takes for edecay(length=5) to leave the close.
        """
        close = pd.Series([10.0] * 5 + [1000.0] + [10.0] * 20)
        expected = [10.0] * 5 + [1000.0 * 0.8**k for k in range(21)]
        np.testing.assert_allclose(pandas_ta.edecay(close, length=5).to_numpy(), expected, rtol=1e-12)

    def test_edecay_carries_across_a_missing_bar(self):
        """A missing bar reads NaN and the decay goes on from the value before it; it used to restart from the close."""
        signal = pd.Series([1.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
        expected = [1.0, np.nan, 0.8, 0.64, 0.512, 0.4096, 0.32768]
        np.testing.assert_allclose(pandas_ta.edecay(signal, length=5).to_numpy(), expected, rtol=1e-12)

    def test_edecay_never_below_close(self):
        """edecay result must always be >= close (floored at close)."""
        close = pd.Series([50.0 + i % 20 for i in range(50)], dtype=float)
        result = pandas_ta.edecay(close, length=5)
        mask = result.notna()
        assert (result[mask].values >= close[mask].values - 1e-9).all(), "edecay must never fall below close (floor at close)"


# ---------------------------------------------------------------------------
# decay steps down from its own previous value, as Tulip's decay
# ---------------------------------------------------------------------------


class TestDecayFormula:
    """decay is Tulip's decay: result[i] = max(close[i], result[i-1] - 1/n, 0)."""

    def test_decay_matches_tulip_example(self):
        """The period-5 example table on tulipindicators.org/decay; it used to step from the previous close (82.95 on bar 6)."""
        close = pd.Series([81.59, 81.06, 82.87, 83.00, 83.61, 83.15, 82.84, 83.99, 84.55, 84.36, 85.53, 86.54, 86.89, 87.77, 87.29])
        expected = [81.59, 81.39, 82.87, 83.00, 83.61, 83.41, 83.21, 83.99, 84.55, 84.36, 85.53, 86.54, 86.89, 87.77, 87.57]
        np.testing.assert_allclose(pandas_ta.decay(close, length=5).to_numpy(), expected, rtol=0, atol=1e-9)

    def test_decay_carries_a_signal_for_length_bars(self):
        """A one-bar signal fades by 1/length per bar; it used to drop to 0 on the second bar."""
        signal = pd.Series([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        expected = [0.0, 0.0, 0.0, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0]
        np.testing.assert_allclose(pandas_ta.decay(signal, length=5).to_numpy(), expected, rtol=0, atol=1e-12)

    @pytest.mark.parametrize("removed", ["mode", "kind"])
    def test_decay_has_no_exponential_mode(self, removed):
        """The exponential mode stepped down from the previous close, so a signal was gone after one bar; edecay is the exponential decay."""
        with pytest.raises(TypeError, match=rf"decay\(\) got an unexpected keyword argument '{removed}'"):
            pandas_ta.decay(pd.Series([1.0] * 10), **{removed: "exp"})

    def test_decay_carries_across_a_missing_bar(self):
        signal = pd.Series([1.0, np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])
        expected = [1.0, np.nan, 0.8, 0.6, 0.4, 0.2, 0.0]
        np.testing.assert_allclose(pandas_ta.decay(signal, length=5).to_numpy(), expected, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# psar — an invalid optional close raises TypeError instead of crashing
# ---------------------------------------------------------------------------


class TestPsarCloseValidation:
    """psar() rejects an invalid optional close with TypeError, not AttributeError."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.high = cls.df["high"]
        cls.low = cls.df["low"]

    def test_invalid_close_list_raises(self):
        """A plain list as close is rejected by verify_series (issue #145)."""
        bad_close = list(self.high.values)
        with pytest.raises(TypeError, match=r"psar\(\) expected a pandas Series but got list"):
            pandas_ta.psar(high=self.high, low=self.low, close=bad_close)

    def test_valid_call_without_close_returns_dataframe(self):
        """Normal call without close returns a DataFrame."""
        result = pandas_ta.psar(high=self.high, low=self.low)
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# cpr previous-period levels: every bar reads the last completed calendar
# period before its own (weekly and monthly were two periods stale, then read
# their own period on its last day; intraday was NaN every Monday).
# Found by the 2026-09-24 review; the expected values come from a loop
# reference, TA-Lib or a hand decision table, never from this package.
# ---------------------------------------------------------------------------


def _ramp(index: pd.DatetimeIndex) -> pd.DataFrame:
    c = np.arange(len(index), dtype=float)
    return pd.DataFrame({"open": c, "high": c + 0.5, "low": c - 0.5, "close": c, "volume": 1.0}, index=index)


def _previous_period_reference(df: pd.DataFrame, keys: list) -> np.ndarray:
    """Loop reference: first/max/min/last/sum of the previous observed period."""
    order = list(dict.fromkeys(keys))
    rows = {k: df[[x == k for x in keys]] for k in order}
    out = []
    for k in keys:
        j = order.index(k)
        if j == 0:
            out.append([np.nan] * 5)
            continue
        p = rows[order[j - 1]]
        out.append([p.open.iloc[0], p.high.max(), p.low.min(), p.close.iloc[-1], p.volume.sum()])
    return np.array(out)


_BDAYS = pd.bdate_range("2024-01-01", "2024-06-28")
_SESSIONS = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(minutes=5 * k) for d in pd.bdate_range("2024-03-04", periods=12) for k in range(78)])
_WEEK = lambda t: t.isocalendar()[:2]
_MONTH = lambda t: (t.year, t.month)
_DAY = lambda t: t.date()


@pytest.mark.parametrize(
    "index, timeframe, key",
    [
        pytest.param(_BDAYS, "weekly", _WEEK, id="weekly-weekday-bars"),
        pytest.param(pd.date_range("2024-01-01", "2024-06-30", freq="D"), "weekly", _WEEK, id="weekly-7-day-bars"),
        pytest.param(pd.date_range("2024-01-01", "2024-03-31 23:00", freq="h"), "weekly", _WEEK, id="weekly-hourly-24-7"),
        pytest.param(_BDAYS.drop(pd.bdate_range("2024-03-25", "2024-03-29")), "weekly", _WEEK, id="weekly-missing-week"),
        pytest.param(_BDAYS, "monthly", _MONTH, id="monthly-weekday-bars"),
        pytest.param(pd.date_range("2024-01-01", "2024-03-31 23:00", freq="h"), "monthly", _MONTH, id="monthly-hourly-24-7"),
        pytest.param(_SESSIONS, "intraday", _DAY, id="intraday-incl-mondays"),
        pytest.param(_SESSIONS.tz_localize("America/New_York"), "intraday", _DAY, id="intraday-tz-aware"),
    ],
)
def test_cpr_previous_period_is_last_completed_period(index, timeframe, key):
    df = _ramp(index)
    got = get_previous_period_ohlcv(df, timeframe)[["prev_open", "prev_high", "prev_low", "prev_close", "prev_volume"]].to_numpy(float)
    expected = _previous_period_reference(df, [key(t) for t in df.index])
    np.testing.assert_allclose(got, expected, equal_nan=True)


def test_cpr_weekly_pivot_on_spy():
    d = _spy().iloc[-400:]
    week = d.index.to_period("W-SUN")
    prev = d.groupby(week).agg(high=("high", "max"), low=("low", "min"), close=("close", "last")).shift(1).reindex(week).set_axis(d.index)
    expected = (prev.high + prev.low + prev.close) / 3
    got = pandas_ta.cpr(d.open, d.high, d.low, d.close, timeframe="weekly")["CPR_PIVOT"]
    pd.testing.assert_series_equal(got, expected, check_names=False)


@pytest.mark.parametrize("method", ["classic", "camarilla", "fibonacci", "woodie"])
def test_cpr_top_is_the_upper_line(method):
    # A close below the middle of the bar puts the mirrored line under the midpoint
    d = _spy().iloc[-400:]
    got = pandas_ta.cpr(d.open, d.high, d.low, d.close, method=method, virgin_cpr=True, virgin_lookforward=1).iloc[1:]
    middle = ((d.high + d.low) / 2).shift(1).iloc[1:]
    assert (got.CPR_TC == middle).any() and (got.CPR_BC == middle).any()
    assert (got.CPR_TC >= got.CPR_BC).all()
    assert (got.CPR_WIDTH >= 0).all()
    close, high, low = (d[c].iloc[1:] for c in ("close", "high", "low"))
    inside = (close <= got.CPR_TC) & (close >= got.CPR_BC)
    np.testing.assert_array_equal(got.CPR_POSITION == 0, inside)
    touched_next = (high.shift(-1) >= got.CPR_BC) & (low.shift(-1) <= got.CPR_TC)
    np.testing.assert_array_equal(got.CPR_VIRGIN.iloc[:-1], ~touched_next.iloc[:-1])


def test_cpr_width_class_of_mirrored_bars():
    # The same range mirrored at 10: a close near the low is as wide as one near the high
    for close in (8.6, 11.4):
        bars = [Series([x, 10.0]) for x in (10.0, 12.0, 8.0, close)]
        got = pandas_ta.cpr(*bars).iloc[-1]
        assert got.CPR_WIDTH == pytest.approx(2 * abs(close - 10) / 3)
        assert got.CPR_WIDTH_CLASS == 1.0


# ---------------------------------------------------------------------------
# cpr interval removal: interval= was accepted and never read; passing it
# raises TypeError instead of being swallowed by **kwargs.
# ---------------------------------------------------------------------------


def test_cpr_interval_is_rejected():
    d = _spy().iloc[-200:]
    with pytest.raises(TypeError, match="interval"):
        pandas_ta.cpr(d.open, d.high, d.low, d.close, timeframe="weekly", interval="1d")
    with pytest.raises(TypeError, match="interval"):
        d.copy().ta.cpr(timeframe="weekly", interval="1d")


class TestChoptr:
    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()

    def test_a_window_without_any_true_range_reads_100(self):
        flat = pd.Series(100.0, index=range(30))
        assert (pandas_ta.choptr(flat, flat, flat).dropna() == 100.0).all()

    def test_stays_within_0_and_100(self):
        d = self.data
        valid = pandas_ta.choptr(d.high, d.low, d.close).dropna()
        assert not valid.empty
        assert valid.between(0, 100).all()
