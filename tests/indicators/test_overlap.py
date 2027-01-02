import inspect
import math
import warnings

import numpy as np
import pandas as pd
import pytest
from pandas import Series

import pandas_ta_classic as pandas_ta
from pandas_ta_classic.overlap.ma import _MA_DISPATCH
from pandas_ta_classic.utils._core import Bound, declared_params
from tests.config import get_sample_data


class TestOverlap:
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

    def test_hilo_follows_the_side_of_the_last_breakout(self):
        """Bars 3, 4 and 6 break neither average of the bar before: the side holds and the line moves with its average."""
        high = Series([11.0, 12, 15, 14, 14, 12, 13])
        low = Series([9.0, 10, 13, 12, 12, 10, 11])
        close = Series([10.0, 11, 14, 13, 13, 11, 12])
        nan = math.nan
        result = pandas_ta.hilo(high, low, close, high_length=2, low_length=2)
        np.testing.assert_array_equal(result["HILO_2_2"], [nan, nan, 11.5, 12.5, 12, 13, 12.5])
        np.testing.assert_array_equal(result["HILOl_2_2"], [nan, nan, 11.5, 12.5, 12, nan, nan])
        np.testing.assert_array_equal(result["HILOs_2_2"], [nan, nan, nan, nan, nan, 13, 12.5])

    def test_ichimoku_append_span(self):
        kijun = 26
        result = pandas_ta.ichimoku(self.high, self.low, self.close, append_span=True)
        # Length = visible rows (len close) + future-dated span rows (kijun).
        assert len(result) == len(self.close) + kijun
        # Span rows: only ISA/ISB populated; ITS/IKS/ICS are NaN.
        span_rows = result.iloc[-kijun:]
        assert span_rows[["ITS_9", "IKS_26", "ICS_26"]].isna().all().all()
        assert span_rows["ISA_9"].notna().any()

    def test_ichimoku_as_dataframe_removed(self):
        # The (visible, span) tuple and its selector were removed in 0.9.0;
        # **kwargs would otherwise swallow the old keyword silently.
        for value in (True, False):
            with pytest.raises(TypeError, match="no longer accepts 'as_dataframe'"):
                pandas_ta.ichimoku(self.high, self.low, self.close, as_dataframe=value)

    def test_ma(self):
        result = pandas_ta.ma()
        assert isinstance(result, list)
        assert len(result) > 0

        result = pandas_ta.ma("ema", self.close)
        assert isinstance(result, Series)
        assert result.name == "EMA_10"

        result = pandas_ta.ma("fwma", self.close, length=15)
        assert isinstance(result, Series)
        assert result.name == "FWMA_15"

    def _mavp_periods(self):
        """A per-bar window schedule; mavp has no default for this."""
        cycle = [5, 10, 20]
        values = [cycle[i % len(cycle)] for i in range(len(self.close))]
        return Series(values, index=self.close.index, dtype=float)

    def test_mavp_requires_periods(self):
        """`periods` has no causal default, so it is a required argument."""
        with pytest.raises(TypeError):
            pandas_ta.mavp(self.close)

    def test_mavp_accessor_without_periods_raises(self):
        """The accessor fills missing required args with None; that must not pass silently."""
        with pytest.raises(ValueError):
            self.data.ta.mavp()

    @pytest.mark.parametrize("talib", [False, True])
    @pytest.mark.parametrize("periods", [{"minperiod": 31}, {"minperiod": 5, "maxperiod": 4}])
    def test_mavp_rejects_minperiod_above_maxperiod(self, periods, talib):
        """minperiod=31 was not checked against the default maxperiod of 30 and returned a 30-bar SMA."""
        with pytest.raises(ValueError, match=r"mavp\(\) needs minperiod <= maxperiod, got minperiod="):
            pandas_ta.mavp(self.close, periods=self._mavp_periods(), talib=talib, **periods)

    def test_mavp_with_equal_periods_is_an_sma(self):
        """TA-Lib accepts minperiod == maxperiod; given explicitly, it used to raise."""
        result = pandas_ta.mavp(self.close, periods=self._mavp_periods(), minperiod=10, maxperiod=10)
        np.testing.assert_allclose(result, pandas_ta.sma(self.close, length=10), rtol=1e-12)

    def test_mavp_unsupported_mamode_raises(self):
        # the native path computes only an SMA; it used to do so for any mamode
        with pytest.raises(ValueError, match=r"mavp\(\) mamode=1 needs TA-Lib"):
            pandas_ta.mavp(self.close, periods=self._mavp_periods(), mamode=1, talib=False)

    def test_weighted_ma_asc(self, subtests):
        """asc=False was forced back to True, so it returned the ascending result."""
        from pandas_ta_classic.utils import fibonacci

        close = self.close.iloc[:200]
        arr = close.to_numpy(dtype=float)
        windows = np.lib.stride_tricks.sliding_window_view(arr, 10)

        def expected(w):
            out = np.full(arr.size, np.nan)
            out[9:] = windows @ w
            return out

        desc = np.arange(10, 0, -1) / 55.0
        np.testing.assert_allclose(pandas_ta.wma(close, 10, asc=False).to_numpy(), expected(desc), rtol=1e-12)
        np.testing.assert_allclose(pandas_ta.wma(close, 10, asc=False, talib=True).to_numpy(), expected(desc), rtol=1e-12)
        fibs = fibonacci(n=10, weighted=True)[::-1]
        np.testing.assert_allclose(pandas_ta.fwma(close, 10, asc=False).to_numpy(), expected(fibs), rtol=1e-12)
        for name in ("wma", "fwma"):
            with subtests.test(name=name):
                fn = getattr(pandas_ta, name)
                assert not fn(close, 10, asc=False).equals(fn(close, 10))
        for name in ("pwma", "swma"):  # symmetric weights: asc was removed; strategy() hands it only to wma and fwma
            with subtests.test(name=name):
                fn = getattr(pandas_ta, name)
                assert "asc" not in inspect.signature(fn).parameters
                with pytest.raises(TypeError, match=rf"^{name}\(\) got an unexpected keyword argument 'asc'$"):
                    fn(close, 10, asc=False)


# ---------------------------------------------------------------------------
# linreg degrees default = True
# ---------------------------------------------------------------------------


class TestLinregDegreesDefault:
    """linreg degrees kwarg defaults to True: angle=True returns degrees."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.close = cls.df["close"]

    @classmethod
    def teardown_class(cls):
        del cls.df
        del cls.close

    def test_angle_default_returns_degrees(self):
        """linreg(angle=True) without degrees kwarg must return degree values.

        For SPY_D.csv the maximum absolute angle clearly exceeds pi/2 (1.57)
        when expressed in degrees — which is impossible if the values were
        radians (radians are bounded by ±pi/2 for slope angles).
        """
        length = 14
        result = pandas_ta.linreg(self.close, length=length, angle=True, talib=False)
        assert result is not None
        vals = result.dropna()
        assert len(vals) > 0

        max_abs = float(vals.abs().max())
        assert max_abs > math.pi / 2, f"linreg(angle=True) max|value|={max_abs:.4f} must exceed " "pi/2 ({:.4f}), confirming values are in degrees".format(math.pi / 2)

    def test_explicit_degrees_false_returns_radians(self):
        """linreg(angle=True, degrees=False) must return radian values in (-pi/2, pi/2)."""
        length = 14
        result = pandas_ta.linreg(self.close, length=length, angle=True, degrees=False, talib=False)
        assert result is not None
        vals = result.dropna()
        assert len(vals) > 0

        assert (vals.abs() <= (math.pi / 2 + 1e-9)).all(), "linreg(angle=True, degrees=False) must return radians in (-pi/2, pi/2)"

    def test_degrees_and_radians_produce_different_values(self):
        """degrees=True and degrees=False must produce numerically different results."""
        length = 14
        deg = pandas_ta.linreg(self.close, length=length, angle=True, degrees=True, talib=False)
        rad = pandas_ta.linreg(self.close, length=length, angle=True, degrees=False, talib=False)
        mask = deg.notna() & rad.notna()
        diff = (deg[mask] - rad[mask]).abs()
        assert (diff.max() > 1e-6), "degrees=True and degrees=False must produce different angle values"


# ---------------------------------------------------------------------------
# hl2 / hlc3 None guard on invalid series input
# ---------------------------------------------------------------------------


class TestHl2Hlc3MissingInput:
    """hl2 and hlc3 raise on a missing series, naming it (they returned None)."""

    def test_hl2_raises_on_none_high(self):
        with pytest.raises(ValueError, match=r"^hl2\(\) requires 'high', got None$"):
            pandas_ta.hl2(None, pd.Series([1.0, 2.0], dtype=float))

    def test_hlc3_raises_on_none_high(self):
        v = pd.Series([1.0, 2.0], dtype=float)
        with pytest.raises(ValueError, match=r"^hlc3\(\) requires 'high', got None$"):
            pandas_ta.hlc3(None, v, v, talib=False)

    def test_hl2_valid_input_returns_series(self):
        """hl2 with valid inputs must return the midpoint Series."""
        h = pd.Series([10.0, 11.0, 12.0])
        low = pd.Series([8.0, 9.0, 10.0])
        result = pandas_ta.hl2(h, low)
        assert isinstance(result, pd.Series)
        np.testing.assert_allclose(result.values, [9.0, 10.0, 11.0], rtol=1e-9)

    def test_hlc3_valid_input_returns_series(self):
        """hlc3 with valid inputs must return the typical-price Series."""
        h = pd.Series([12.0, 13.0])
        low = pd.Series([8.0, 9.0])
        c = pd.Series([10.0, 11.0])
        result = pandas_ta.hlc3(h, low, c, talib=False)
        assert isinstance(result, pd.Series)
        np.testing.assert_allclose(result.values, [10.0, 11.0], rtol=1e-9)


# ---------------------------------------------------------------------------
# talib=False propagated to sub-indicator calls
# dema, tema, t3, trima, cci, natr
# ---------------------------------------------------------------------------


class TestTalibFalsePropagation:
    """talib=False is now forwarded to all sub-indicator calls.

    Each indicator is tested with talib=False to confirm:
    1. It returns a valid Series/DataFrame (no crash).
    2. The result is numerically consistent with direct pure-Python sub-calls.
    """

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.close = cls.df["close"]
        cls.high = cls.df["high"]
        cls.low = cls.df["low"]

    def test_dema_talib_false_returns_series(self):
        """dema(talib=False) returns a Series."""
        result = pandas_ta.dema(self.close, talib=False)
        assert isinstance(result, pd.Series)

    def test_dema_talib_false_matches_manual_calculation(self):
        """dema(talib=False) == 2*ema(talib=False) - ema(ema(talib=False)).

        EMA2 must be seeded from the first valid bar of EMA1 (leading NaN
        stripped) to match TA-Lib's lookback of 2*(length-1).
        """
        from pandas_ta_classic.overlap.ema import ema

        length = 10
        ema1 = ema(close=self.close, length=length, talib=False)
        ema2 = ema(close=ema1.loc[ema1.first_valid_index() :], length=length, talib=False)
        expected = 2 * ema1 - ema2
        result = pandas_ta.dema(self.close, length=length, talib=False)
        # drop leading NaNs then compare
        mask = expected.notna() & result.notna()
        np.testing.assert_allclose(result[mask].values, expected[mask].values, rtol=1e-10)

    def test_tema_talib_false_returns_series(self):
        """tema(talib=False) returns a Series."""
        result = pandas_ta.tema(self.close, talib=False)
        assert isinstance(result, pd.Series)

    def test_t3_talib_false_returns_series(self):
        """t3(talib=False) returns a Series."""
        result = pandas_ta.t3(self.close, talib=False)
        assert isinstance(result, pd.Series)

    def test_trima_talib_false_returns_series(self):
        """trima(talib=False) returns a Series."""
        result = pandas_ta.trima(self.close, talib=False)
        assert isinstance(result, pd.Series)

    def test_trima_talib_false_matches_manual_calculation(self):
        """trima(talib=False) == sma(sma(close, len1), len2) matching TA-Lib windows."""
        from pandas_ta_classic.overlap.sma import sma

        length = 10
        len1 = length // 2 + 1  # ceil((length+1)/2) — matches TA-Lib
        len2 = (length + 1) // 2  # n/2 for even n, (n+1)/2 for odd n
        sma1 = sma(self.close, length=len1, talib=False)
        expected = sma(sma1, length=len2, talib=False)
        result = pandas_ta.trima(self.close, length=length, talib=False)
        mask = expected.notna() & result.notna()
        np.testing.assert_allclose(result[mask].values, expected[mask].values, rtol=1e-10)

    def test_cci_talib_false_returns_series(self):
        """cci(talib=False) returns a Series."""
        result = pandas_ta.cci(self.high, self.low, self.close, talib=False)
        assert isinstance(result, pd.Series)

    def test_natr_talib_false_returns_series(self):
        """natr(talib=False) returns a Series."""
        result = pandas_ta.natr(self.high, self.low, self.close, talib=False)
        assert isinstance(result, pd.Series)


# ---------------------------------------------------------------------------
# ema SMA-seed bounds check
# ---------------------------------------------------------------------------


class TestEmaSeedBounds:
    """ema() seeded at `fv_pos + length - 1` without checking that it exists.

    verify_series' min_length models a single window, but chained indicators
    compound their lookback: trix applies ema three times, so each inner call's
    NaN prefix pushes the seed position further out. Once it passed the end of
    the series, `.iloc[]` raised "IndexError: iloc cannot enlarge its target
    object" on clean data with default arguments.
    """

    def test_trix_on_thirty_clean_rows(self):
        """The minimal user-facing reproducer: 30 rows, defaults, no NaN."""
        result = pandas_ta.trix(pd.Series(range(1, 31), dtype=float))
        assert isinstance(result, pd.DataFrame)

    def test_chained_ema_over_nan_prefix(self):
        """A NaN prefix from an inner call no longer pushes the seed off the end."""
        close = pd.Series(np.arange(1.0, 201.0))
        result = pandas_ta.ema(pandas_ta.sma(close, length=190), length=20)
        assert isinstance(result, pd.Series)
        assert result.isna().all(), "undefined EMA must be all-NaN"

    def test_affected_indicators_no_longer_raise(self, subtests):
        """Each indicator, at a row count that previously raised."""
        cases = {
            "efi": 13, "inertia": 20, "kc": 20, "pgo": 14, "ppo": 26,
            "pvo": 26, "qqe": 27, "rvi": 14, "smi": 20, "thermo": 20,
            "trix": 30, "trixh": 18, "tsi": 25, "zlma": 10,
        }
        rng = np.random.default_rng(0)
        for name, rows in cases.items():
            with subtests.test(indicator=name, rows=rows):
                base = 100 + np.cumsum(rng.normal(0, 1, rows))
                index = pd.date_range("2020-01-01", periods=rows, freq="D")
                func = getattr(pandas_ta, name)
                kwargs = {}
                for param in inspect.signature(func).parameters:
                    if param == "close":
                        kwargs[param] = pd.Series(base, index=index)
                    elif param == "high":
                        kwargs[param] = pd.Series(base + 1.0, index=index)
                    elif param == "low":
                        kwargs[param] = pd.Series(base - 1.0, index=index)
                    elif param == "open_":
                        kwargs[param] = pd.Series(base - 0.5, index=index)
                    elif param == "volume":
                        kwargs[param] = pd.Series(
                            rng.integers(1_000, 5_000, rows).astype(float), index=index
                        )
                func(**kwargs)  # must not raise

    def test_strategy_on_short_frame(self):
        """df.ta.strategy("all") on 20 clean rows previously raised IndexError."""
        rows = 20
        rng = np.random.default_rng(0)
        base = 100 + np.cumsum(rng.normal(0, 1, rows))
        df = pd.DataFrame(
            {
                "open": base - 0.5,
                "high": base + 1.0,
                "low": base - 1.0,
                "close": base,
                "volume": rng.integers(1_000, 5_000, rows).astype(float),
            },
            index=pd.date_range("2020-01-01", periods=rows, freq="D"),
        )
        df.ta.strategy("all", cores=0)  # must not raise

    def test_ample_input_seed_unchanged(self):
        """Normal-length input keeps the TA-Lib lookback: length-1 leading NaN."""
        close = pd.Series(np.arange(1.0, 201.0))
        result = pandas_ta.ema(close, length=20)
        assert result.isna().sum() == 19
        assert np.isfinite(result.iloc[19:]).all()

    def test_bbands_with_zlma_mamode(self):
        """bbands(mamode="zlma") on 5 rows previously raised through ema."""
        result = pandas_ta.bbands(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), mamode="zlma")
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# rma NaN-prefix seed and TA-Lib Wilder seeding for the ADX family
# ---------------------------------------------------------------------------


class TestWilderSeeding:
    """rma seeded on iloc[0:length] even when that window started with NaN.

    Chained input (dx, the DM series, true range) always starts with NaN, so
    the seed averaged a partial window and every later value inherited the
    wrong starting level. The ADX family also used that SMA seed where TA-Lib
    uses Wilder's running sum of the first length-1 values: on SPY, ADX_14 was
    up to 49.7% off TA-Lib in its first bars and started 14 bars early.
    """

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data().iloc[:2000]

    def test_rma_prefix_result_equals_trimmed_result(self):
        close = self.df["close"].reset_index(drop=True)
        prefixed = close.copy()
        prefixed.iloc[:20] = np.nan
        with_prefix = pandas_ta.rma(prefixed, length=14).to_numpy()[20:]
        without = pandas_ta.rma(close.iloc[20:].reset_index(drop=True), length=14).to_numpy()
        np.testing.assert_array_equal(with_prefix, without)

    def test_wilder_smooth_prefix_result_equals_trimmed_result(self):
        from pandas_ta_classic.utils._wilder import wilder_smooth

        raw = self.df["high"].diff().clip(lower=0).reset_index(drop=True)
        prefixed = raw.copy()
        prefixed.iloc[:20] = np.nan
        with_prefix = wilder_smooth(prefixed, 14).to_numpy()[19:]
        without = wilder_smooth(raw.iloc[19:].reset_index(drop=True), 14).to_numpy()
        np.testing.assert_array_equal(with_prefix, without)

    def test_true_range_undefined_after_nan_prefix(self):
        """The first bar after a NaN prefix has no previous close, like row 0."""
        h, low, c = (self.df[k].reset_index(drop=True).copy() for k in ("high", "low", "close"))
        for s in (h, low, c):
            s.iloc[:20] = np.nan
        tr = pandas_ta.true_range(h, low, c)
        assert tr.iloc[:21].isna().all()
        assert np.isfinite(tr.iloc[21])


def test_mcgd_restarts_at_the_price_after_a_step_that_lands_on_zero():
    """A drop of more than about 1e16 times rounds the step to exactly 0.0; the next bar starts again at the
    price instead of dividing by that zero (numba raised ZeroDivisionError, plain Python read 0.0 for good)."""
    result = pandas_ta.mcgd(pd.Series([1.0, 1e-20, 1.0, 2.0, 3.0]), length=2)
    assert result.iloc[1] == 0.0
    assert result.iloc[2] == 1.0
    assert np.isfinite(result.iloc[2:]).all()


class TestFrama:
    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()

    def test_an_odd_length_raises(self):
        d = self.data
        with pytest.raises(ValueError, match=r"^frama\(\) length must be an even integer, got 15$"):
            pandas_ta.frama(d.high, d.low, 15)

    def test_follows_a_flat_price_exactly(self):
        flat = pd.Series(100.0, index=range(40))
        assert (pandas_ta.frama(flat, flat).dropna() == 100.0).all()

    def test_first_value_comes_after_one_full_window(self):
        d = self.data
        result = pandas_ta.frama(d.high, d.low, 16)
        assert int(result.isna().sum()) == 16


def test_every_ma_declares_its_length():
    """_ma_windows reads each MA's length bound from its signature (#397): every ma() choice
    declares one, and the MA rejects the bound's edge value and takes the next one."""
    close = get_sample_data()["close"].iloc[:100]
    for name in pandas_ta.ma():
        declared = declared_params(_MA_DISPATCH[name]).get("length")
        assert declared is not None and isinstance(declared.marker, Bound), name
        edge = int(declared.marker.gt)
        with pytest.raises(ValueError):
            pandas_ta.ma(name, close, length=edge)
        pandas_ta.ma(name, close, length=edge + 1)


@pytest.mark.parametrize("name", ["alma", "cg", "fwma", "pwma", "sinwma"])
def test_a_weighted_window_does_not_depend_on_how_many_follow(name):
    """The value of a bar is the same however much input follows it. ``windows @ weights`` went
    through BLAS, whose kernel and summation order depend on the number of windows: pwma(length=10)
    on exactly 10 bars differed from the long input's bar 9 in the last bits."""
    close = get_sample_data()["close"].iloc[:120].astype(float)
    func = getattr(pandas_ta, name)
    full = func(close)
    for bars in range(1, len(close)):
        pd.testing.assert_series_equal(func(close.iloc[:bars]), full.iloc[:bars], check_exact=True, obj=f"{name} on {bars} bars")


class TestSwakLowPasses:
    """Ehlers' Swiss Army Knife low passes follow TA-Lib 0.8's SWAK_*; the oracle compares the values."""

    def test_the_low_passes_follow_a_constant(self):
        flat = pd.Series(100.0, index=range(60))
        for result in (pandas_ta.swak_gauss(flat), pandas_ta.swak_butter(flat)):
            np.testing.assert_allclose(result, 100.0, rtol=1e-12, err_msg=result.name)

    def test_names(self):
        close = pd.Series(np.arange(100.0))
        assert pandas_ta.swak_gauss(close, 10).name == "SWAKGAUSS_10"
        assert pandas_ta.swak_butter(close, 10).name == "SWAKBUTTER_10"


def test_jma_rejects_length_below_two():
    """length < 2 truncated to 0 (sqrt(-0.5) RuntimeWarning) or took log(0) (RuntimeWarning)."""
    close = get_sample_data()["close"].iloc[:60].astype(float)
    for bad in (0, 0.5, 0.9, 1, 1.5, 1.99, -1):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=rf"^jma\(\) length must be a number >= 2, got {bad}$"):
                pandas_ta.jma(close, length=bad)
        assert not caught, f"length={bad}: unexpected warnings {[str(w.message) for w in caught]}"

    for ok in (2, 2.5, 7, 7.0):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            res = pandas_ta.jma(close, length=ok)
        assert res.notna().sum() == len(close) - int(ok) + 1

