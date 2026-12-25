
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st
from pandas import DataFrame, Series

import pandas_ta_classic as pandas_ta
from tests.assertions import assert_all_nan
from tests.config import get_sample_data


class TestMomentum:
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

    def test_cmo(self):
        # The default (talib=False) is Chande's rolling sum, which TA-Lib does not implement,
        # so it is checked against that definition; the Wilder path (talib=True) is in
        # tests/oracle/test_oracle_registry.py.
        mom = self.close.diff(1)
        pos = mom.clip(lower=0).rolling(14).sum()
        neg = mom.clip(upper=0).abs().rolling(14).sum()
        chande = 100 * (pos - neg) / (pos + neg)
        np.testing.assert_allclose(pandas_ta.cmo(self.close, talib=False).to_numpy(), chande.to_numpy(), rtol=1e-12, atol=1e-9)

    def test_inertia(self, subtests):
        # refined/thirds used to be bool()-coerced and were both silently
        # optional: inertia(close, refined=True) returned None rather than
        # saying it needs high/low.
        for kwarg in ("refined", "thirds"):
            with subtests.test(kwarg=kwarg):
                with pytest.raises(ValueError, match=rf"inertia\(\) {kwarg} must be True or False"):
                    pandas_ta.inertia(self.close, self.high, self.low, **{kwarg: "yes"})
                with pytest.raises(ValueError, match=rf"inertia\(\) {kwarg}=True needs both high and low"):
                    pandas_ta.inertia(self.close, **{kwarg: True})
        with pytest.raises(ValueError, match="alternative modes"):
            pandas_ta.inertia(self.close, self.high, self.low, refined=True, thirds=True)

    def test_macdext(self):
        # EMA-based should closely match regular MACD
        result = pandas_ta.macdext(self.close, talib=False)
        # SMA-based should give different values
        result_sma = pandas_ta.macdext(self.close, fastmatype=0, slowmatype=0, signalmatype=0, talib=False)
        assert isinstance(result_sma, DataFrame)
        assert not result["MACDEXT_12_26_9"].equals(result_sma.iloc[:, 0])
        pandas_ta.macdext(self.close, fillna=0)
        pandas_ta.macdext(self.close, fill_method="ffill")

    def test_macdext_unsupported_matype_raises(self):
        # KAMA/MAMA have no native path; an EMA used to be computed instead
        with pytest.raises(ValueError, match=r"signalmatype=6 .*needs TA-Lib"):
            pandas_ta.macdext(self.close, signalmatype=6, talib=False)
        with pytest.raises(ValueError, match=r"fastmatype=7 .*needs TA-Lib"):
            pandas_ta.macdext(self.close, fastmatype=7, talib=False)

    def test_squeeze_detailed(self):
        base = pandas_ta.squeeze(self.high, self.low, self.close)
        result = pandas_ta.squeeze(self.high, self.low, self.close, detailed=True)

        detail_columns = ["SQZ_INC", "SQZ_DEC", "SQZ_PINC", "SQZ_PDEC", "SQZ_NDEC", "SQZ_NINC"]
        assert list(result.columns) == list(base.columns) + detail_columns
        # detailed=True only appends; the base columns keep their values
        for col in base.columns:
            assert result[col].equals(base[col]), col

        squeeze_series = result["SQZ_20_2.0_20_1.5"]
        for col in detail_columns:
            # Every detail column masks the bars it does not describe, so it is
            # neither all NaN nor fully populated, and never carries a 0.
            assert result[col].isna().any(), col
            assert result[col].notna().any(), col
            assert not (result[col] == 0).any(), col
            # Where a detail column has a value it is the squeeze value itself.
            defined = result[col].notna()
            assert result.loc[defined, col].equals(squeeze_series[defined]), col

        # SQZ_INC / SQZ_DEC partition the defined bars into rising and falling.
        assert not (result["SQZ_INC"].notna() & result["SQZ_DEC"].notna()).any()
        # PINC/PDEC only describe non-negative bars, NINC/NDEC only negative ones.
        for col in ("SQZ_PINC", "SQZ_PDEC"):
            assert (result.loc[result[col].notna(), col] >= 0).all(), col
        for col in ("SQZ_NINC", "SQZ_NDEC"):
            assert (result.loc[result[col].notna(), col] < 0).all(), col

        # lazybear and the accessor reach the same detailed branch
        lb = pandas_ta.squeeze(self.high, self.low, self.close, detailed=True, lazybear=True)
        assert list(lb.columns) == ["SQZ_20_2.0_20_1.5_LB", "SQZ_ON", "SQZ_OFF", "SQZ_NO"] + detail_columns

        via_accessor = self.data.ta.squeeze(detailed=True)
        assert list(via_accessor.columns) == list(result.columns)

    def test_stc_reads_nan_until_its_windows_hold_data(self):
        # The recursion seeds 0.0 and held it through the warm-up, so STC read
        # 0.0 from bar 0 while its own MACD column was still NaN. MACD starts at
        # slow - 1 = 25, its 10-bar range at 34 (STCstoch), and STC's own window
        # of real STCstoch values at 43; later values are the recursion's, unchanged.
        result = pandas_ta.stc(self.close)
        first = {column: int(result[column].notna().to_numpy().argmax()) for column in result.columns}
        assert first == {"STC_10_12_26_0.5": 43, "STCmacd_10_12_26_0.5": 25, "STCstoch_10_12_26_0.5": 34}
        assert not result.iloc[43:].isna().any().any()

    def test_stc_short_series_through_kwargs_raises(self, subtests):
        # A series shorter than close does not share its index: it used to read
        # all-NaN here, a longer one failed inside pandas, and a shifted one was
        # aligned by label in one column and by position in the others (#341).
        ma1, ma2 = pandas_ta.ema(self.close, length=12), pandas_ta.ema(self.close, length=26)
        for kwargs, key in (({"osc": (ma1 - ma2).iloc[:5]}, "osc"), ({"ma1": ma1.iloc[:5], "ma2": ma2.iloc[:5]}, "ma1")):
            with subtests.test(kwargs=sorted(kwargs)), pytest.raises(ValueError, match=rf"^stc\(\) {key} must have the same index as close: {key} has 5 rows"):
                pandas_ta.stc(self.close, **kwargs)

    def test_stc_external_series(self):
        traditional = pandas_ta.stc(self.close)
        macd_col = "STCmacd_10_12_26_0.5"

        # ma1 + ma2 replace the internal EMA pair: feeding the same EMAs back in
        # reproduces the traditional result exactly.
        ma1, ma2 = pandas_ta.ema(self.close, length=12), pandas_ta.ema(self.close, length=26)
        with_mas = pandas_ta.stc(self.close, ma1=ma1, ma2=ma2)
        assert isinstance(with_mas, DataFrame)
        assert with_mas.equals(traditional)

        # osc replaces both MAs with a ready-made oscillator.
        with_osc = pandas_ta.stc(self.close, osc=ma1 - ma2)
        assert with_osc.equals(traditional)
        # osc wins over ma1/ma2 when all three are given.
        assert pandas_ta.stc(self.close, ma1=ma1, ma2=ma2, osc=ma1 - ma2).equals(traditional)

        # A distinct oscillator must change the macd column.
        other = pandas_ta.stc(self.close, osc=pandas_ta.ema(self.close, length=5) - ma2)
        assert not other[macd_col].equals(traditional[macd_col])

        # ma1 and ma2 are only meaningful as a pair.
        for kwargs in ({"ma1": ma1}, {"ma2": ma2}):
            with pytest.raises(ValueError):
                pandas_ta.stc(self.close, **kwargs)

        # slow < fast was swapped silently; it raises now (#374).
        with pytest.raises(ValueError, match=r"^stc\(\) needs fast <= slow, got fast=26, slow=12$"):
            pandas_ta.stc(self.close, fast=26, slow=12)

    def test_willr_guards_a_zero_range(self, subtests):
        """willr was the only rolling-range divider without non_zero_range.

        A window where every bar shares its high and low divided 0/0, and the
        NaN then spread over the next length-1 windows: a flat block of b bars
        cost max(0, b - (length - 1)) extra NaN and a fully flat series was all
        NaN. The six siblings (stoch, stochf, stochrsi, kdj, fisher, stc) read
        0.0 on a degenerate window too, each through its own zero-denominator
        guard rather than non_zero_range.
        """
        length = 14
        flat = Series([100.0] * 120)
        result = pandas_ta.willr(flat, flat, flat, length=length)
        # Only the warm-up is NaN now, and the window reads 0.0 -- TA-Lib's
        # marker for a degenerate window, which this package follows
        # throughout. -100 cannot double as the marker: it is a real %R value
        # for a bar sitting at the low of a real range. See
        # tests/contracts/test_degenerate_input.py.
        assert int(result.isna().sum()) == length - 1
        assert (result.dropna() == 0.0).all()

        # A flat block no longer bleeds NaN into the windows after it.
        high, low, close = self.high.copy(), self.low.copy(), self.close.copy()
        for block in (5, 14, 20, 30):
            with subtests.test(block=block):
                h, low_, c = high.copy(), low.copy(), close.copy()
                h.iloc[80 : 80 + block] = low_.iloc[80 : 80 + block] = c.iloc[80 : 80 + block] = 100.0
                out = pandas_ta.willr(h, low_, c, length=length)
                assert int(out.loc[out.first_valid_index() :].isna().sum()) == 0

    def test_lrsi_has_no_value_on_its_seed_bar(self):
        # Bar 0 seeds every Laguerre filter with the close itself, so it read 0/0 = 0.0
        # on any data; the warm-up contract skips it, as 0 is also LRSI's lower bound.
        result = pandas_ta.lrsi(self.close)
        assert result.isna().iloc[0]
        assert not result.iloc[1:].isna().any()

    def test_fisher_starts_on_the_first_full_window(self):
        """The first window of length bars is full on bar length - 1, where TA-Lib's FISHER starts; fisher started a bar
        later, so its recursion ran a bar behind until the seed washed out."""
        hl2 = Series([10.0, 11.0, 12.0, 13.0, 14.0])
        result = pandas_ta.fisher(hl2 + 1, hl2 - 1, length=3).iloc[:, 0]
        # hl2 tops every window (position 0.5): v = 0.66 * 0.5 + 0.67 * v[-1], from v = 0 before bar 2.
        expected, v, previous = [np.nan, np.nan], 0.0, 0.0
        for _ in range(3):
            v = 0.33 + 0.67 * v
            previous = 0.5 * (np.log((1 + v) / (1 - v)) + previous)
            expected.append(previous)
        np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-12)


# ---------------------------------------------------------------------------
# QQE column count (was 3, now >= 6 including QQEb_l, QQEb_s, QQEd)
# ---------------------------------------------------------------------------


class TestQqeColumnCount:
    """QQE returns >= 6 columns including the 3 new band/direction columns."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()
        cls.close = cls.df["close"]

    @classmethod
    def teardown_class(cls):
        del cls.df
        del cls.close

    def _result(self):
        return pandas_ta.qqe(self.close)

    def test_qqe_returns_dataframe(self):
        assert isinstance(self._result(), pd.DataFrame)

    def test_qqe_column_count_gte_6(self):
        """QQE must return >= 6 columns (was 3 before the fix)."""
        result = self._result()
        assert len(result.columns) >= 6, f"QQE must return >=6 columns; got {len(result.columns)}: {list(result.columns)}"

    def test_qqe_long_band_column_present(self):
        cols = list(self._result().columns)
        assert any("QQEb_l" in c for c in cols), f"QQE missing 'QQEb_l' long-band column. Got: {cols}"

    def test_qqe_short_band_column_present(self):
        cols = list(self._result().columns)
        assert any("QQEb_s" in c for c in cols), f"QQE missing 'QQEb_s' short-band column. Got: {cols}"

    def test_qqe_direction_column_present(self):
        cols = list(self._result().columns)
        assert any("QQEd" in c for c in cols), f"QQE missing 'QQEd' direction column. Got: {cols}"

    def test_qqe_direction_values_binary(self):
        """QQEd must contain only +1.0 or -1.0 after the warmup period."""
        result = self._result()
        trend_col = next(c for c in result.columns if "QQEd" in c)
        vals = result[trend_col].dropna()
        unique_vals = set(vals.unique())
        assert unique_vals.issubset({1.0, -1.0}), f"QQEd must contain only {{+1, -1}}, got: {unique_vals}"


# ---------------------------------------------------------------------------
# rvgi returns 3 columns including the histogram column (RVGIh_*)
# ---------------------------------------------------------------------------


class TestRvgiHistogram:
    """rvgi() must return 3 columns: RVGI, Signal, and Histogram."""

    @classmethod
    def setup_class(cls):
        cls.df = get_sample_data()

    @classmethod
    def teardown_class(cls):
        del cls.df

    def _result(self):
        return pandas_ta.rvgi(self.df["open"], self.df["high"], self.df["low"], self.df["close"])

    def test_rvgi_returns_dataframe(self):
        assert isinstance(self._result(), pd.DataFrame)

    def test_rvgi_column_count_is_3(self):
        """rvgi must return exactly 3 columns (rvgi, signal, histogram)."""
        result = self._result()
        assert len(result.columns) == 3, f"rvgi must return 3 columns; got {len(result.columns)}: {list(result.columns)}"

    def test_rvgi_histogram_column_present(self):
        """rvgi result must contain a histogram column named RVGIh_*."""
        result = self._result()
        hist_cols = [c for c in result.columns if c.startswith("RVGIh")]
        assert (len(hist_cols) == 1), f"rvgi must contain exactly one 'RVGIh_*' column; got: {list(result.columns)}"

    def test_rvgi_histogram_equals_rvgi_minus_signal(self):
        """Histogram column must equal RVGI minus Signal."""
        result = self._result()
        rvgi_col = next(c for c in result.columns if c.startswith("RVGI_"))
        sig_col = next(c for c in result.columns if c.startswith("RVGIs"))
        hist_col = next(c for c in result.columns if c.startswith("RVGIh"))
        mask = result[rvgi_col].notna() & result[sig_col].notna() & result[hist_col].notna()
        np.testing.assert_array_equal(
            result.loc[mask, hist_col].values,
            (result.loc[mask, rvgi_col] - result.loc[mask, sig_col]).values,
            err_msg="RVGIh must equal RVGI - RVGIs",
        )


# ---------------------------------------------------------------------------
# psl open_ branch — verify_series(open_) returning None must propagate
# ---------------------------------------------------------------------------


class TestPslInputValidation:
    """psl() rejects an open_ that is not a Series, and runs with or without one."""

    def test_psl_open_non_series_raises(self):
        """A non-Series open_ is rejected by verify_series, not used or crashed on.

        Before the fix psl proceeded past a rejected open_ and crashed. Since
        issue #145 verify_series raises TypeError for non-Series input.
        """
        close = pd.Series([float(i) for i in range(15)])
        open_bad = [99.0] * 15
        with pytest.raises(TypeError, match=r"psl\(\) expected a pandas Series but got list"):
            pandas_ta.psl(close, open_=open_bad)

    def test_psl_valid_open_returns_series(self):
        """psl with valid open_ must return a Series named PSL_{length}."""
        n = 20
        close = pd.Series([100.0 + i * 0.5 for i in range(n)])
        open_ = pd.Series([99.5 + i * 0.5 for i in range(n)])
        result = pandas_ta.psl(close, open_=open_, length=12)
        assert result is not None
        assert isinstance(result, pd.Series)
        assert result.name.startswith("PSL_")

    def test_psl_no_open_uses_diff(self):
        """psl without open_ must still return a valid Series."""
        close = pd.Series([100.0 + i for i in range(20)])
        result = pandas_ta.psl(close, length=12)
        assert result is not None
        assert result.notna().sum() > 0


# ---------------------------------------------------------------------------
# dm short-input guard
# ---------------------------------------------------------------------------


class TestDmShortInputGuard:
    """dm() passed no min_length to verify_series, so its guard never fired.

    Every comparable indicator (adx, plus_dm, minus_dm) returns None when the
    input is shorter than `length`; dm returned a DataFrame computed from too
    few rows.
    """

    @classmethod
    def setup_class(cls):
        df = get_sample_data()
        cls.high = df["high"]
        cls.low = df["low"]

    def test_short_input_returns_none(self):
        """Fewer rows than the default length of 14 → None."""
        result = pandas_ta.dm(self.high.iloc[:3], self.low.iloc[:3])
        assert_all_nan(result)

    def test_short_input_matches_sibling_indicators(self):
        """dm agrees with plus_dm/minus_dm/adx on the same short input."""
        high, low = self.high.iloc[:3], self.low.iloc[:3]
        assert_all_nan(pandas_ta.dm(high, low))
        assert_all_nan(pandas_ta.plus_dm(high, low))
        assert_all_nan(pandas_ta.minus_dm(high, low))

    def test_explicit_length_still_guarded(self):
        """An explicit length longer than the input is guarded too."""
        assert_all_nan(pandas_ta.dm(self.high.iloc[:10], self.low.iloc[:10], length=20))

    def test_sufficient_input_still_returns_dataframe(self):
        """Normal-length input is unaffected."""
        result = pandas_ta.dm(self.high, self.low)
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# macd signal options reached only the histogram signals
# ---------------------------------------------------------------------------


class TestMacdSignalOptionsApplyToBothLines:
    """The first signals() call popped xa/xb/xserie/cross_series from kwargs.

    The second call, for the MACD line, then read the defaults, so
    macd(signal_indicators=True, xa=1) produced MACD_12_26_9_A_0.
    """

    @classmethod
    def setup_class(cls):
        cls.close = get_sample_data().close.iloc[:400]

    def _signal_columns(self, **kwargs):
        return list(pandas_ta.macd(self.close, signal_indicators=True, **kwargs).columns[3:])

    def test_defaults_unchanged(self):
        assert self._signal_columns() == ["MACDh_12_26_9_XA_0", "MACDh_12_26_9_XB_0", "MACD_12_26_9_A_0"]

    def test_thresholds_reach_the_macd_line(self):
        columns = self._signal_columns(xa=1, xb=-1)
        assert "MACD_12_26_9_A_1" in columns
        assert "MACD_12_26_9_B_-1" in columns
        assert "MACD_12_26_9_A_0" not in columns

    def test_series_reaches_the_macd_line(self):
        xserie = self.close.rolling(5).mean() - self.close.rolling(20).mean()
        assert "MACD_12_26_9_XA_close" in self._signal_columns(xserie=xserie)
        assert "MACD_12_26_9_A_close" in self._signal_columns(xserie=xserie, cross_series=False)

    def test_flags_are_validated(self):
        with pytest.raises(ValueError, match=r"macd\(\) cross_values must be True or False"):
            pandas_ta.macd(self.close, signal_indicators=True, cross_values="no")


class TestTalib08Momentum:
    """ac, crsi, ibs and imi follow TA-Lib 0.8's definitions; the oracle compares the values."""

    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()

    def test_ac_is_ao_less_its_signal_sma(self):
        d = self.data
        ao = pandas_ta.ao(d.high, d.low, 5, 34)
        expected = ao - ao.rolling(5).mean()
        np.testing.assert_array_equal(pandas_ta.ac(d.high, d.low).to_numpy(), expected.to_numpy())

    def test_ac_rejects_fast_above_slow(self):
        with pytest.raises(ValueError, match=r"^ac\(\) needs fast <= slow"):
            pandas_ta.ac(self.data.high, self.data.low, fast=40, slow=34)

    def test_crsi_streak_counts_runs_and_restarts_after_a_gap(self):
        from pandas_ta_classic.momentum.crsi import _streak

        close = np.array([1.0, 2.0, 3.0, 3.0, 2.0, 1.0, np.nan, 2.0, 3.0])
        np.testing.assert_array_equal(_streak(close), [0.0, 1.0, 2.0, 0.0, -1.0, -2.0, np.nan, 0.0, 1.0])

    def test_crsi_is_the_mean_of_its_three_parts(self):
        """Connors: (RSI(close, 3) + RSI(streak, 2) + PercentRank(ROC(1), 100)) / 3, streak and rank by plain loops."""
        close = self.data.close.iloc[:400].reset_index(drop=True)
        c = close.to_numpy()
        streak = np.zeros(c.size)
        for i in range(1, c.size):
            if c[i] > c[i - 1]:
                streak[i] = max(streak[i - 1], 0.0) + 1.0
            elif c[i] < c[i - 1]:
                streak[i] = min(streak[i - 1], 0.0) - 1.0
        change = close.pct_change().to_numpy() * 100.0
        rank = np.full(c.size, np.nan)
        for i in range(101, c.size):  # change[0] is NaN, so bar 101 is the first with 100 earlier changes
            rank[i] = 100.0 * sum(change[j] < change[i] for j in range(i - 100, i)) / 100.0
        expected = (pandas_ta.rsi(close, 3) + pandas_ta.rsi(pd.Series(streak), 2) + rank) / 3.0
        np.testing.assert_allclose(pandas_ta.crsi(close), expected, rtol=1e-12, equal_nan=True)
        assert pandas_ta.crsi(close).first_valid_index() == 101

    def test_crsi_stays_in_0_100(self):
        valid = pandas_ta.crsi(self.data.close).dropna()
        assert not valid.empty
        assert valid.between(0, 100).all()

    def test_ibs_is_the_position_in_the_bar_and_half_without_a_range(self):
        high = pd.Series([12.0, 10.0, 10.0])
        low = pd.Series([10.0, 10.0, 10.0])
        close = pd.Series([11.5, 10.0, 11.0])  # the last is malformed: a close outside a zero range
        np.testing.assert_array_equal(pandas_ta.ibs(high, low, close).to_numpy(), [0.75, 0.5, 0.5])

    def test_imi_reads_50_on_bodiless_bars(self):
        price = pd.Series(np.linspace(100.0, 120.0, 30))
        result = pandas_ta.imi(price, price, 14)
        assert (result.dropna() == 50.0).all()
        assert int(result.isna().sum()) == 13

    def test_imi_never_leaves_0_to_100(self):
        d = self.data
        for length in (2, 3, 5):
            assert pandas_ta.imi(d.open, d.close, length).dropna().between(0, 100).all()

    def test_imi_is_100_when_every_body_is_white(self):
        open_ = pd.Series(np.arange(30.0))
        result = pandas_ta.imi(open_, open_ + 1.0, 14)
        assert (result.dropna() == 100.0).all()


class TestTalib08MomentumGroup2:
    """asi, si, dosc, pso, stoch_mi and wavetrend follow TA-Lib 0.8; the oracle compares the values."""

    @classmethod
    def setup_class(cls):
        cls.data = get_sample_data()

    def test_asi_is_the_running_sum_of_si(self):
        d = self.data
        si = pandas_ta.si(d.open, d.high, d.low, d.close)
        asi = pandas_ta.asi(d.open, d.high, d.low, d.close)
        np.testing.assert_allclose(asi.iloc[1:], si.iloc[1:].cumsum(), rtol=1e-12)
        assert np.isnan(asi.iloc[0])

    def test_si_scales_inversely_with_the_limit_move(self):
        d = self.data
        base = pandas_ta.si(d.open, d.high, d.low, d.close)
        doubled = pandas_ta.si(d.open, d.high, d.low, d.close, limit=6.0)
        np.testing.assert_allclose(doubled, base / 2, rtol=1e-12, equal_nan=True)
        assert doubled.name == "SI_limit6"

    @pytest.mark.parametrize("name", ["si", "asi"])
    def test_the_limit_move_starts_where_talib_starts_it(self, name):
        d = self.data
        func = getattr(pandas_ta, name)
        with pytest.raises(ValueError, match=rf"^{name}\(\) limit "):
            func(d.open, d.high, d.low, d.close, limit=1e-9)
        func(d.open, d.high, d.low, d.close, limit=1e-8)

    def test_si_reads_zero_on_bars_that_never_move(self):
        flat = pd.Series(100.0, index=range(10))
        assert (pandas_ta.si(flat, flat, flat, flat).dropna() == 0.0).all()

    def test_dosc_is_the_smoothed_rsi_less_its_sma(self):
        c = self.data.close
        smoothed = pandas_ta.ema(pandas_ta.ema(pandas_ta.rsi(c, 14), 5), 3)
        # TA-Lib's running-sum SMA rounds otherwise than a rolling mean, which is absolute on values near 0.
        np.testing.assert_allclose(pandas_ta.dosc(c), smoothed - smoothed.rolling(9).mean(), rtol=1e-12, atol=2e-12, equal_nan=True)

    def test_pso_stays_in_minus_one_to_one(self):
        d = self.data
        valid = pandas_ta.pso(d.high, d.low, d.close).dropna()
        assert not valid.empty
        assert valid.between(-1, 1).all()

    def test_pso_reads_zero_where_the_window_never_had_a_range(self):
        flat = pd.Series(100.0, index=range(40))
        assert (pandas_ta.pso(flat, flat, flat).dropna() == 0.0).all()

    def test_stoch_mi_reads_zero_where_the_window_never_had_a_range(self):
        flat = pd.Series(100.0, index=range(80))
        result = pandas_ta.stoch_mi(flat, flat, flat)
        assert list(result.columns) == ["STOCHMI_13_2_25_9", "STOCHMIs_13_2_25_9"]
        assert (result.dropna() == 0.0).all().all()

    def test_stoch_mi_rejects_fast_above_slow(self):
        d = self.data
        with pytest.raises(ValueError, match=r"^stoch_mi\(\) needs fast <= slow"):
            pandas_ta.stoch_mi(d.high, d.low, d.close, fast=30, slow=25)

    def test_wavetrend_signal_is_the_sma_of_wt(self):
        d = self.data
        result = pandas_ta.wavetrend(d.high, d.low, d.close)
        assert list(result.columns) == ["WT_10_21_4", "WTs_10_21_4"]
        # TA-Lib's running-sum SMA rounds otherwise than a rolling mean, which is absolute on values near 0.
        np.testing.assert_allclose(result["WTs_10_21_4"], result["WT_10_21_4"].rolling(4).mean(), rtol=1e-12, atol=2e-12, equal_nan=True)

    @given(cents=st.integers(min_value=1, max_value=100_000), channel=st.integers(min_value=2, max_value=30))
    @settings(max_examples=50, deadline=None)
    def test_wavetrend_reads_zero_on_a_price_that_never_moves(self, cents, channel):
        """The EMA of a flat price can settle a few ulps beside it; that residue is no distance."""
        flat = pd.Series(cents / 100, index=range(4 * channel + 40))
        result = pandas_ta.wavetrend(flat, flat, flat, channel=channel).dropna()
        assert not result.empty
        assert (result == 0.0).all().all()

    @given(cents=st.integers(min_value=5_000, max_value=20_000))
    @settings(max_examples=50, deadline=None)
    def test_wavetrend_returns_to_zero_when_the_price_stops(self, cents):
        moving = self.data.close.iloc[:100].to_numpy()
        halted = pd.Series(np.concatenate([moving, np.full(600, cents / 100)]))
        result = pandas_ta.wavetrend(halted, halted, halted)
        assert result.iloc[-1].abs().max() < 1e-9


def _exact_cti(window) -> float:
    """Pearson correlation of *window* with 0..n-1, in exact fractions up to a 50-digit square root."""
    y = [Fraction(v) for v in window]
    n = len(y)
    mean_x, mean_y = Fraction(n - 1, 2), sum(y) / n
    sxy = sum((i - mean_x) * (v - mean_y) for i, v in enumerate(y))
    sxx = sum((i - mean_x) ** 2 for i in range(n))
    syy = sum((v - mean_y) ** 2 for v in y)
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal(sxy.numerator) / Decimal(sxy.denominator) / (Decimal((sxx * syy).numerator) / Decimal((sxx * syy).denominator)).sqrt())


@pytest.mark.parametrize("level", [0.0, 1e4])
def test_cti_is_the_exact_correlation_to_rounding(level):
    """cti summed raw prices and cancelled the digits a high level carries: 8.4e-9 off the exact value here at level 1e4."""
    close = get_sample_data()["close"].iloc[-300:].reset_index(drop=True) + level
    result = pandas_ta.cti(close, 20).to_numpy()
    worst = max(abs(result[i] - _exact_cti(close.iloc[i - 19 : i + 1])) / abs(_exact_cti(close.iloc[i - 19 : i + 1])) for i in range(19, len(close)))
    assert worst < 1e-12, worst
